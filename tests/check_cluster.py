from contextlib import contextmanager
import json
from pathlib import Path
import re
import secrets
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import Request, urlopen

import yaml


ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "k8s"
SELECTOR = "app.kubernetes.io/name=inference,app.kubernetes.io/part-of=mlops-hw2"
MODEL_SHA256 = "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd"
HTTP_CLIENT = """
import sys, time, urllib.error, urllib.request
payload = sys.argv[2].encode() if sys.argv[2] else None
request = urllib.request.Request(sys.argv[1], data=payload, headers={"Content-Type": "application/json"})
for attempt in range(5):
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            print(response.read().decode())
        break
    except urllib.error.HTTPError as error:
        if error.code not in (404, 503) or attempt == 4:
            raise
    except (urllib.error.URLError, TimeoutError):
        if attempt == 4:
            raise
    time.sleep(1)
"""
LOAD_CLIENT = """
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen

deadline = monotonic() + 240
request = Request(sys.argv[1], data=sys.argv[2].encode(), headers={"Content-Type": "application/json"})

def worker(_):
    while monotonic() < deadline:
        try:
            with urlopen(request, timeout=5) as response:
                response.read()
        except (OSError, URLError):
            sleep(0.05)

with ThreadPoolExecutor(max_workers=16) as pool:
    list(pool.map(worker, range(16)))
"""


def kubectl(*args, ns=None, stdin=None, timeout=180):
    scope = ["--namespace", ns] if ns is not None else []
    result = subprocess.run(
        ["kubectl", *scope, *args], input=stdin, capture_output=True,
        text=True, timeout=timeout, check=True,
    )
    return result.stdout.strip()


def resource(ns, *args):
    return json.loads(kubectl("get", *args, "-o", "json", ns=ns))


def wait_for(description, predicate, timeout=180):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        value = predicate()
        if value:
            return value
        sleep(2)
    raise AssertionError(f"Timed out: {description}")


def pods(ns):
    return [p for p in resource(ns, "pods", "-l", SELECTOR)["items"]
            if "deletionTimestamp" not in p["metadata"]]


def ready_pods(ns):
    return [
        p for p in pods(ns)
        if any(c["type"] == "Ready" and c["status"] == "True"
               for c in p.get("status", {}).get("conditions", []))
    ]


def replica_count(ns, expected):
    deploy = resource(ns, "deployment", "inference")
    return deploy["spec"]["replicas"] == expected and len(ready_pods(ns)) == expected


def rollout(ns, name="inference"):
    kubectl("rollout", "status", f"deployment/{name}", "--timeout=240s", ns=ns, timeout=250)
    if name == "inference":
        wait_for("ClusterIP endpoints match the current Ready pods", lambda: service_endpoints_ready(ns), timeout=30)


def service_endpoints_ready(ns):
    expected = {pod["metadata"]["name"] for pod in ready_pods(ns)}
    slices = resource(ns, "endpointslices", "-l", "kubernetes.io/service-name=inference")
    active = {
        endpoint["targetRef"]["name"]
        for item in slices["items"] for endpoint in item["endpoints"]
        if endpoint["conditions"].get("ready", False) and not endpoint["conditions"].get("terminating", False)
    }
    return bool(expected) and active == expected


def http_request(base, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def pod_request(ns, pod, base, path, payload=None):
    body = json.dumps(payload) if payload is not None else ""
    result = kubectl("exec", pod, "--", "python", "-c", HTTP_CLIENT, base + path, body, ns=ns)
    return json.loads(result)


def start_client(ns, name, image, command):
    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": name},
        "spec": {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "containers": [{
                "name": "client", "image": image, "imagePullPolicy": "IfNotPresent",
                "command": command,
                "resources": {"requests": {"cpu": "25m", "memory": "32Mi"},
                              "limits": {"cpu": "500m", "memory": "128Mi"}},
            }],
        },
    }
    kubectl("create", "-f", "-", ns=ns, stdin=json.dumps(pod))
    kubectl("wait", f"pod/{name}", "--for=condition=Ready", "--timeout=120s", ns=ns, timeout=130)


@contextmanager
def port_forward(ns, port):
    with TemporaryDirectory() as directory:
        logfile = Path(directory) / "port-forward.log"
        with logfile.open("w") as stream:
            process = subprocess.Popen(
                ["kubectl", "-n", ns, "port-forward", "--address", "127.0.0.1",
                 "service/inference", f":{port}"], stdout=stream, stderr=subprocess.STDOUT,
            )
        try:
            def listener():
                output = logfile.read_text()
                if process.poll() is not None:
                    raise AssertionError(f"kubectl port-forward failed: {output}")
                match = re.search(r"Forwarding from 127\.0\.0\.1:(\d+)", output)
                return match.group(1) if match else None

            local_port = wait_for("port-forward listener", listener, timeout=25)
            yield f"http://127.0.0.1:{local_port}"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def infer_result(response, model_name):
    assert response["model_name"] == model_name, response
    output, = response["outputs"]
    assert output["datatype"] == "FP32" and output["shape"] == [1, 10]
    assert len(output["data"]) == 10
    return output["data"]


def assert_version(ns, model, server_version, model_version, port):
    replica_pods = ready_pods(ns)
    assert len(replica_pods) == 2
    for pod in replica_pods:
        name = pod["metadata"]["name"]
        base = f"http://127.0.0.1:{port}"
        assert pod_request(ns, name, base, "/v2")["version"] == server_version
        metadata = pod_request(ns, name, base, f"/v2/models/{model}")
        assert metadata["name"] == model and metadata["versions"] == [model_version]


def set_model_name(ns, name):
    patch = json.dumps({"data": {"MODEL_NAME": name}})
    kubectl("patch", "configmap", "inference-config", "--type=merge", "-p", patch, ns=ns)
    kubectl("rollout", "restart", "deployment/inference", ns=ns)
    rollout(ns)


def postgres(ns, deployment, sql):
    command = 'PGPASSWORD="$POSTGRES_PASSWORD" psql -X -v ON_ERROR_STOP=1 -h 127.0.0.1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "$1"'
    return kubectl("exec", f"deployment/{deployment}", "--", "sh", "-ec", command, "psql", sql, ns=ns)


def test_features(ns, base, model, settings, plain_request):
    request = json.loads((ROOT / settings["request_path"]).read_text())
    path = f"/v2/models/{model}/infer"
    normal = infer_result(http_request(base, path, plain_request), model)
    first = infer_result(http_request(base, path, request), model)
    assert first == normal and max(range(10), key=first.__getitem__) == settings["expected_digit_before"]
    assert postgres(ns, settings["deployment"], settings["update_sql"]) == "UPDATE 1"
    try:
        changed = infer_result(http_request(base, path, request), model)
        assert changed != first and max(range(10), key=changed.__getitem__) == settings["expected_digit_after"]
        assert infer_result(http_request(base, path, plain_request), model) == normal
    finally:
        assert postgres(ns, settings["deployment"], settings["reset_sql"]) == "UPDATE 1"
    restored = infer_result(http_request(base, path, request), model)
    assert restored == first
    print(f"PASS Secret and PostgreSQL: {settings['expected_digit_before']} -> {settings['expected_digit_after']} -> {settings['expected_digit_before']}", flush=True)


def test_hpa(ns, client_image, base, model, request, settings):
    hpa = resource(ns, "hpa", "inference")
    assert (hpa["spec"]["minReplicas"], hpa["spec"]["maxReplicas"]) == (
        settings["min_replicas"], settings["max_replicas"],
    )
    metric, = hpa["spec"]["metrics"]
    assert metric["resource"]["name"] == "cpu"
    assert metric["resource"]["target"]["averageUtilization"] == settings["cpu_target_percent"]
    wait_for("HPA at two replicas before load", lambda: replica_count(ns, settings["min_replicas"]))
    def cpu_available():
        metrics = resource(ns, "hpa", "inference").get("status", {}).get("currentMetrics") or []
        return any(metric.get("resource", {}).get("current", {}).get("averageUtilization") is not None
                   for metric in metrics)

    wait_for("CPU metrics available to the HPA", cpu_available)
    start_client(ns, "inference-load", client_image,
                 ["python", "-c", LOAD_CLIENT, f"{base}/v2/models/{model}/infer", json.dumps(request)])
    try:
        wait_for("HPA scales to three ready replicas", lambda: replica_count(ns, settings["max_replicas"]), timeout=170)
        print("PASS HPA scale-up: 2 -> 3 Ready pods", flush=True)
        print(kubectl("get", "hpa", "inference", ns=ns), flush=True)
    finally:
        kubectl("delete", "pod", "inference-load", "--ignore-not-found", "--wait=true", ns=ns, timeout=45)
    wait_for("HPA scales back to two ready replicas", lambda: replica_count(ns, settings["min_replicas"]), timeout=180)
    print("PASS HPA scale-down: 3 -> 2 Ready pods", flush=True)
    print(kubectl("get", "hpa", "inference", ns=ns), flush=True)


def check(ns, config):
    feature = config["feature_store"]
    credentials = {
        "apiVersion": "v1", "kind": "Secret",
        "metadata": {"name": feature["secret"]}, "type": "Opaque",
        "stringData": {
            "POSTGRES_DB": "features",
            "POSTGRES_USER": f"hw2_{secrets.token_hex(5)}",
            "POSTGRES_PASSWORD": secrets.token_urlsafe(24),
        },
    }
    kubectl("create", "-f", "-", ns=ns, stdin=json.dumps(credentials))
    paths = sorted(path for path in MANIFESTS.glob("*.yaml") if path.name not in {"secret.yaml", "model-download.yaml"})
    kubectl("apply", *[arg for path in paths for arg in ("-f", str(path))], ns=ns)

    wait_for("two inference pods created before the model Job", lambda: len(pods(ns)) == 2)
    assert not ready_pods(ns)
    print("PASS readiness is gated while the PVC has no model", flush=True)
    kubectl("apply", "-f", str(MANIFESTS / "model-download.yaml"), ns=ns)
    kubectl("wait", "--for=condition=complete", "job/model-download", "--timeout=240s", ns=ns, timeout=250)
    rollout(ns)
    rollout(ns, feature["deployment"])

    model_config = resource(ns, "configmap", "inference-config")["data"]
    model = model_config["MODEL_NAME"]
    port = config["port"]
    versions = config["rollout"]
    example = json.loads((ROOT / config["request_path"]).read_text())
    assert resource(ns, "service", "inference")["spec"]["type"] == "ClusterIP"
    deployment = resource(ns, "deployment", "inference")
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    image = container["image"]
    assert re.search(r"@sha256:[a-f0-9]{64}$", image)
    assert all(container["resources"][item][key] for item in ("requests", "limits") for key in ("cpu", "memory"))
    assert all(container[name]["httpGet"]["path"].startswith("/v2/health/") for name in ("livenessProbe", "readinessProbe"))
    assert_version(ns, model, versions["server_version_before"], versions["model_version_before"], port)
    print("PASS two Ready replicas, pinned image, CPU/RAM resources and HTTP probes", flush=True)

    job = resource(ns, "job", "model-download")
    assert job["status"]["succeeded"] == 1
    job_uid = job["metadata"]["uid"]
    print(kubectl("logs", "job/model-download", ns=ns), flush=True)
    for pod in ready_pods(ns):
        name = pod["metadata"]["name"]
        assert pod["spec"]["containers"][0]["volumeMounts"][0]["readOnly"] is True
        contents = kubectl("exec", name, "--", "python", "-c",
                           "import hashlib, os; from pathlib import Path; print(hashlib.sha256(Path(os.environ['MODEL_PATH']).read_bytes()).hexdigest())",
                           ns=ns)
        assert contents == MODEL_SHA256
        result = infer_result(pod_request(ns, name, f"http://127.0.0.1:{port}",
                                         f"/v2/models/{model}/infer", example), model)
        assert max(range(10), key=result.__getitem__) == 7
    print("PASS both replicas read the verified model from inference-data in read-only mode", flush=True)

    pod_based_url = f"http://inference.{ns}.svc:{port}"
    start_client(ns, "inference-check-client", image, ["python", "-c", "import time; time.sleep(1500)"])
    discovery = pod_request(ns, "inference-check-client", pod_based_url, f"/v2/models/{model}")
    assert discovery["inputs"][0]["shape"] == [1, 1, 28, 28]
    assert infer_result(pod_request(ns, "inference-check-client", pod_based_url,
                                   f"/v2/models/{model}/infer", example), model)
    print("PASS ClusterIP resolves and serves inference from a separate Pod", flush=True)

    with port_forward(ns, port) as base:
        assert http_request(base, f"/v2/models/{model}") == discovery
        assert http_request(base, "/v2/health/ready") == {"live": True}
        assert infer_result(http_request(base, f"/v2/models/{model}/infer", example), model)
        print("PASS metadata and inference via kubectl port-forward", flush=True)
        test_features(ns, base, model, feature, example)

    changed_name = f"{model}-renamed"
    set_model_name(ns, changed_name)
    changed = pod_request(ns, "inference-check-client", pod_based_url, f"/v2/models/{changed_name}")
    assert changed["name"] == changed_name
    assert infer_result(pod_request(ns, "inference-check-client", pod_based_url,
                                   f"/v2/models/{changed_name}/infer", example), changed_name)
    set_model_name(ns, model)
    assert_version(ns, model, versions["server_version_before"], versions["model_version_before"], port)
    print(f"PASS ConfigMap rename: {model} -> {changed_name} -> {model}", flush=True)

    pod_names = [pod["metadata"]["name"] for pod in ready_pods(ns)]
    removed, remaining = pod_names
    kubectl("delete", "pod", removed, ns=ns, timeout=60)
    wait_for("two ready replicas after deletion", lambda: replica_count(ns, 2))
    names_after = {pod["metadata"]["name"] for pod in ready_pods(ns)}
    replacement, = names_after - {remaining}
    assert removed not in names_after
    assert resource(ns, "job", "model-download")["metadata"]["uid"] == job_uid
    assert resource(ns, "job", "model-download")["status"]["succeeded"] == 1
    assert infer_result(pod_request(ns, replacement, f"http://127.0.0.1:{port}",
                                   f"/v2/models/{model}/infer", example), model)
    print("PASS Pod replacement reaches Ready and reuses the PVC without rerunning the Job", flush=True)

    kubectl("set", "image", "deployment/inference", f"inference={versions['image']}", ns=ns)
    rollout(ns)
    assert_version(ns, model, versions["server_version_after"], versions["model_version_after"], port)
    kubectl("rollout", "undo", "deployment/inference", ns=ns)
    rollout(ns)
    assert_version(ns, model, versions["server_version_before"], versions["model_version_before"], port)
    print(f"PASS rollout and rollback: {versions['server_version_before']} -> {versions['server_version_after']} -> {versions['server_version_before']}", flush=True)

    test_hpa(ns, image, pod_based_url, model, example, config["hpa"])


def main():
    config = yaml.safe_load((ROOT / "check.yaml").read_text())
    assert config["transport"] == "http"
    assert kubectl("auth", "can-i", "*", "*", "--all-namespaces") == "yes"
    print("PASS current kubeconfig has cluster-wide administrative permissions", flush=True)
    ns = f"hw2-check-{secrets.token_hex(4)}"
    kubectl("create", "namespace", ns)
    try:
        check(ns, config)
        print("PASS all HW2 acceptance checks", flush=True)
    except (AssertionError, subprocess.SubprocessError) as error:
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr, flush=True)
        print(kubectl("get", "deployments,pods,pvc,job,hpa,endpointslices", "-o", "wide", ns=ns), flush=True)
        print(kubectl("get", "events", "--sort-by=.lastTimestamp", ns=ns), flush=True)
        raise
    finally:
        kubectl("delete", "namespace", ns, "--wait=false", timeout=30)


if __name__ == "__main__":
    main()
