from contextlib import contextmanager, suppress
import json
from math import isfinite
from pathlib import Path
import re
import secrets
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml


ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "k8s"
SELECTOR = "app.kubernetes.io/name=inference,app.kubernetes.io/part-of=mlops-hw2"
MODEL_SHA256 = "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd"
INITIAL_VERSION = ("1.0.0", "1")
UPDATED_VERSION = ("2.0.0", "2")
MODEL_FILE_EVIDENCE = """
import hashlib, json, os
from pathlib import Path

path = Path(os.environ["MODEL_PATH"])
mount, = [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()
          if line.split()[4] == "/models"]
stat = path.stat()
print(json.dumps({
    "path": str(path),
    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "inode": stat.st_ino,
    "modified_ns": stat.st_mtime_ns,
    "read_only": "ro" in mount[5].split(","),
}))
"""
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
payload = sys.argv[2].encode()

def worker(_):
    request = Request(sys.argv[1], data=payload, headers={"Content-Type": "application/json"})
    confirmed = False
    while monotonic() < deadline:
        try:
            with urlopen(request, timeout=5) as response:
                response.read()
                if not confirmed:
                    print(f"Load client received HTTP {response.status}", flush=True)
                    confirmed = True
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


def start_client(ns, name, image, command, node=None):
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
    if node is not None:
        pod["spec"]["nodeSelector"] = {"kubernetes.io/hostname": node}
    kubectl("create", "-f", "-", ns=ns, stdin=json.dumps(pod))
    kubectl("wait", f"pod/{name}", "--for=condition=Ready", "--timeout=120s", ns=ns, timeout=130)


def other_worker(server_node):
    for node in resource(None, "nodes")["items"]:
        name = node["metadata"]["name"]
        if name == server_node or node["spec"].get("unschedulable", False):
            continue
        if node["metadata"]["labels"].get("kubernetes.io/arch") != "amd64":
            continue
        if not any(condition["type"] == "Ready" and condition["status"] == "True"
                   for condition in node["status"]["conditions"]):
            continue
        if any(taint["effect"] in {"NoSchedule", "NoExecute"} for taint in node["spec"].get("taints", [])):
            continue
        return node["metadata"]["labels"]["kubernetes.io/hostname"]
    return None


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
    output, = [item for item in response["outputs"] if item["name"] == "Plus214_Output_0"]
    assert output["datatype"] == "FP32" and output["shape"] == [1, 10]
    assert len(output["data"]) == 10
    assert all(type(score) in (int, float) and isfinite(score) for score in output["data"])
    return output["data"]


def assert_version(ns, model, version, port):
    server_version, model_version = version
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


def model_file_evidence(ns, pod, expected_path):
    container, = pod["spec"]["containers"]
    mount, = [item for item in container["volumeMounts"] if item["mountPath"] == "/models"]
    volume, = [item for item in pod["spec"]["volumes"] if item["name"] == mount["name"]]
    assert volume["persistentVolumeClaim"]["claimName"] == "inference-data"
    assert mount["readOnly"] is True
    name = pod["metadata"]["name"]
    evidence = json.loads(kubectl("exec", name, "--", "python", "-c", MODEL_FILE_EVIDENCE, ns=ns))
    assert evidence["read_only"] is True and evidence["sha256"] == MODEL_SHA256, evidence
    assert evidence["path"] == expected_path, evidence
    assert f" from {expected_path}" in kubectl("logs", name, "-c", "inference", ns=ns)
    return evidence


def job_execution(ns):
    job = resource(ns, "job", "model-download")
    assert job["status"]["succeeded"] == 1
    uid = job["metadata"]["uid"]
    job_pods = resource(ns, "pods", "-l", f"batch.kubernetes.io/controller-uid={uid}")
    assert job_pods["items"]
    return uid, {pod["metadata"]["uid"]: pod["spec"].get("nodeName") for pod in job_pods["items"]}


def postgres(ns, deployment, sql):
    command = 'PGPASSWORD="$POSTGRES_PASSWORD" psql -X -v ON_ERROR_STOP=1 -h 127.0.0.1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "$1"'
    return kubectl("exec", f"deployment/{deployment}", "--", "sh", "-ec", command, "psql", sql, ns=ns)


def test_features(ns, base, model, settings, plain_request):
    request = json.loads((ROOT / settings["request"]).read_text())
    path = f"/v2/models/{model}/infer"
    normal = infer_result(http_request(base, path, plain_request), model)

    def feature_result(expected):
        response = http_request(base, path, request)
        scores = infer_result(response, model)
        digit, = [output for output in response["outputs"] if output["name"] == settings["output"]]
        assert digit["datatype"] == "INT64" and digit["shape"] == [1]
        assert digit["data"] == expected == [max(range(10), key=scores.__getitem__)]
        return scores

    assert feature_result(settings["before"]) == normal
    assert kubectl("exec", f"deployment/{settings['deployment']}", "-c", settings["container"],
                   "--", *settings["mutate"], ns=ns) == "UPDATE 1"
    try:
        assert feature_result(settings["after"]) != normal
        assert infer_result(http_request(base, path, plain_request), model) == normal
    finally:
        reset = "UPDATE inference_features SET pixel_gain = 1.0 WHERE feature_id = 'example';"
        assert postgres(ns, settings["deployment"], reset) == "UPDATE 1"
    assert feature_result(settings["before"]) == normal
    before, = settings["before"]
    after, = settings["after"]
    print(f"PASS Secret and PostgreSQL: {before} -> {after} -> {before}", flush=True)


def test_hpa(ns, client_image, base, model, request):
    hpa = resource(ns, "hpa", "inference")
    minimum, maximum = 2, 3
    assert (hpa["spec"]["minReplicas"], hpa["spec"]["maxReplicas"]) == (minimum, maximum)
    metric, = hpa["spec"]["metrics"]
    assert metric["resource"]["name"] == "cpu"
    assert metric["resource"]["target"]["averageUtilization"] == 60

    def scaled_state(expected, previous=None):
        status = resource(ns, "hpa", "inference").get("status", {})
        if status.get("currentReplicas") != expected or status.get("desiredReplicas") != expected:
            return None
        if previous is not None:
            change = status.get("lastScaleTime")
            if not change or change == previous.get("lastScaleTime"):
                return None
        for entry in status.get("currentMetrics") or []:
            metric_resource = entry.get("resource", {})
            utilization = metric_resource.get("current", {}).get("averageUtilization")
            if metric_resource.get("name") == "cpu" and utilization is not None and replica_count(ns, expected):
                return status, utilization
        return None

    baseline, _ = wait_for("HPA and Deployment at two replicas with CPU metrics", lambda: scaled_state(minimum))
    start_client(ns, "inference-load", client_image,
                 ["python", "-c", LOAD_CLIENT, f"{base}/v2/models/{model}/infer", json.dumps(request)])
    try:
        up, cpu = wait_for("HPA scale-up confirmed by HPA and Deployment",
                           lambda: scaled_state(maximum, baseline), timeout=190)
        assert "Load client received HTTP 200" in kubectl("logs", "inference-load", ns=ns)
        print(f"PASS HPA scale-up: {minimum} -> {maximum} Ready pods, HPA reports {maximum}, CPU {cpu}%", flush=True)
    finally:
        kubectl("delete", "pod", "inference-load", "--ignore-not-found", "--wait=true", ns=ns, timeout=45)
    _, cpu = wait_for("HPA scale-down confirmed by HPA and Deployment",
                      lambda: scaled_state(minimum, up), timeout=200)
    print(f"PASS HPA scale-down: {maximum} -> {minimum} Ready pods, HPA reports {minimum}, CPU {cpu}%", flush=True)

    def rescale_events():
        messages = [event["message"] for event in resource(ns, "events")["items"]
                    if event["reason"] == "SuccessfulRescale"
                    and event["involvedObject"].get("uid") == hpa["metadata"]["uid"]]
        targets = {int(size) for message in messages for size in re.findall(r"New size: (\d+)", message)}
        return messages if {minimum, maximum} <= targets else None

    for message in wait_for("HPA controller events for both scale changes", rescale_events, timeout=40):
        print(f"HPA SuccessfulRescale: {message}", flush=True)


def wait_for_model_and_database(ns, feature):
    started = monotonic()
    rollout(ns)
    print(f"PASS inference Deployment and ClusterIP endpoints ready in {monotonic() - started:.1f}s", flush=True)
    kubectl("wait", "--for=condition=complete", "job/model-download", "--timeout=240s", ns=ns, timeout=250)
    rollout(ns, feature["deployment"])


def check_alternate_path(ns, config):
    feature = config["db"]
    username = f"hw2_{secrets.token_hex(5)}"
    credentials = {
        "apiVersion": "v1", "kind": "Secret",
        "metadata": {"name": "inference-db"}, "type": "Opaque",
        "stringData": {
            "POSTGRES_DB": "features",
            "POSTGRES_USER": username,
            "POSTGRES_PASSWORD": secrets.token_urlsafe(24),
        },
    }
    kubectl("create", "-f", "-", ns=ns, stdin=json.dumps(credentials))
    model_config = yaml.safe_load((MANIFESTS / "configmap.yaml").read_text())
    alternate_path = "/models/alternate/mnist-12.onnx"
    model_config["data"]["MODEL_PATH"] = alternate_path
    kubectl("apply", "-f", "-", ns=ns, stdin=json.dumps(model_config))
    paths = sorted(path for path in MANIFESTS.glob("*.yaml")
                   if path.name not in {"configmap.yaml", "secret.yaml", "model-download.yaml"})
    kubectl("apply", *[arg for path in paths for arg in ("-f", str(path))], ns=ns)

    def waiting_pods():
        replicas = pods(ns)
        return len(replicas) == 2 and all(
            any(status["name"] == "wait-for-model" and "running" in status["state"]
                for status in pod.get("status", {}).get("initContainerStatuses", []))
            for pod in replicas
        )

    wait_for("both init containers wait on the empty PVC", waiting_pods)
    assert not ready_pods(ns)
    print("PASS both init containers are running with zero Ready pods on the empty PVC", flush=True)
    kubectl("apply", "-f", str(MANIFESTS / "model-download.yaml"), ns=ns)
    wait_for_model_and_database(ns, feature)
    replicas = ready_pods(ns)
    assert len(replicas) == 2
    for replica in replicas:
        model_file_evidence(ns, replica, alternate_path)
    print(f"PASS Job and both replicas use alternate MODEL_PATH={alternate_path}", flush=True)

    current_user = postgres(ns, feature["deployment"], "SELECT current_user;")
    assert username in current_user.split()
    model = model_config["data"]["MODEL_NAME"]
    example = json.loads((ROOT / config["request"]).read_text())
    with port_forward(ns, config["port"]) as base:
        test_features(ns, base, model, feature, example)
    print("PASS feature inference works with a temporary PostgreSQL user and password from Secret", flush=True)


def check(ns, config):
    feature = config["db"]
    kubectl("apply", "-f", str(MANIFESTS), ns=ns)
    wait_for_model_and_database(ns, feature)
    print("PASS kubectl apply -f k8s/ deploys the submitted manifests in a clean namespace", flush=True)
    model_config = resource(ns, "configmap", "inference-config")["data"]
    model = model_config["MODEL_NAME"]
    port = config["port"]
    example = json.loads((ROOT / config["request"]).read_text())
    assert resource(ns, "service", "inference")["spec"]["type"] == "ClusterIP"
    deployment = resource(ns, "deployment", "inference")
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    assert container["name"] == config["container"]
    image = container["image"]
    assert re.search(r"@sha256:[a-f0-9]{64}$", image)
    assert all(container["resources"][item][key] for item in ("requests", "limits") for key in ("cpu", "memory"))
    assert container["livenessProbe"]["httpGet"]["path"] == "/v2/health/live"
    assert container["readinessProbe"]["httpGet"]["path"] == "/v2/health/ready"
    environment = {entry["name"]: entry for entry in container["env"]}
    for key in ("MODEL_NAME", "MODEL_PATH"):
        assert environment[key]["valueFrom"]["configMapKeyRef"] == {"name": "inference-config", "key": key}
    assert_version(ns, model, INITIAL_VERSION, port)
    print("PASS two Ready replicas, pinned image, CPU/RAM resources and HTTP probes", flush=True)

    assert resource(ns, "persistentvolumeclaim", "inference-data")["status"]["phase"] == "Bound"
    job_before = job_execution(ns)
    print(kubectl("logs", "job/model-download", ns=ns), flush=True)
    replicas = ready_pods(ns)
    node, = {pod["spec"]["nodeName"] for pod in replicas}
    assert set(job_before[1].values()) == {node}
    evidence = [model_file_evidence(ns, pod, model_config["MODEL_PATH"]) for pod in replicas]
    assert evidence[0] == evidence[1], evidence
    for pod in replicas:
        name = pod["metadata"]["name"]
        result = infer_result(pod_request(ns, name, f"http://127.0.0.1:{port}",
                                         f"/v2/models/{model}/infer", example), model)
        assert max(range(10), key=result.__getitem__) == 7
    print(f"PASS both replicas share one read-only model file on {node}, inode={evidence[0]['inode']}", flush=True)

    pod_based_url = f"http://inference.{ns}.svc:{port}"
    start_client(ns, "inference-check-client", image, ["python", "-c", "import time; time.sleep(1500)"],
                 node=other_worker(node))
    discovery = pod_request(ns, "inference-check-client", pod_based_url, f"/v2/models/{model}")
    assert discovery["inputs"][0]["shape"] == [1, 1, 28, 28]
    assert infer_result(pod_request(ns, "inference-check-client", pod_based_url,
                                   f"/v2/models/{model}/infer", example), model)
    client_node = resource(ns, "pod", "inference-check-client")["spec"]["nodeName"]
    print(f"PASS ClusterIP DNS and inference from client Pod on {client_node} to inference on {node}", flush=True)

    with port_forward(ns, port) as base:
        assert http_request(base, f"/v2/models/{model}") == discovery
        assert http_request(base, "/v2/health/ready") == {"live": True}
        assert http_request(base, "/v2/health/live") == {"live": True}
        assert infer_result(http_request(base, f"/v2/models/{model}/infer", example), model)
        print("PASS metadata and inference via kubectl port-forward", flush=True)
        test_features(ns, base, model, feature, example)

    changed_name = f"{model}-renamed"
    set_model_name(ns, changed_name)
    changed = pod_request(ns, "inference-check-client", pod_based_url, f"/v2/models/{changed_name}")
    assert changed["name"] == changed_name
    assert infer_result(pod_request(ns, "inference-check-client", pod_based_url,
                                   f"/v2/models/{changed_name}/infer", example), changed_name)
    with port_forward(ns, port) as base:
        try:
            http_request(base, f"/v2/models/{model}")
        except HTTPError as error:
            with error:
                assert error.code == 404 and isinstance(json.load(error)["error"], str)
        else:
            raise AssertionError("The old model name still resolves after ConfigMap rollout")
    set_model_name(ns, model)
    assert_version(ns, model, INITIAL_VERSION, port)
    print(f"PASS ConfigMap rename: {model} -> {changed_name} -> {model}", flush=True)

    pod_names = [pod["metadata"]["name"] for pod in ready_pods(ns)]
    removed, remaining = pod_names
    kubectl("delete", "pod", removed, ns=ns, timeout=60)
    wait_for("two ready replicas after deletion", lambda: replica_count(ns, 2))
    names_after = {pod["metadata"]["name"] for pod in ready_pods(ns)}
    replacement, = names_after - {remaining}
    assert removed not in names_after
    assert job_execution(ns) == job_before
    replacement_pod = resource(ns, "pod", replacement)
    assert model_file_evidence(ns, replacement_pod, model_config["MODEL_PATH"]) == evidence[0]
    assert infer_result(pod_request(ns, replacement, f"http://127.0.0.1:{port}",
                                   f"/v2/models/{model}/infer", example), model)
    print("PASS replacement Pod is Ready with the same model inode, hash and timestamp, Job execution unchanged", flush=True)

    kubectl("set", "image", "deployment/inference", f"{config['container']}={config['updateImage']}", ns=ns)
    rollout(ns)
    assert_version(ns, model, UPDATED_VERSION, port)
    kubectl("rollout", "undo", "deployment/inference", ns=ns)
    rollout(ns)
    assert_version(ns, model, INITIAL_VERSION, port)
    before, after = INITIAL_VERSION[0], UPDATED_VERSION[0]
    print(f"PASS rollout and rollback: {before} -> {after} -> {before}", flush=True)

    test_hpa(ns, image, pod_based_url, model, example)


@contextmanager
def check_namespace(label):
    ns = f"hw2-{label}-{secrets.token_hex(4)}"
    kubectl("create", "namespace", ns)
    try:
        yield ns
    except Exception as error:
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr, flush=True)
        with suppress(subprocess.SubprocessError):
            print(kubectl("get", "deployments,pods,pvc,job,hpa,endpointslices", "-o", "wide", ns=ns), flush=True)
            print(kubectl("get", "events", "--sort-by=.lastTimestamp", ns=ns), flush=True)
        raise
    finally:
        kubectl("delete", "namespace", ns, "--wait=false", timeout=30)


def main():
    config = yaml.safe_load((ROOT / "check.yaml").read_text())
    assert config["transport"] == "http"
    assert config["hpa"] is True
    assert set(config["db"]["keys"]) == {"POSTGRES_USER", "POSTGRES_PASSWORD"}
    assert kubectl("auth", "can-i", "*", "*", "--all-namespaces") == "yes"
    print("PASS current kubeconfig has cluster-wide administrative permissions", flush=True)
    with check_namespace("submission") as ns:
        check(ns, config)
    with check_namespace("config") as ns:
        check_alternate_path(ns, config)
    print("PASS all HW2 acceptance checks", flush=True)


if __name__ == "__main__":
    main()
