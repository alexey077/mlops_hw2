# ДЗ2 по MLOps. MNIST в Kubernetes

Сервис принимает REST-запросы по Open Inference Protocol V2. Две реплики обслуживают модель MNIST-12 из ДЗ1. В обычном запросе модель получает изображение 28 × 28 и возвращает 10 оценок классов. В запросе с `parameters.feature_id` сервис читает коэффициент яркости из PostgreSQL и умножает на него пиксели перед инференсом. [ДЗ1](https://github.com/alexey077/mlops_hw1) · [Модель MNIST-12](https://huggingface.co/onnxmodelzoo/mnist-12).

## Сдача

Манифесты находятся в [k8s/](k8s/). В [check.yaml](check.yaml) заданы параметры скрипта курса, включая образ обновления, HPA и проверку PostgreSQL.

| Параметр | Значение |
| --- | --- |
| Транспорт | `http` |
| Имя модели при запуске | `mnist` |
| Порт | `8000` |
| Основной образ | `ghcr.io/alexey077/mlops_hw2@sha256:fad9234d9f78c3826ce826b1b669b12f2411110cba635a0c908f8a701670f6cb` |
| Образ для rollout | `ghcr.io/alexey077/mlops_hw2@sha256:01663cf146bf6fd85c498d3beaf7cb3b8c46833e183ce6d0acc9fe00c860ca18` |
| Пример запроса | [inference.json](examples/inference.json) |
| Запрос с признаком | [inference-features.json](examples/inference-features.json) |

## Развёртывание

Нужен kubeconfig Kubernetes-кластера с правами администратора, доступом к публичным реестрам, узлом `linux/amd64` и StorageClass по умолчанию. HPA использует Metrics API. Эти команды применяют проект в отдельном namespace.

```bash
kubectl config current-context
kubectl auth can-i '*' '*' --all-namespaces
kubectl get storageclass
kubectl get apiservice v1beta1.metrics.k8s.io

kubectl create namespace mlops-hw2
kubectl -n mlops-hw2 apply -f k8s/
kubectl -n mlops-hw2 wait --for=condition=complete job/model-download --timeout=240s
kubectl -n mlops-hw2 rollout status deployment/inference --timeout=240s
kubectl -n mlops-hw2 get deploy,pods,svc,pvc,job,hpa
kubectl -n mlops-hw2 port-forward svc/inference 8000:8000
```

Во втором терминале из корня репозитория можно проверить метаданные и инференс.

```bash
curl -fsS http://127.0.0.1:8000/v2
curl -fsS http://127.0.0.1:8000/v2/models/mnist
curl -fsS http://127.0.0.1:8000/v2/models/mnist/infer \
  -H 'Content-Type: application/json' --data-binary @examples/inference.json
```

Метаданные описывают вход `Input3` (`FP32`, `[1, 1, 28, 28]`) и два выхода. `Plus214_Output_0` (`FP32`, `[1, 10]`) содержит оценки классов, а `predicted_digit` (`INT64`, `[1]`) содержит индекс максимальной оценки. Обычный пример запрашивает только оценки и классифицируется как 7. Внутри namespace сервис доступен по адресу `http://inference:8000`.

## Модель и готовность реплик

`inference-config` передаёт `MODEL_NAME` и `MODEL_PATH` как переменные окружения. После изменения ConfigMap перезапуск Deployment подхватывает новое имя. Например, если задать `MODEL_NAME=mnist-renamed`, метаданные станут доступны по `/v2/models/mnist-renamed`. После проверки верни исходное имя такими же командами со значением `mnist`. При необходимости снова запусти `port-forward` после перезапуска Pod.

```bash
kubectl -n mlops-hw2 patch configmap inference-config --type merge \
  -p '{"data":{"MODEL_NAME":"mnist-renamed"}}'
kubectl -n mlops-hw2 rollout restart deployment/inference
kubectl -n mlops-hw2 rollout status deployment/inference
```

Job `model-download` берёт зафиксированные веса из образа ДЗ1, сверяет SHA‑256 и атомарно записывает файл в `inference-data`. Реплики монтируют этот PVC в `/models` в режиме `readOnly`. Init-контейнер ждёт файл с корректным SHA‑256. После старта Uvicorn загрузка ONNX завершается до ответа 200 на readiness-пробу. Liveness проверяет отдельный маршрут. Пересозданный Pod использует существующий файл на PVC.

Хранилище использует `ReadWriteOnce`. Обязательная pod affinity на уровне `kubernetes.io/hostname` размещает Job и реплики сервиса на одном узле, чтобы они совместно использовали том. [Манифест Job](k8s/model-download.yaml) · [Deployment](k8s/deployment.yaml).

## Дополнительные задания

| Проверка | Ожидаемый результат |
| --- | --- |
| Обновление и откат | `kubectl set image` переводит серверную версию из `1.0.0` в `2.0.0`, а версию модели из `1` в `2`. `kubectl rollout undo` возвращает обе версии. |
| HPA | Цель CPU — 60% от `requests.cpu`. Нагрузочный Pod делает inference-запросы, Deployment масштабируется с 2 до 3 готовых Pod и возвращается к 2 после удаления генератора. |
| Признаки | Запрос с `feature_id=example` читает `pixel_gain` из PostgreSQL. `predicted_digit` равен `[7]` при `1.0` и `[5]` при `0.0`. После возврата признака к `1.0` класс снова равен 7. |

Тестовый PostgreSQL хранит данные в `emptyDir`. Манифест `inference-db` задаёт демонстрационные данные для ручного запуска. Приёмочный сценарий создаёт случайные имя пользователя и пароль в своём namespace и передаёт их приложению и базе из Secret. [Secret](k8s/secret.yaml) · [Манифест базы и начальные данные](k8s/feature-db.yaml).

Для ручной проверки признака используй исходное имя модели `mnist` и запущенный `port-forward`. Команды ниже выведут цифры `7`, `5` и снова `7`.

```bash
classify() {
  curl -fsS http://127.0.0.1:8000/v2/models/mnist/infer \
    -H 'Content-Type: application/json' --data-binary @examples/inference-features.json |
    python3 -c 'import json, sys; scores = json.load(sys.stdin)["outputs"][0]["data"]; print(max(range(len(scores)), key=scores.__getitem__))'
}

set_pixel_gain() {
  kubectl -n mlops-hw2 exec deployment/inference-db -- sh -ec \
    'PGPASSWORD="$POSTGRES_PASSWORD" psql -X -v ON_ERROR_STOP=1 -h 127.0.0.1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "$1"' \
    psql "$1"
}

classify
set_pixel_gain "UPDATE inference_features SET pixel_gain = 0.0 WHERE feature_id = 'example';"
classify
set_pixel_gain "UPDATE inference_features SET pixel_gain = 1.0 WHERE feature_id = 'example';"
classify
```

## Автоматическая приёмка

Для локального прогона скрипта курса выбери Kubernetes-контекст с административным доступом и запусти проверяющий файл из корня репозитория с флагами `-manifests -no-upload`.

Приёмка выполняется в Kubernetes 1.34 на трёхузловом кластере kind. CI проверяет права администратора и устанавливает Metrics Server. В первом чистом namespace сценарий применяет каталог `k8s/` одной командой. Во втором меняет `MODEL_PATH`, создаёт временные учётные данные и запускает Job после проверки состояния реплик на пустом томе.

| Баллы по условию | Что проверено |
| --- | --- |
| 2 · Deployment | Две `Ready` реплики, закреплённый образ, CPU и RAM requests и limits. |
| 2 · Service | DNS и inference из Pod на другом узле, метаданные и inference через `port-forward`. |
| 2 · ConfigMap | Оба параметра поступают из ConfigMap. После смены имени новый маршрут работает, предыдущий возвращает 404. Модель загружается и по альтернативному пути. |
| 2 · PVC и Job | Оба Pod на одном узле читают один файл из фактически смонтированного `readOnly` PVC. Сверены SHA‑256, inode и время изменения. При замене Pod файл и исполнение Job сохраняются. |
| 2 · Пробы | Два init-контейнера ждут на пустом PVC, готовых реплик нет. После загрузки модель отвечает на readiness и liveness. После удаления Pod Deployment возвращается к двум готовым репликам. |
| +1 · Обновление и откат | Обе реплики показывают версии сервера `1.0.0 → 2.0.0 → 1.0.0` и модели `1 → 2 → 1`. |
| +1 · HPA | Подтверждены события `SuccessfulRescale` и состояния HPA и Deployment при переходе `2 → 3 → 2`. |
| +1 · PostgreSQL и Secret | С временным пользователем и паролем одна и та же картинка даёт `7 → 5 → 7` после смены и восстановления признака. |

[Успешный прогон](https://github.com/alexey077/mlops_hw2/actions/runs/50887623737) · [Журнал проверок](https://github.com/alexey077/mlops_hw2/actions/runs/50887623737/artifacts/17475432682) · [Сценарий приёмки](tests/check_cluster.py).

Этот же тест можно запустить на выбранном Kubernetes-контексте. Он создаёт два временных namespace и удаляет их после завершения.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install PyYAML==6.0.3
python tests/check_cluster.py
```
