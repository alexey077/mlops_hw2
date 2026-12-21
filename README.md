# ДЗ2 по MLOps. MNIST в Kubernetes

Сервис принимает REST-запросы по Open Inference Protocol V2. Две реплики обслуживают модель MNIST-12 из ДЗ1. В обычном запросе модель получает изображение 28 × 28 и возвращает 10 оценок классов. В запросе с `parameters.feature_id` сервис читает коэффициент яркости из PostgreSQL и умножает на него пиксели перед инференсом. [ДЗ1](https://github.com/alexey077/mlops_hw1) · [Модель MNIST-12](https://huggingface.co/onnxmodelzoo/mnist-12).

## Сдача

Манифесты находятся в [k8s/](k8s/), параметры и сценарии проверки — в [check.yaml](check.yaml).

| Параметр | Значение |
| --- | --- |
| Транспорт | `http` |
| Имя модели при запуске | `mnist` |
| Порт | `8000` |
| Основной образ | `ghcr.io/alexey077/mlops_hw2@sha256:daaad061b9ee7a75762a6a8f1becffd5044216e3e9880291b18cf0e4135deaf8` |
| Образ для rollout | `ghcr.io/alexey077/mlops_hw2@sha256:fc43b563977d7d7073765ab64c8cc75209ea8c8963ca4324a6a21e7dee018c10` |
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

Сигнатура модели в ответе содержит `Input3`, `FP32`, `[1, 1, 28, 28]` на входе и `Plus214_Output_0`, `FP32`, `[1, 10]` на выходе. В примере максимум находится по индексу 7. Внутри namespace сервис доступен по адресу `http://inference:8000`.

## Модель и готовность реплик

`inference-config` передаёт `MODEL_NAME` и `MODEL_PATH` как переменные окружения. После изменения ConfigMap перезапуск Deployment подхватывает новое имя. Например, если задать `MODEL_NAME=mnist-renamed`, метаданные станут доступны по `/v2/models/mnist-renamed`.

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
| Признаки | Запрос с `feature_id=example` читает `pixel_gain` из PostgreSQL. При `1.0` класс равен 7, при `0.0` — 5. После возврата признака к `1.0` класс снова равен 7. |

Тестовый PostgreSQL хранит данные в `emptyDir`. Манифест `inference-db` задаёт демонстрационные данные для ручного запуска. Приёмочный сценарий создаёт случайные имя пользователя и пароль в своём namespace и передаёт их приложению и базе из Secret. [Secret](k8s/secret.yaml) · [Манифест базы и начальные данные](k8s/feature-db.yaml).

Для ручной проверки признака используй исходное имя модели `mnist` и проброшенный порт. Выполни запрос до и после команды SQL, затем восстанови значение признака.

```bash
curl -fsS http://127.0.0.1:8000/v2/models/mnist/infer \
  -H 'Content-Type: application/json' --data-binary @examples/inference-features.json

kubectl -n mlops-hw2 exec deployment/inference-db -- sh -ec \
  'PGPASSWORD="$POSTGRES_PASSWORD" psql -X -v ON_ERROR_STOP=1 -h 127.0.0.1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "$1"' \
  psql "UPDATE inference_features SET pixel_gain = 0.0 WHERE feature_id = 'example';"
```

## Автоматическая приёмка

В Kubernetes 1.34 прошли проверки всех восьми критериев. Права администратора для тестового kubeconfig подтверждены. Deployment восстановился после удаления Pod, метаданные изменились при обновлении и откате, HPA довёл число готовых реплик до трёх и вернул к двум. С временными учётными данными PostgreSQL подтверждена последовательность предсказаний **7 → 5 → 7**. [Успешный запуск](https://github.com/alexey077/mlops_hw2/actions/runs/50882260862) · [Журнал проверок](https://github.com/alexey077/mlops_hw2/actions/runs/50882260862/artifacts/17473802104).

GitHub Actions создаёт временный кластер kind, проверяет права администратора, устанавливает Metrics Server и запускает приёмку в новом namespace. Проверка охватывает DNS из отдельного Pod, port-forward, метаданные, оба экземпляра модели на томе, переименование, восстановление Pod, rollout, rollback, масштабирование и признаки через PostgreSQL. [Сценарий проверки](tests/check_cluster.py) · [Запуски GitHub Actions](https://github.com/alexey077/mlops_hw2/actions/workflows/check-kubernetes.yml).

Этот же тест можно запустить на выбранном Kubernetes-контексте. Он создаёт временный namespace и удаляет его после завершения.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install PyYAML==6.0.3
python tests/check_cluster.py
```
