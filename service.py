from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import logging
from math import prod
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from onnx.reference import ReferenceEvaluator
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

MODEL_NAME = os.getenv("MODEL_NAME", "mnist")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
SERVER_VERSION = os.getenv("SERVER_VERSION", "1.0.0")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "/models/mnist-12.onnx"))

Parameter = str | int | float | bool
logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    datatype: str = "FP32"

    @classmethod
    def from_onnx(cls, value: onnx.ValueInfoProto) -> "TensorSpec":
        tensor = value.type.tensor_type
        shape = tuple(dimension.dim_value for dimension in tensor.shape.dim)
        if tensor.elem_type != onnx.TensorProto.FLOAT or not shape or min(shape) < 1:
            raise RuntimeError(f"Expected a fixed-shape FP32 tensor for {value.name}")
        return cls(value.name, shape)

    def metadata(self) -> dict[str, Any]:
        return {"name": self.name, "datatype": self.datatype, "shape": list(self.shape)}


DIGIT_OUTPUT = TensorSpec("predicted_digit", (1,), "INT64")


class InferenceInput(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    name: str
    shape: list[int]
    datatype: str
    data: list[Any]
    parameters: dict[str, Parameter] | None = None

    def as_array(self, spec: TensorSpec) -> np.ndarray:
        if self.name != spec.name:
            raise HTTPException(400, f"Expected input named {spec.name}")
        if self.datatype != "FP32" or tuple(self.shape) != spec.shape:
            raise HTTPException(400, f"Expected FP32 input with shape {list(spec.shape)}")

        try:
            values = np.asarray(self.data, dtype=object)
        except (TypeError, ValueError, RecursionError) as error:
            raise HTTPException(400, "Invalid tensor data") from error
        if values.shape not in ((prod(spec.shape),), spec.shape):
            raise HTTPException(400, "Tensor data does not match the declared shape")
        if any(type(value) not in (float, int) for value in values.flat):
            raise HTTPException(400, "FP32 tensor data must contain only JSON numbers")
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                result = values.astype(np.float32).reshape(spec.shape)
        except (OverflowError, ValueError) as error:
            raise HTTPException(400, "Tensor data is outside the FP32 range") from error
        if not np.isfinite(result).all():
            raise HTTPException(400, "Tensor data must contain only finite FP32 values")
        return result


class RequestedOutput(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    name: str
    parameters: dict[str, Parameter] | None = None


class InferenceRequest(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    inputs: list[InferenceInput]
    id: str | None = None
    parameters: dict[str, Parameter] | None = None
    outputs: list[RequestedOutput] | None = None


@dataclass(frozen=True)
class DigitModel:
    evaluator: ReferenceEvaluator
    input: TensorSpec
    output: TensorSpec

    @classmethod
    def load(cls) -> "DigitModel":
        graph = onnx.load(MODEL_PATH, load_external_data=False)
        onnx.checker.check_model(graph)
        input_tensor, = graph.graph.input
        output_tensor, = graph.graph.output
        model = cls(
            ReferenceEvaluator(graph),
            TensorSpec.from_onnx(input_tensor),
            TensorSpec.from_onnx(output_tensor),
        )
        calibration = np.zeros(model.input.shape, dtype=np.float32)
        if not np.isfinite(model.predict(calibration)).all():
            raise RuntimeError("The ONNX model returned invalid scores during startup")
        return model

    def predict(self, values: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            result, = self.evaluator.run(None, {self.input.name: values})
        if result.shape != self.output.shape or result.dtype != np.float32:
            raise RuntimeError("The ONNX output differs from the model metadata")
        return result


@dataclass(frozen=True)
class FeatureStore:
    host: str
    port: int
    database: str
    username: str
    password: str = field(repr=False)

    @classmethod
    def from_environment(cls) -> "FeatureStore | None":
        host = os.getenv("DB_HOST")
        if not host:
            return None
        return cls(
            host,
            int(os.getenv("DB_PORT", "5432")),
            os.environ["DB_NAME"],
            os.environ["DB_USER"],
            os.environ["DB_PASSWORD"],
        )

    def pixel_gain(self, feature_id: str) -> float:
        try:
            with psycopg.connect(
                host=self.host,
                port=self.port,
                dbname=self.database,
                user=self.username,
                password=self.password,
                connect_timeout=3,
                options="-c statement_timeout=3000",
            ) as connection:
                row = connection.execute(
                    "SELECT pixel_gain FROM inference_features WHERE feature_id = %s",
                    (feature_id,),
                ).fetchone()
        except psycopg.Error as error:
            logger.warning("Feature lookup failed: %s", type(error).__name__)
            raise HTTPException(503, "Feature database is unavailable") from error
        if row is None:
            raise HTTPException(404, "Unknown feature_id")
        return row[0]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = DigitModel.load()
    app.state.feature_store = FeatureStore.from_environment()
    logger.info("Loaded %s version %s from %s", MODEL_NAME, MODEL_VERSION, MODEL_PATH)
    yield


app = FastAPI(title="MNIST Open Inference Protocol", version=SERVER_VERSION, lifespan=lifespan)


@app.exception_handler(StarletteHTTPException)
async def http_error(_request: Request, error: StarletteHTTPException) -> JSONResponse:
    return JSONResponse({"error": str(error.detail)}, status_code=error.status_code, headers=error.headers)


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, error: RequestValidationError) -> JSONResponse:
    problem = error.errors()[0]
    location = ".".join(str(part) for part in problem["loc"])
    return JSONResponse({"error": f"{location}: {problem['msg']}"}, status_code=400)


def get_model(request: Request, model_name: str, model_version: str | None) -> DigitModel:
    if model_name != MODEL_NAME or model_version not in (None, MODEL_VERSION):
        raise HTTPException(404, "Model or model version not found")
    return request.app.state.model


@app.get("/v2")
def server_metadata(request: Request) -> dict[str, Any]:
    extensions = ["db_features"] if request.app.state.feature_store is not None else []
    return {"name": "mnist-inference", "version": SERVER_VERSION, "extensions": extensions}


@app.get("/v2/health/live")
def server_live() -> dict[str, bool]:
    return {"live": True}


@app.get("/v2/health/ready")
def server_ready(request: Request) -> dict[str, bool]:
    if not hasattr(request.app.state, "model"):
        raise HTTPException(503, "Model is loading")
    return {"live": True}


@app.get("/v2/models/{model_name}/ready")
@app.get("/v2/models/{model_name}/versions/{model_version}/ready")
def model_ready(request: Request, model_name: str, model_version: str | None = None) -> dict[str, Any]:
    get_model(request, model_name, model_version)
    return {"name": MODEL_NAME, "ready": True}


@app.get("/v2/models/{model_name}")
@app.get("/v2/models/{model_name}/versions/{model_version}")
def model_metadata(request: Request, model_name: str, model_version: str | None = None) -> dict[str, Any]:
    model = get_model(request, model_name, model_version)
    return {
        "name": MODEL_NAME,
        "versions": [MODEL_VERSION],
        "platform": "onnx_onnxv1",
        "inputs": [model.input.metadata()],
        "outputs": [model.output.metadata(), DIGIT_OUTPUT.metadata()],
    }


@app.post("/v2/models/{model_name}/infer")
@app.post("/v2/models/{model_name}/versions/{model_version}/infer")
def infer(
    request: Request,
    body: InferenceRequest,
    model_name: str,
    model_version: str | None = None,
) -> dict[str, Any]:
    model = get_model(request, model_name, model_version)
    if len(body.inputs) != 1:
        raise HTTPException(400, "Expected one input tensor")
    output_specs = {spec.name: spec for spec in (model.output, DIGIT_OUTPUT)}
    output_names = [output.name for output in body.outputs] if body.outputs else list(output_specs)
    unique_names = set(output_names)
    if len(unique_names) != len(output_names) or not unique_names <= output_specs.keys():
        raise HTTPException(400, f"Expected distinct outputs from {', '.join(output_specs)}")
    values = body.inputs[0].as_array(model.input)
    feature_id = (body.parameters or {}).get("feature_id")
    if feature_id is not None:
        if not isinstance(feature_id, str) or not 1 <= len(feature_id) <= 64:
            raise HTTPException(400, "feature_id must be a string of 1 to 64 characters")
        feature_store = request.app.state.feature_store
        if feature_store is None:
            raise HTTPException(503, "Feature database is not configured")
        values *= np.float32(feature_store.pixel_gain(feature_id))
    scores = model.predict(values)
    if not np.isfinite(scores).all():
        raise HTTPException(400, "Input values exceed the model's numerical range")
    output_data = {
        model.output.name: scores.ravel().tolist(),
        DIGIT_OUTPUT.name: [int(np.argmax(scores))],
    }
    response = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "outputs": [{**output_specs[name].metadata(), "data": output_data[name]} for name in output_names],
    }
    if body.id is not None:
        response["id"] = body.id
    return response
