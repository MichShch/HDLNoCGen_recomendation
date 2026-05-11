from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


DEFAULT_ARTIFACT_PATH = Path("mesh_recommender_outputs/model_artifacts/mesh_recommender.joblib")
DEFAULT_CANDIDATE_PREDICTIONS_PATH = Path("mesh_recommender_outputs/mesh_all_candidate_predictions.csv")


class MeshConfig(BaseModel):
    axis_data_width: int = Field(..., gt=0)
    max_routers_x: int = Field(..., gt=0)
    max_routers_y: int = Field(..., gt=0)
    buffer_depth: int = Field(..., gt=0)
    routers_count: int | None = Field(default=None, gt=0)


class BoardLimits(BaseModel):
    alms: float = Field(..., gt=0)
    registers: float = Field(..., gt=0)
    memory_bits: float = Field(..., gt=0)


class PredictRequest(BaseModel):
    config: MeshConfig
    model_name: str | None = None


class RecommendRequest(BaseModel):
    requested_core_count: int = Field(..., gt=0)
    board_limits: BoardLimits
    top_n: int = Field(default=10, ge=1, le=100)
    allow_lower_core_fallback: bool = True
    strategy: Literal["balanced", "min_resources", "max_bandwidth"] = "balanced"


def load_artifact(path: Path = DEFAULT_ARTIFACT_PATH) -> dict:
    if not path.exists():
        raise RuntimeError(
            f"Model artifact was not found: {path}. "
            "Run mesh_recommender.ipynb through the export cell first."
        )
    return joblib.load(path)


def model_to_dict(model: BaseModel) -> dict:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def normalize_config(config: MeshConfig) -> dict:
    values = model_to_dict(config)
    if values["routers_count"] is None:
        values["routers_count"] = values["max_routers_x"] * values["max_routers_y"]
    return values


def prepare_mesh_features(rows: list[dict], feature_columns: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows).copy()

    df["edge_routers_count"] = 2 * df["max_routers_x"] + 2 * df["max_routers_y"] - 4
    df["inner_routers_count"] = (
        (df["max_routers_x"] - 2).clip(lower=0) * (df["max_routers_y"] - 2).clip(lower=0)
    )
    df["mesh_aspect_ratio"] = df["max_routers_x"] / df["max_routers_y"]
    df["mesh_area"] = df["max_routers_x"] * df["max_routers_y"]
    df["mesh_perimeter"] = 2 * (df["max_routers_x"] + df["max_routers_y"])
    df["buffer_total"] = df["buffer_depth"] * df["routers_count"]
    df["axis_width_x_routers"] = df["axis_data_width"] * df["routers_count"]
    df["buffer_depth_adjusted"] = (
        df["buffer_depth"]
        - df["buffer_depth"] / df["routers_count"] * 4 * 3 / 5
        - df["buffer_depth"]
        / df["routers_count"]
        * ((df["max_routers_x"] - 2 + df["max_routers_y"] - 2) * 2)
        * 4
        / 5
    )

    for column in [
        "axis_data_width",
        "max_routers_x",
        "max_routers_y",
        "buffer_depth",
        "routers_count",
        "edge_routers_count",
        "inner_routers_count",
        "mesh_area",
        "mesh_perimeter",
        "buffer_total",
        "axis_width_x_routers",
    ]:
        df[f"{column}_log2"] = np.log2(df[column].clip(lower=1))

    missing = [column for column in feature_columns if column not in df.columns]
    if missing:
        raise HTTPException(status_code=500, detail=f"Missing feature columns: {missing}")

    return df[feature_columns].copy()


def to_records(df: pd.DataFrame) -> list[dict]:
    clean_df = df.replace({np.nan: None})
    return [{key: json_safe(value) for key, value in row.items()} for row in clean_df.to_dict(orient="records")]


def json_safe(value):
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    return value


def enrich_candidate_actuals(
    candidate_predictions: pd.DataFrame,
    base_config_columns: list[str],
    targets: list[str],
    predictions_path: Path = DEFAULT_CANDIDATE_PREDICTIONS_PATH,
) -> pd.DataFrame:
    actual_columns = [
        column
        for target in targets
        for column in [
            f"actual_{target}",
            f"{target}_prediction_error",
            f"{target}_prediction_error_%",
        ]
    ]

    if all(column in candidate_predictions.columns for column in actual_columns):
        return candidate_predictions
    if not predictions_path.exists():
        return candidate_predictions

    exported_predictions = pd.read_csv(predictions_path)
    available_actual_columns = [
        column for column in actual_columns if column in exported_predictions.columns
    ]
    if not available_actual_columns:
        return candidate_predictions

    duplicate_columns = [
        column for column in available_actual_columns if column in candidate_predictions.columns
    ]
    if duplicate_columns:
        candidate_predictions = candidate_predictions.drop(columns=duplicate_columns)

    actual_lookup = exported_predictions[base_config_columns + available_actual_columns].drop_duplicates(
        subset=base_config_columns,
        keep="first",
    )
    return candidate_predictions.merge(actual_lookup, on=base_config_columns, how="left")


class MeshModelService:
    def __init__(self, artifact_path: Path = DEFAULT_ARTIFACT_PATH) -> None:
        self.artifact_path = artifact_path
        self.artifact = load_artifact(artifact_path)
        self.targets = list(self.artifact["targets"])
        self.base_config_columns = list(self.artifact["base_config_columns"])
        self.feature_columns = list(self.artifact["feature_columns"])
        self.production_models = self.artifact["production_models"]
        self.prediction_margins = self.artifact["prediction_margins"]
        self.candidate_predictions = self.artifact["candidate_predictions"].copy()
        self.candidate_predictions = enrich_candidate_actuals(
            self.candidate_predictions,
            self.base_config_columns,
            self.targets,
        )
        self.known_topologies = {tuple(value) for value in self.artifact["known_topologies"]}
        self.selected_model_name = self.artifact["selected_model_name"]
        self.new_topology_model_name = self.artifact["new_topology_model_name"]

    def choose_model_name(self, config: dict, requested_model_name: str | None = None) -> str:
        if requested_model_name is not None:
            if requested_model_name not in self.production_models:
                raise HTTPException(status_code=400, detail=f"Unknown model_name: {requested_model_name}")
            return requested_model_name

        topology = (config["max_routers_x"], config["max_routers_y"])
        if topology in self.known_topologies:
            return self.selected_model_name
        return self.new_topology_model_name

    def predict(self, request: PredictRequest) -> dict:
        config = normalize_config(request.config)
        model_name = self.choose_model_name(config, request.model_name)
        features = prepare_mesh_features([config], self.feature_columns)

        predictions = {}
        conservative = {}
        margins = {}
        for target in self.targets:
            prediction = float(max(self.production_models[model_name][target].predict(features)[0], 0))
            margin = float(self.prediction_margins[(model_name, target)])
            predictions[target] = prediction
            margins[target] = margin
            conservative[target] = prediction + margin

        return {
            "config": config,
            "model_name": model_name,
            "predictions": predictions,
            "prediction_margins": margins,
            "conservative_predictions": conservative,
        }

    def add_limit_columns(self, candidates: pd.DataFrame, board_limits: dict) -> pd.DataFrame:
        result = candidates.copy()

        for target in self.targets:
            predicted_column = f"predicted_{target}"
            margin_column = f"{target}_prediction_margin"
            conservative_column = f"conservative_{target}"
            limit = board_limits[target]

            if margin_column not in result.columns:
                result[margin_column] = result["prediction_model"].map(
                    lambda model_name: self.prediction_margins[(model_name, target)]
                )

            result[conservative_column] = result[predicted_column] + result[margin_column]
            result[f"{target}_limit"] = limit
            result[f"{target}_raw_margin"] = limit - result[predicted_column]
            result[f"{target}_margin"] = limit - result[conservative_column]
            result[f"{target}_margin_%"] = result[f"{target}_margin"] / limit * 100
            result[f"{target}_overuse"] = (result[conservative_column] - limit).clip(lower=0)
            result[f"{target}_usage_%"] = result[conservative_column] / limit * 100
            result[f"{target}_raw_usage_%"] = result[predicted_column] / limit * 100

        result["is_feasible"] = result[[f"{target}_overuse" for target in self.targets]].eq(0).all(axis=1)
        result["min_margin_%"] = result[[f"{target}_margin_%" for target in self.targets]].min(axis=1)
        result["resource_cost_ratio"] = result[[f"{target}_usage_%" for target in self.targets]].sum(axis=1)
        result["limiting_resource"] = (
            result[[f"{target}_margin_%" for target in self.targets]]
            .idxmin(axis=1)
            .str.replace("_margin_%", "", regex=False)
        )

        source_rank = {"observed_config": 0, "generated_topology": 1}
        result["candidate_source_rank"] = result["candidate_source"].map(source_rank).fillna(2)
        result["performance_score"] = (
            result["axis_data_width"].rank(pct=True)
            + result["buffer_depth"].rank(pct=True)
            + result["core_count"].rank(pct=True)
        )
        result["recommendation_score"] = (
            result["min_margin_%"] + 5 * result["performance_score"] - 0.05 * result["resource_cost_ratio"]
        )
        return result

    def format_rejection_reason(self, row: pd.Series) -> str:
        exceeded = []
        for target in self.targets:
            overuse = row[f"{target}_overuse"]
            if overuse > 0:
                margin = row[f"{target}_prediction_margin"]
                exceeded.append(f"{target}: +{overuse:.0f} with safety margin {margin:.0f}")
        if not exceeded:
            return "passes limits"
        return "; ".join(exceeded)

    def sort_recommendations(self, recommendations: pd.DataFrame, strategy: str) -> pd.DataFrame:
        if strategy == "min_resources":
            sort_columns = ["core_distance", "candidate_source_rank", "resource_cost_ratio", "min_margin_%"]
            ascending = [True, True, True, False]
        elif strategy == "max_bandwidth":
            sort_columns = [
                "core_distance",
                "candidate_source_rank",
                "axis_data_width",
                "buffer_depth",
                "min_margin_%",
            ]
            ascending = [True, True, False, False, False]
        elif strategy == "balanced":
            sort_columns = ["core_distance", "candidate_source_rank", "recommendation_score", "min_margin_%"]
            ascending = [True, True, False, False]
        else:
            raise HTTPException(status_code=400, detail=f"Unknown recommendation strategy: {strategy}")

        return recommendations.sort_values(sort_columns, ascending=ascending)

    def recommend(self, request: RecommendRequest) -> dict:
        board_limits = model_to_dict(request.board_limits)
        scored = self.add_limit_columns(self.candidate_predictions, board_limits)
        scored["core_distance"] = request.requested_core_count - scored["core_count"]
        scored["abs_core_distance"] = scored["core_distance"].abs()
        scored["rejection_reason"] = scored.apply(self.format_rejection_reason, axis=1)

        exact_feasible = scored[
            scored["is_feasible"] & scored["core_count"].eq(request.requested_core_count)
        ].copy()
        if not exact_feasible.empty:
            mode = "exact_core_count"
            recommendations = exact_feasible
        elif request.allow_lower_core_fallback:
            recommendations = scored[
                scored["is_feasible"] & scored["core_count"].lt(request.requested_core_count)
            ].copy()
            mode = "lower_core_fallback"
        else:
            recommendations = scored.iloc[0:0].copy()
            mode = "no_feasible_exact_match"

        if not recommendations.empty:
            recommendations = self.sort_recommendations(recommendations, request.strategy).head(request.top_n)

        rejected = (
            scored[~scored["is_feasible"]]
            .sort_values(
                ["abs_core_distance", "candidate_source_rank", "resource_cost_ratio", "min_margin_%"],
                ascending=[True, True, True, False],
            )
            .head(request.top_n)
        )

        return {
            "mode": mode,
            "strategy": request.strategy,
            "requested_core_count": request.requested_core_count,
            "board_limits": board_limits,
            "recommendations": to_records(recommendations),
            "rejected_candidates": to_records(rejected),
        }


app = FastAPI(title="Mesh Resource Model API", version="1.0.0")
_service: MeshModelService | None = None


def get_service() -> MeshModelService:
    global _service
    if _service is None:
        try:
            _service = MeshModelService()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _service


@app.get("/health")
def health() -> dict:
    artifact_exists = DEFAULT_ARTIFACT_PATH.exists()
    if not artifact_exists:
        return {
            "status": "missing_artifact",
            "artifact_path": str(DEFAULT_ARTIFACT_PATH),
            "candidate_count": 0,
        }
    service = get_service()
    return {
        "status": "ok",
        "artifact_path": str(service.artifact_path),
        "candidate_count": int(len(service.candidate_predictions)),
    }


@app.get("/metadata")
def metadata() -> dict:
    service = get_service()
    return {
        "targets": service.targets,
        "base_config_columns": service.base_config_columns,
        "feature_columns": service.feature_columns,
        "available_models": sorted(service.production_models.keys()),
        "selected_model_name": service.selected_model_name,
        "new_topology_model_name": service.new_topology_model_name,
        "available_core_counts": [
            int(value) for value in sorted(service.candidate_predictions["core_count"].unique().tolist())
        ],
    }


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    service = get_service()
    return service.predict(request)


@app.post("/recommend")
def recommend(request: RecommendRequest) -> dict:
    service = get_service()
    return service.recommend(request)
