# Mesh Resource Model API

API gives access to the exported `mesh_recommender.ipynb` models. It predicts FPGA resource usage for one mesh configuration and returns recommended mesh configurations for a requested core count and board limits.

## Required artifact

Run `mesh_recommender.ipynb` through the export cell. It creates:

```text
mesh_recommender_outputs/model_artifacts/mesh_recommender.joblib
```

The API loads this artifact. It contains:

- production models trained on all available mesh data;
- feature column order;
- prediction safety margins;
- precomputed candidate predictions for observed and generated topologies;
- actual resource values and prediction errors for observed configurations.

## Start

Install runtime dependencies if needed:

```bash
pip install fastapi uvicorn joblib pandas numpy scikit-learn
```

The exported artifacts were created with `scikit-learn==1.6.1`, so the project dependency file pins this version:

```bash
pip install -r requirements-api.txt
```

Start the service from the repository root:

```bash
uvicorn model_api:app --reload
```

Interactive OpenAPI documentation will be available at:

```text
http://127.0.0.1:8000/docs
```

## Endpoints

### `GET /health`

Checks whether the service can see the exported artifact.

Example response:

```json
{
  "status": "ok",
  "artifact_path": "mesh_recommender_outputs/model_artifacts/mesh_recommender.joblib",
  "candidate_count": 15546
}
```

If the artifact is missing, the endpoint returns `status: "missing_artifact"`.

### `GET /metadata`

Returns model metadata: targets, feature columns, available model names and candidate core counts.

### `POST /predict`

Predicts resource usage for a single mesh configuration.

Request:

```json
{
  "config": {
    "axis_data_width": 32,
    "max_routers_x": 4,
    "max_routers_y": 4,
    "buffer_depth": 16
  }
}
```

`routers_count` is optional. If omitted, it is calculated as `max_routers_x * max_routers_y`.

Optional `model_name` can be passed to force a specific model:

```json
{
  "config": {
    "axis_data_width": 32,
    "max_routers_x": 4,
    "max_routers_y": 4,
    "buffer_depth": 16
  },
  "model_name": "Gradient Boosting"
}
```

Response fields:

- `predictions`: raw predicted `alms`, `registers`, `memory_bits`;
- `prediction_margins`: safety margin from test RMSE;
- `conservative_predictions`: `prediction + margin`.

### `POST /recommend`

Returns feasible mesh configurations for a requested core count and FPGA board limits.

Request:

```json
{
  "requested_core_count": 16,
  "board_limits": {
    "alms": 70000,
    "registers": 55000,
    "memory_bits": 160000
  },
  "top_n": 10,
  "allow_lower_core_fallback": true,
  "strategy": "balanced"
}
```

Supported `strategy` values:

- `balanced`: balances resource margin, resource cost and performance;
- `min_resources`: prefers lower resource usage;
- `max_bandwidth`: prefers higher `axis_data_width` and `buffer_depth`.

Response fields:

- `mode`: `exact_core_count`, `lower_core_fallback` or `no_feasible_exact_match`;
- `recommendations`: feasible candidates sorted by the selected strategy;
- known `observed_config` recommendations include `actual_alms`, `actual_registers`, `actual_memory_bits` and `*_prediction_error` fields with `prediction - actual`;
- `rejected_candidates`: closest infeasible candidates with `rejection_reason`.

## Notes

For known mesh topologies, the API uses the selected interpolation model from the notebook: `Gradient Boosting`. For generated new topologies, it uses `Ridge`, because the notebook marks it as the more stable extrapolation model.
