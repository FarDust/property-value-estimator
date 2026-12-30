# Python 3.13 and current libraries

Status: accepted, 2026-12-23

## Context

The project ran on Python 3.10 with scikit-learn 1.3 and pandas 2.1 pinned. Projects should run on Python 3.12 or newer and share library versions, so that uv can share the installed files between them.

## Decision

- Pin Python 3.13; allow 3.12. The Docker images and the KFP components use `python:3.13-slim`, because the package no longer installs on 3.10.
- Raise every dependency to its current release.
- Name `psycopg2` in PostgreSQL URLs that name no driver (`src/property_value_estimator/core/settings.py`). SQLAlchemy 2.1 reads `postgresql://` as psycopg 3, which is not installed, and `docker-compose.yml` uses that form.
- Set `MLFLOW_ALLOW_FILE_STORE` when the package is imported. MLflow now refuses a file store such as `./mlruns` without it. A value set by the user wins.
- Save models with cloudpickle, as before. MLflow now defaults to skops, which rejects XGBoost models unless their types are listed.
- Exclude `nvidia-nccl-cu13`. XGBoost loads it only for distributed GPU training.

## Alternatives

- Move the registry to SQLite with `mlflow migrate-filestore`, as MLflow recommends. `serve`, `copy-model` and the model image read the files in `mlruns` directly, so this is a change of its own.
- Move to psycopg 3: a larger change that needs a test against a real database.
- Save with skops: safer to load, but it changes the format of the served models.

## Consequences

- kfp and MLflow hold back `protobuf` (below 7), `urllib3` (2.8.0) and `pyarrow` (below 27), so these three are not shared with the other projects.
- Models saved before 0.2.0 load and predict the same in this environment. Their own `requirements.txt` pins packages for Python 3.10, so their Docker image needs `--build-arg MODEL_PYTHON=3.10`, or `MODEL_PYTHON=3.10` in the environment of `docker compose`.
- A model trained now differs slightly from one trained before: R² 0.8446 instead of 0.8449 on the same split.
- MLflow keeps the file store in maintenance mode, so the move to a database is still to come.

## Verification

Eight saved models give identical predictions for all 21,613 houses before and after. The 100 end-to-end tests pass in both with saved model version 4, and fail in both with versions 5 and 7, because the API does not send all the columns that those models need. Not run: Docker builds, PostgreSQL and the full KFP pipeline.
