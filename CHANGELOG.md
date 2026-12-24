# Changelog

## 0.2.1

- Send the model service every demographic column that training uses. Before, `/predict` failed with every model that needs them, among them the latest one.

## 0.2.0

- Require Python 3.12 or newer and pin 3.13. See `docs/adr/python_313_dependencies_adr.md`.
- Update all dependencies, among them numpy 2.x, pandas 3.x, scikit-learn 1.10, SQLAlchemy 2.1, XGBoost 3.5 and MLflow 3.19.
- Keep `postgresql://` URLs working with SQLAlchemy 2.1.
- Keep the model registry in `./mlruns` working, and keep saving models with cloudpickle.
- Install without `nvidia-nccl`, which only distributed GPU training uses.
