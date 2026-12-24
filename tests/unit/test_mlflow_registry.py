import mlflow
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBRegressor

from property_value_estimator.model.serving.mlflow import MLflowRegistry


def test_model_registered_in_a_file_store_loads_and_predicts(tmp_path):
    """The pipeline registers its model in ./mlruns, and serving loads it from there."""
    data = pd.DataFrame({"a": np.arange(20.0), "price": np.arange(20.0) * 2})
    model = make_pipeline(RobustScaler(), XGBRegressor(n_estimators=5))
    model.fit(data[["a"]].to_numpy(), data["price"].to_numpy())

    registry = MLflowRegistry(
        tracking_uri=f"file://{tmp_path / 'mlruns'}",
        artifact_path="model",
        experiment_name="test",
    )
    registry.setup()
    uri = registry.register_model(
        model=model,
        model_name="property_estimator",
        parameters={},
        metrics={"mae": 1.0},
        train_data=data,
        target_column="price",
    )

    loaded = mlflow.pyfunc.load_model(uri)
    np.testing.assert_allclose(
        loaded.predict(data[["a"]]), model.predict(data[["a"]].to_numpy())
    )
