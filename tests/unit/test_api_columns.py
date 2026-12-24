from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from property_value_estimator.core.config import FEATURE_COLUMNS
from property_value_estimator.entrypoints.api import PropertyInput, get_demographics
from property_value_estimator.infrastructure.db.entities.raw.zipcode_demographics import (
    RawZipcodeDemographics,
)


def test_the_api_sends_every_column_that_training_uses():
    """The model service rejects a request that lacks one of the model's columns."""
    engine = create_engine("sqlite://")
    RawZipcodeDemographics.__table__.create(engine)
    values = {
        c.name: float(i)
        for i, c in enumerate(RawZipcodeDemographics.__table__.columns)
        if c.name != "zipcode"
    }
    with Session(engine) as db:
        db.add(RawZipcodeDemographics(zipcode="98001", **values))
        db.commit()
        demographics = get_demographics(db, 98001)

    assert set(FEATURE_COLUMNS) <= set(PropertyInput.model_fields) | set(demographics)
    assert demographics == {name: values[name] for name in demographics}
