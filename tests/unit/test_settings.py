import pytest
from sqlalchemy import create_engine

from property_value_estimator.core.settings import DatabaseSettings


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("postgresql://u:p@db:5432/x", "postgresql+psycopg2://u:p@db:5432/x"),
        ("postgresql+psycopg2://u:p@db/x", "postgresql+psycopg2://u:p@db/x"),
        ("sqlite:///./x.db", "sqlite:///./x.db"),
    ],
)
def test_database_uri_names_an_installed_driver(given, expected):
    """The settings URI must load a driver that this project installs."""
    uri = DatabaseSettings(uri=given).uri

    assert uri == expected
    create_engine(uri)
