# Property Value Estimator

A machine learning model that predicts residential property values using house characteristics and demographic data.

## Features

- Predicts property prices based on house features (bedrooms, bathrooms, square footage, etc.)
- Incorporates local demographic data for improved accuracy
- Built with scikit-learn and MLflow tracking
- Kubeflow pipeline for training and deployment
- FastAPI service for real-time predictions

## Architecture

The model uses a combination of:

- House characteristics (living space, lot size, number of rooms)
- Location-based demographic features (population, income, urban/suburban distribution)
- Engineered features for better prediction accuracy

## Quick Start

### Prerequisites

- Python 3.13 (3.12 also works); uv installs it if it is missing
- uv package manager

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd phdata

# Install dependencies
uv sync
```


### Training the Model

Before training the model, you must run the following commands to set up the database and migrate data:

```fish
uv run alembic upgrade head
uv run python scripts/migrate_data.py migrate-all
```

Then, to train the model, run:

```fish
uv run property-value-estimator-pipeline run-docker/run-local
```

The output of the training pipeline will be saved in the `pipeline_outputs/` directory.

### Making Predictions

```bash
# Start the prediction service
uv run phdata serve

# The API will be available at http://localhost:8000
# Visit http://localhost:8000/docs for interactive API documentation
```

## Project Structure

- `src/property_value_estimator/` - Main application code
- `assets/queries/` - SQL feature engineering queries
- `pipeline_outputs/` - Training pipeline results and artifacts
- `alembic/` - Database migration scripts

## Development

The project uses:

- **MLflow** for experiment tracking and model versioning
- **Kubeflow Pipelines** for orchestrating training workflows
- **FastAPI** for serving predictions
- **SQLAlchemy** with Alembic for data management
- **uv** for dependency management

## Model Performance

Training results and model metrics are tracked in MLflow and stored in the `pipeline_outputs/` directory after each training run.

## Useful Commands

### MLflow UI
To check experiment tracking, run:

```fish
MLFLOW_ALLOW_FILE_STORE=true uv run mlflow ui --backend-store-uri ./mlruns --port 5051
```
Then open [http://localhost:5051](http://localhost:5051) in your browser.

### Run Tests
To run all tests using `uv`:

```fish
uv run pytest tests
```

### Docker Compose
To build and start all services in the background:

```fish
docker compose up -d --build
```

The model image runs Python 3.13. For a model saved before 0.2.0, train it again or build with Python 3.10:

```fish
MODEL_PYTHON=3.10 docker compose up -d --build
```

- The FastAPI prediction service will be available at [http://localhost:8000](http://localhost:8000)
- The MLflow model API will be available at [http://localhost:5000](http://localhost:5000)

#### Main Entrypoints
The following commands are available via `uv run` (from pyproject.toml):

- `property-value-estimator-pipeline` — Kubeflow pipeline CLI
- `property-value-estimator-api` — FastAPI prediction service
- `property-value-estimator-model` — MLflow model server CLI

Example usage:

```fish
uv run property-value-estimator-pipeline --help
uv run property-value-estimator-api --help
uv run property-value-estimator-model --help
```
