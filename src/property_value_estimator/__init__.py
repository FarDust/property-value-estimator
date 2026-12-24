import os

# Runs live in ./mlruns, a file store that MLflow now refuses unless this is set.
# See docs/adr/python_313_dependencies_adr.md.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")


def main() -> None:
    print("Hello from phdata!")
