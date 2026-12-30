from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_model_image_python_can_be_chosen_from_compose():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    build = compose["services"]["model-api"]["build"]
    dockerfile = (ROOT / build["dockerfile"]).read_text().splitlines()
    default = next(
        line.removeprefix("ARG MODEL_PYTHON=")
        for line in dockerfile
        if line.startswith("ARG MODEL_PYTHON=")
    )

    assert build.get("args") == {"MODEL_PYTHON": f"${{MODEL_PYTHON:-{default}}}"}
