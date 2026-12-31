"""Record eval runs in MLflow, so every score stays tied to what produced it."""

import hashlib
import os
import subprocess

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402  (reads the setting above when imported)

from rag import config

EXPERIMENT = "retrieval"


def connect():
    """Use MLFLOW_TRACKING_URI if set, otherwise a local database in the project folder."""
    if os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_experiment(EXPERIMENT)
        return
    mlflow.set_tracking_uri(f"sqlite:///{(config.ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(config.ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def git(*args: str) -> str | None:
    result = subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def log_run(params: dict, metrics: dict, per_question: list[dict], questions: bytes, note: str):
    changes = git("status", "--porcelain")
    tags = {
        # MLflow records the git commit itself. "true" here means that commit alone
        # can't reproduce this run.
        "uncommitted_changes": "unknown" if changes is None else str(bool(changes)).lower(),
    }
    if note:
        tags["mlflow.note.content"] = note
    name = f"{params['mode']}-{params['max_chunk_tokens']}"
    with mlflow.start_run(run_name=name, tags=tags):
        # Scores are only comparable between runs with the same question set.
        mlflow.log_params(params | {"questions_hash": hashlib.sha256(questions).hexdigest()[:12]})
        mlflow.log_metrics(metrics)
        columns = {key: [row[key] for row in per_question] for key in per_question[0]}
        mlflow.log_table(columns, "per_question.json")
