"""Weights & Biases helpers shared by every experiment of milestone 2.

The API key, entity (team workspace) and project are read from the local .env file
(WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT), never hard-coded. Import this module (or
wandb) before sklearn, as recommended by the W&B documentation.
"""

import hashlib
import json
import os
from pathlib import Path

import joblib
import wandb
from dotenv import load_dotenv

from ift6758.models.data import PROJECT_ROOT

MODEL_DIR = PROJECT_ROOT / "data" / "models" / "milestone_2"  # ignored by Git
MODEL_REGISTRY = "wandb-registry-model"


def file_sha256(path):
    """SHA-256 of a file, used to know exactly which version of the data a run used."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def xgboost_hyperparameters(model):
    """Hyperparameters really used by a fitted XGBClassifier, defaults included."""
    booster = model.get_booster()
    params = json.loads(booster.save_config())["learner"]["gradient_booster"]["tree_train_param"]
    return {
        "n_estimators": booster.num_boosted_rounds(),
        "max_depth": int(params["max_depth"]),
        "learning_rate": float(params["learning_rate"]),
    }


def init_run(name, job_type, tags, config, dataset=None):
    """Start a W&B run in the team workspace.

    Args:
        name: Run name shown in the W&B interface.
        job_type: Short label grouping runs (e.g. "part5-q1").
        tags: List of tags.
        config: Dict of everything needed to reproduce the run.
        dataset: Optional path of the data file; its name and SHA-256 are added to the config.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    config = dict(config)
    if dataset is not None:
        config["dataset"] = Path(dataset).name
        config["dataset_sha256"] = file_sha256(dataset)
    return wandb.init(
        entity=os.environ["WANDB_ENTITY"],
        project=os.environ["WANDB_PROJECT"],
        name=name,
        job_type=job_type,
        tags=tags,
        config=config,
    )


def log_evaluation(run, metrics, main_model, figures):
    """Log validation metrics and figures to an open run.

    Args:
        run: The run returned by init_run().
        metrics: DataFrame from evaluation.metrics_table(), one row per model.
        main_model: Row of `metrics` for the model of this run; logged as val/auc, val/log_loss, val/brier.
        figures: Dict {W&B key: path of a saved PNG}.
    """
    row = metrics.loc[main_model]
    run.log({"val/auc": row["AUC"], "val/log_loss": row["Log loss"], "val/brier": row["Brier"]})
    # The other models of the comparison are kept in the summary for reference.
    for name, other in metrics.iterrows():
        key = name.lower().replace(" - ", "_").replace(" + ", "_").replace(" ", "_")
        run.summary[f"compare/{key}/auc"] = other["AUC"]
        run.summary[f"compare/{key}/log_loss"] = other["Log loss"]
    run.log({key: wandb.Image(str(path)) for key, path in figures.items()})


def log_model(run, model, features, name, tags, metadata=None):
    """Save a fitted model, log it to the run as a "model" artifact and register it.

    The model is dumped with joblib together with its feature list, so it can be reloaded
    and applied to a new table (part 7). It is linked to the registry collection `name`
    (one collection per model), which is created on the first link.

    Args:
        run: The run returned by init_run().
        model: Fitted scikit-learn compatible model.
        features: List of feature columns the model expects.
        name: Artifact and registry collection name (e.g. "xg-lr-distance").
        tags: Informative tags stored on the artifact.
        metadata: Optional dict stored with the artifact.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{name}.joblib"
    joblib.dump({"model": model, "features": list(features)}, path)

    artifact = wandb.Artifact(name, type="model", metadata=metadata or {})
    artifact.add_file(str(path))
    logged = run.log_artifact(artifact)
    logged.wait()
    # Tags can only be set on an artifact that is already logged.
    logged.tags = list(tags)
    logged.save()
    run.link_artifact(logged, target_path=f"{MODEL_REGISTRY}/{name}")
    return path
