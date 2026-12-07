"""
If you are in the same directory as this file (app.py), you can run run the app using waitress:

    $ waitress-serve --listen=0.0.0.0:<PORT> app:app

waitress can be installed via:

    $ uv add waitress

"""
import os
import re
import threading
from pathlib import Path
import logging
from flask import Flask, jsonify, request, abort
import sklearn
import pandas as pd
import joblib
import wandb
from dotenv import load_dotenv


LOG_FILE = os.environ.get("FLASK_LOG", "flask.log")


app = Flask(__name__)


# Any initialization before the first request (e.g. load model, setup logging handler, etc.)
# goes here: this code runs once, when the app starts.

# TODO: setup basic logging configuration
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
app.logger.info("Demarrage du service de prediction")


# TODO: any other initialization before the first request (e.g. load default model)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)
os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")

MODEL_DIR = Path(os.environ.get("MODEL_DIR", PROJECT_ROOT / "data" / "models" / "serving"))
DEFAULT_WORKSPACE = "wandb-registry-model"
DEFAULT_MODEL = "xg-lr-distance-angle"
DEFAULT_VERSION = "v0"

# Etat du modele actif : remplace en une seule affectation (jamais modifie sur place),
# pour qu'une requete ne voie jamais un nouveau modele avec les anciennes features.
current = {"name": None, "model": None, "features": None}
swap_lock = threading.Lock()
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_name(value, label):
    """Refuse tout ce qui pourrait sortir du dossier des modeles (chemins, '..', '/')."""
    if not isinstance(value, str) or not SAFE_NAME.match(value) or ".." in value:
        raise ValueError(f"{label} invalide : {value!r}")
    return value


def model_path(model, version):
    return MODEL_DIR / f"{model}_{version}" / f"{model}.joblib"


def download_model(workspace, model, version):
    """Telecharge le modele ; le cache est indexe par la version reelle (v0, v1...), pas par
    un alias comme 'latest' qui peut pointer vers une autre version plus tard."""
    artifact_path = f"{workspace}/{model}:{version}"
    try:
        resolved = wandb.Api().artifact(artifact_path)
    except Exception as error:
        cached = model_path(model, version)
        if cached.exists():
            app.logger.warning("Registre injoignable (%s), on utilise le cache %s", error, cached)
            return cached
        raise
    real_version = resolved.version
    path = model_path(model, real_version)
    if path.exists():
        app.logger.info("Modele %s:%s (demande : %s) deja en cache, pas de telechargement",
                        model, real_version, version)
        return path
    app.logger.info("Telechargement de %s (version reelle %s)", artifact_path, real_version)
    resolved.download(root=str(path.parent))
    return path


def load_model(workspace, model, version):
    global current
    validate_name(model, "model")
    validate_name(version, "version")
    with swap_lock:
        path = download_model(workspace, model, version)
        bundle = joblib.load(path)
        current = {
            "name": f"{model}:{version}",
            "model": bundle["model"],
            "features": bundle["features"],
        }
    app.logger.info("Modele charge : %s (features : %s)", current["name"], current["features"])

try:
    load_model(DEFAULT_WORKSPACE, DEFAULT_MODEL, DEFAULT_VERSION)
except Exception as error:
    app.logger.error("Impossible de charger le modele par defaut : %s", error)


@app.route("/logs", methods=["GET"])
def logs():
    """Reads data from the log file and returns them as the response"""
    
    # TODO: read the log file specified and return the data
    log_path = Path(LOG_FILE)
    if not log_path.exists():
        return jsonify({"logs": []})
    lines = log_path.read_text(encoding="utf-8").splitlines()
    return jsonify({"logs": lines})


@app.route("/active_model", methods=["GET"])
def active_model():
    """Return the model currently served and the features it expects."""
    state = current
    return jsonify({"name": state["name"], "features": state["features"]})


@app.route("/models", methods=["GET"])
def models():
    """List the models available in the W&B registry, with their versions."""
    try:
        collections = wandb.Api().registry("model").collections()
        available = {c.name: [a.version for a in c.artifacts()] for c in collections}
    except Exception as error:
        app.logger.exception("Could not list the registry models: %s", error)
        return jsonify({"success": False, "error": str(error)}), 500
    return jsonify({"success": True, "workspace": DEFAULT_WORKSPACE, "models": available})


@app.route("/download_registry_model", methods=["POST"])
def download_registry_model():
    """
    Handles POST requests made to http://IP_ADDRESS:PORT/download_registry_model

    The Wandb API key should be retrieved from the ${WANDB_API_KEY} environment variable.

    Recommend (but not required) json with the schema:

        {
            workspace: (required),
            model: (required),
            version: (required),
            ... (other fields if needed) ...
        }
    
    """
    # Get POST json data
    json = request.get_json(silent=True)
    app.logger.info(json)

    # TODO: implement the model swap
    if not isinstance(json, dict) or "model" not in json or "version" not in json:
        response = {"success": False, "error": "Il faut fournir 'model' et 'version' dans le JSON"}
        app.logger.error(response)
        return jsonify(response), 400

    workspace = json.get("workspace", DEFAULT_WORKSPACE)
    previous = current["name"]
    try:
        validate_name(workspace.replace("/", "-") if isinstance(workspace, str) else workspace, "workspace")
        load_model(workspace, json["model"], json["version"])
    except ValueError as error:
        response = {"success": False, "model": previous, "error": str(error)}
        app.logger.error(response)
        return jsonify(response), 400
    except Exception as error:
        app.logger.exception("Echec du changement de modele, on garde %s : %s", previous, error)
        response = {"success": False, "model": previous, "error": str(error)}
        return jsonify(response), 500

    response = {"success": True, "model": current["name"], "features": current["features"]}
    app.logger.info(response)
    return jsonify(response)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handles POST requests made to http://IP_ADDRESS:PORT/predict

    Returns predictions
    """
    # Get POST json data
    json = request.get_json(silent=True)
    app.logger.info(json)

    # Un seul acces a l'etat : modele et features proviennent forcement du meme chargement
    state = current

    # TODO:
    if state["model"] is None:
        response = {"success": False, "error": "Aucun modele charge, appeler /download_registry_model"}
        app.logger.error(response)
        return jsonify(response), 503

    if json is None:
        response = {"success": False, "error": "Le corps de la requete doit etre un JSON (df.to_json())"}
        app.logger.error(response)
        return jsonify(response), 400

    try:
        X = pd.DataFrame(json)
    except Exception as error:
        response = {"success": False, "error": f"JSON non convertible en tableau : {error}",
                    "model": state["name"]}
        app.logger.error(response)
        return jsonify(response), 400

    missing = [feature for feature in state["features"] if feature not in X.columns]
    if len(missing) > 0:
        response = {"success": False, "error": f"Colonnes manquantes : {missing}", "model": state["name"]}
        app.logger.error(response)
        return jsonify(response), 400

    try:
        probabilities = state["model"].predict_proba(X[state["features"]])[:, 1]
    except Exception as error:
        response = {"success": False, "error": str(error), "model": state["name"]}
        app.logger.exception(response)
        return jsonify(response), 500

    response = {"success": True, "model": state["name"], "goal_probability": probabilities.tolist()}
    app.logger.info(response)
    return jsonify(response)
