import json
import requests
import pandas as pd
import logging


logger = logging.getLogger(__name__)


class ServingClient:
    def __init__(self, ip: str = "0.0.0.0", port: int = 5000, features=None):
        self.base_url = f"http://{ip}:{port}"
        logger.info(f"Initializing client; base URL: {self.base_url}")

        if features is None:
            features = ["shot_distance", "shot_angle"]
        self.features = features

        # any other potential initialization
        self.timeout = 30

    @staticmethod
    def _json(response) -> dict:
        """Decode la reponse JSON ; une reponse non JSON (ex. page HTML d'erreur) leve une erreur claire."""
        try:
            return response.json()
        except ValueError:
            raise RuntimeError(
                f"Reponse non JSON du service ({response.status_code}) : {response.text[:200]!r}"
            ) from None

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Formats the inputs into an appropriate payload for a POST request, and queries the
        prediction service. Retrieves the response from the server, and processes it back into a
        dataframe that corresponds index-wise to the input dataframe.
        
        Args:
            X (Dataframe): Input dataframe to submit to the prediction service.
        """

        payload = X[self.features].reset_index(drop=True).to_json()
        response = requests.post(
            f"{self.base_url}/predict",
            data=payload,
            headers={"Content-Type": "application/json"},
            timeout=self.timeout,
        )
        body = self._json(response)
        if response.status_code != 200:
            raise RuntimeError(f"Erreur du service ({response.status_code}) : {body.get('error', body)}")
        return pd.DataFrame({"goal_probability": body["goal_probability"]}, index=X.index)

    def logs(self) -> dict:
        """Get server logs"""
        response = requests.get(f"{self.base_url}/logs", timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def active_model(self) -> str:
        """Ask the service which model is active and align the expected features with it."""
        response = requests.get(f"{self.base_url}/active_model", timeout=self.timeout)
        result = self._json(response)
        if result.get("features"):
            self.features = result["features"]
        return result.get("name")

    def models(self) -> dict:
        """List the models available in the registry: {model name: [versions]}"""
        response = requests.get(f"{self.base_url}/models", timeout=self.timeout)
        result = self._json(response)
        if not result.get("success"):
            raise RuntimeError(result.get("error", result))
        return result["models"]

    def download_registry_model(self, workspace: str, model: str, version: str) -> dict:
        """
        Triggers a "model swap" in the service; the workspace, model, and model version are
        specified and the service looks for this model in the model registry and tries to
        download it. 

        See more here:

            https://docs.coreweave.com/products/registry/download_use_artifact
        
        Args:
            workspace (str): The Wandb workspace
            model (str): The model in the Wandb registry to download
            version (str): The model version to download
        """
        body = {"workspace": workspace, "model": model, "version": version}
        response = requests.post(f"{self.base_url}/download_registry_model", json=body, timeout=120)
        result = self._json(response)
        if result.get("success"):
            self.features = result["features"]
            logger.info("Modele actif : %s (features : %s)", result["model"], self.features)
        else:
            logger.warning("Echec du changement de modele : %s", result.get("error", result))
        return result
