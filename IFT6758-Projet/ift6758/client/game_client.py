import logging
import pandas as pd
import requests
import numpy as np
from ift6758.features.shot_geometry import game_to_shot_features

# Caracteristiques de base demandees par l'etape 3
FEATURES = ["shot_distance", "shot_angle", "is_goal", "empty_net"]
META_COLUMNS = ["game_id", "event_id", "period", "period_time", "team"]

LOGGER = logging.getLogger(__name__)
API_URL = "https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play"


class GameClient:
    """Client qui suit un match et ne traite que les nouveaux tirs/buts a chaque mise a jour.

    Un tir n'est marque comme traite que lorsqu'une probabilite a ete calculee pour lui.
    Un tir dont les caracteristiques sont encore inconnues (coordonnees ou cote du filet
    manquants) est donc reessaye au prochain appel, sans etre renvoye deux fois au modele.
    """

    def __init__(self, game_id):
        self.game_id = game_id
        self.processed_events_ids = set()
        self.predictions = pd.DataFrame()
        self.last_game = None  # last play-by-play received, used for the game header

    # Fonction pour recuperer le playbyplay
    def get_game(self):
        response = requests.get(API_URL.format(game_id=self.game_id), timeout=10)
        response.raise_for_status()
        return response.json()

    # Fonction pour obtenir les features des tirs/buts pas encore traites
    def new_event_features(self, game, extra_features=()):
        events = game_to_shot_features(game)
        wanted = list(dict.fromkeys(FEATURES + list(extra_features)))
        missing = [name for name in wanted if name not in events.columns]
        if missing:
            raise ValueError(
                f"Caracteristiques non disponibles dans le client de jeu : {missing}. "
                "Seuls les modeles bases sur les caracteristiques de base sont supportes."
            )
        already_processed = events["event_id"].isin(self.processed_events_ids)
        is_new = already_processed == False
        new_events = events.loc[is_new, META_COLUMNS + wanted].copy()
        # Consigne de l'etape 3 : un filet deserte inconnu (NaN) est considere comme 0
        new_events["empty_net"] = new_events["empty_net"].fillna(0).astype(int)
        return new_events.reset_index(drop=True)

    # Fonction pour traiter les nouveaux tirs/buts
    def update(self, serving_client):
        """Retourne les tirs nouvellement predits, avec la colonne goal_probability."""
        game = self.get_game()
        self.last_game = game
        # Also keep the shot coordinates (and the attacked net), used for the shot map
        new_events = self.new_event_features(game, list(serving_client.features) + ["x", "y", "target_net_x"])
        new_events["goal_probability"] = np.nan

        # Predire seulement pour les tirs avec toutes les caracteristiques connues
        if len(new_events) > 0:
            features = new_events[serving_client.features]
            is_known = features.notna().all(axis=1)
            if is_known.any():
                predictions = serving_client.predict(features[is_known])
                new_events.loc[is_known, "goal_probability"] = predictions["goal_probability"]
            n_pending = int((~is_known).sum())
            if n_pending > 0:
                LOGGER.info("Match %s : %d tirs en attente de caracteristiques completes",
                            self.game_id, n_pending)
            new_events = new_events[is_known].reset_index(drop=True)

        # Stocker les predictions (seulement les tirs predits, donc jamais de doublons)
        if self.predictions.empty:
            self.predictions = new_events.copy()
        else:
            self.predictions = pd.concat([self.predictions, new_events], ignore_index=True)

        self.processed_events_ids.update(new_events["event_id"])
        LOGGER.info("Match %s : %d nouveaux tirs traites", self.game_id, len(new_events))
        return new_events


def game_summary(game):
    """Summarize a game from its play-by-play: teams, score, period and time remaining."""
    def team(side):
        data = game[side]
        place = data.get("placeName", {}).get("default", "")
        name = data.get("commonName", {}).get("default", data["abbrev"])
        return {"abbrev": data["abbrev"], "name": f"{place} {name}".strip(), "score": data.get("score", 0)}

    clock = game.get("clock", {})
    period = game.get("periodDescriptor", {})
    return {
        "home": team("homeTeam"),
        "away": team("awayTeam"),
        "period": period.get("number"),
        "time_remaining": clock.get("timeRemaining"),
    }
