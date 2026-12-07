from ift6758.features.game_time import add_game_time_seconds
from ift6758.features.power_play import game_to_power_play_features
from ift6758.features.previous_event import (
    add_rebound_angle_speed_features,
    game_to_previous_event_features,
)
from ift6758.features.shot_geometry import game_to_shot_features

KEYS = ["game_id", "event_id"]


def game_to_part4_features(game):

    # Q1 : caracteristiques de base
    features = add_game_time_seconds(game_to_shot_features(game))

    # Q2 et Q3 : evenement precedent, puis rebond, angle et vitesse
    features = features.merge(game_to_previous_event_features(game), on=KEYS, how="left", validate="one_to_one")
    features = add_rebound_angle_speed_features(features)

    # Q4 : avantage numerique a partir des penalites
    features = features.merge(game_to_power_play_features(game), on=KEYS, how="left", validate="one_to_one")

    return features