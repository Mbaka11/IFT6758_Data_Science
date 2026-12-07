import numpy as np
import pandas as pd

from ift6758.features.game_time import add_game_time_seconds

SHOT_EVENTS = ("shot-on-goal", "goal")

def game_to_previous_event_features(game):
    # Une ligne par evenement du match en l'ordre chronologique
    plays = sorted(game["plays"], key=lambda p: p["sortOrder"])
    rows = []
    for play in plays:
        details = play.get("details", {})
        period = play["periodDescriptor"]
        rows.append({
            "game_id": game["id"],
            "event_id": play["eventId"],
            "event_type": play["typeDescKey"],
            "game_type": game["gameType"],
            "period": period["number"],
            "period_type": period.get("periodType"),
            "period_time": play.get("timeInPeriod"),
            "x": details.get("xCoord"),
            "y": details.get("yCoord"),
            "sort_order": play["sortOrder"],
        })
        
    events = pd.DataFrame(rows)
    events = add_game_time_seconds(events)
    # Ordre chronologique selon le temps de jeu (sortOrder est faux pour certaines saisons)
    events = events.sort_values(
        ["game_time_seconds", "sort_order"], na_position="last", kind="stable"
    ).reset_index(drop=True)

    # Informations de l'evenement precedent
    events["last_event_type"] = events["event_type"].shift(1)
    events["last_x"] = events["x"].shift(1)
    events["last_y"] = events["y"].shift(1)
    events["seconds_since_last"] = events["game_time_seconds"] - events["game_time_seconds"].shift(1)
    events["distance_from_last"] = np.hypot(events["x"] - events["last_x"], events["y"] - events["last_y"])

    # Garder seulement les tirs et buts
    shots = events[events["event_type"].isin(SHOT_EVENTS)]
    columns = ["game_id", "event_id", "last_event_type", "last_x", "last_y",
               "seconds_since_last", "distance_from_last"]
    return shots[columns].reset_index(drop=True)

def add_rebound_angle_speed_features(df):

    result = df.copy()

    # Pour un rebond l'evenement précédent est aussi un tir
    result["rebound"] = result["last_event_type"] == "shot-on-goal"

    # Angle
    side = np.sign(result["target_net_x"])
    angle_now = np.degrees(np.arctan2(result["y"], side * (result["target_net_x"] - result["x"])))
    angle_before = np.degrees(np.arctan2(result["last_y"], side * (result["target_net_x"] - result["last_x"])))
    angle_change = ((angle_now - angle_before + 180) % 360 - 180).abs()
    result["angle_change"] = angle_change.where(result["rebound"], 0)

    # Vitesse
    seconds = result["seconds_since_last"].astype("Float64").replace(0, pd.NA) # Remplacer 0 par NA pour eviter la division par 0
    result["speed"] = result["distance_from_last"] / seconds

    return result