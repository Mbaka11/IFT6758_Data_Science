"""Basic shot features from NHL play-by-play data."""

from collections import defaultdict

import numpy as np
import pandas as pd

from ift6758.features.tidy_data import game_to_df


def _period_targets(plays, home_id, away_id):
    """Infer target nets from consistent offensive-zone shot coordinates.

    Args:
        plays: Shot/goal event dictionaries, already filtered to REG/OT.
        home_id: NHL team ID of the home team.
        away_id: NHL team ID of the away team.

    Returns:
        Dictionary mapping (period, shooting team ID) to target x (-89 or
        +89 feet). Conflicting signs produce None. Groups without usable
        evidence are omitted. If both teams point toward the same net,
        both estimates are set to None.
    """
    signs = defaultdict(set)
    for play in plays:
        details = play.get("details", {})
        owner = details.get("eventOwnerTeamId")
        x = details.get("xCoord")
        if owner not in (home_id, away_id) or details.get("zoneCode") != "O":
            continue
        if x is not None and np.isfinite(x) and x != 0:
            key = (play["periodDescriptor"]["number"], owner)
            signs[key].add(1 if x > 0 else -1)

    targets = {}
    for key, observed_signs in signs.items():
        if observed_signs == {1}:
            targets[key] = 89
        elif observed_signs == {-1}:
            targets[key] = -89
        else:
            targets[key] = None

    for period in {period for period, team_id in targets}:
        home_key, away_key = (period, home_id), (period, away_id)
        home_target, away_target = targets.get(home_key), targets.get(away_key)
        if home_target is not None and away_target is not None and home_target == away_target:
            targets[home_key] = targets[away_key] = None
    return targets

def _empty_net(code, owner, home_id, away_id):
    """Read the defending goalie digit from a situation code.

    Args:
        code: Four-character NHL situation code, or a missing value.
        owner: NHL team ID of the shooting team.
        home_id: NHL team ID of the home team.
        away_id: NHL team ID of the away team.

    Returns:
        True if the defending goalie digit is 0, False if it is 1,
        or None if the code or shooting team cannot be interpreted.
    """
    if not isinstance(code, str) or len(code) != 4:
        return None

    if not code.isascii() or not code.isdigit():
        return None

    if code[0] not in "01" or code[3] not in "01":
        return None

    if owner == home_id:
        return code[0] == "0"  # Away goalie defends.

    if owner == away_id:
        return code[3] == "0"  # Home goalie defends.

    return None


def game_to_shot_features(game):
    """Convert regulation/overtime shots and goals into a feature table.

    Args:
        game: Raw NHL play-by-play dictionary accepted by game_to_df(),
            including game metadata, teams, rosterSpots and plays.
            The input is not modified.

    Returns:
        pandas.DataFrame with one row per shot/goal, excluding shootouts.
        Includes identifiers, period/team information, coordinates, shot
        type, target_net_x (-89/+89), direction_source, shot_distance and
        shot_angle. is_goal and code-based empty_net are nullable 0/1
        indicators. empty_net_cleaner preserves the original result;
        empty_net_conflict compares the two when both are known.

    Notes:
        Direction uses the explicit field first, otherwise consistent
        team-period offensive-zone evidence (even a single usable shot).
        Unknowns remain missing; no direction is extrapolated across periods.
        direction_source is 'explicit', 'inferred' or 'unknown'.
        Distance is in feet. Angle is unsigned: 0 degrees straight ahead,
        90 at the goal line and up to 180 behind it; undefined at the net.
        Empty-net disagreements are flagged, not resolved.

    Raises:
        KeyError: Required game or event fields are missing.
        TypeError: Field types are incompatible with the transformation.
        ValueError: A field cannot be interpreted by the existing cleaner.
    """
    # Retain regulation and overtime shots.
    plays = [
        play for play in game["plays"]
        if play["typeDescKey"] in ("shot-on-goal", "goal")
        and play["periodDescriptor"].get("periodType") in ("REG", "OT")
    ]
    columns = [
        "game_id", "event_id", "season", "game_type", "period", "period_type",
        "period_time", "team", "is_goal", "x", "y", "shot_type", "empty_net",
    ]
    shots = game_to_df(game).reindex(columns=columns)
    shots = shots.loc[shots["period_type"].isin(("REG", "OT"))].copy()

    # Determine target nets and empty-net status.
    home_id, away_id = game["homeTeam"]["id"], game["awayTeam"]["id"]
    period_targets = _period_targets(plays, home_id, away_id)
    targets, sources, empty_values = [], [], []
    for play in plays:
        owner = play.get("details", {}).get("eventOwnerTeamId")
        period = play["periodDescriptor"]["number"]
        side = play.get("homeTeamDefendingSide")
        if side in ("left", "right") and owner in (home_id, away_id):
            defending_x = -89 if side == "left" else 89
            target = -defending_x if owner == home_id else defending_x
            source = "explicit"
        else:
            target = period_targets.get((period, owner))
            source = "inferred" if target is not None else "unknown"
        targets.append(target)
        sources.append(source)
        empty_values.append(_empty_net(play.get("situationCode"), owner, home_id, away_id))

    shots["target_net_x"] = pd.array(targets, dtype="Float64")
    shots["direction_source"] = pd.array(sources, dtype="string")
    shots["empty_net_cleaner"] = shots["empty_net"].astype("boolean")
    shots["empty_net"] = pd.array(empty_values, dtype="Int8")
    shots["empty_net_conflict"] = shots["empty_net"].ne(shots["empty_net_cleaner"])
    shots["is_goal"] = shots["is_goal"].astype("Int8")
    for coordinate in ("x", "y"):
        shots[coordinate] = pd.to_numeric(shots[coordinate], errors="coerce").astype("Float64")

    # Calculate distance and angle.
    oriented_x = shots["x"] * shots["target_net_x"] / 89
    shots["shot_distance"] = np.hypot(89 - oriented_x, shots["y"])
    shots["shot_angle"] = np.degrees(np.arctan2(shots["y"].abs(), 89 - oriented_x))
    shots["shot_angle"] = shots["shot_angle"].mask(shots["shot_distance"].eq(0))
    return shots.reset_index(drop=True)
