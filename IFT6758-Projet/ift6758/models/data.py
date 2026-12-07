"""Load the shot dataset and build the train/validation split used by every model.

Every model of the milestone (logistic baselines, XGBoost, ...) must be scored on
the exact same validation shots, otherwise their curves are not comparable. The
split is therefore defined once, here.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ift6758/models/data.py -> project root is two levels above the package folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "milestone_2"

TARGET = "is_goal"
SPLIT_SEED = 42
VAL_SIZE = 0.2

# Features of the part 3 baselines (and of the XGBoost baseline of part 5, question 1).
BASIC_FEATURES = ["shot_distance", "shot_angle"]

# All features of part 4 (plus empty_net from part 2) used by the advanced models.
CATEGORICAL_FEATURES = ["shot_type", "last_event_type"]
FULL_FEATURES = [
    # Basic shot features (part 4, question 1) and empty net (part 2)
    "game_time_seconds", "period", "x", "y", "shot_distance", "shot_angle", "shot_type", "empty_net",
    # Previous event (question 2)
    "last_event_type", "last_x", "last_y", "seconds_since_last", "distance_from_last",
    # Rebound, change of angle, speed (question 3)
    "rebound", "angle_change", "speed",
    # Power play (bonus, question 4)
    "shooter_skaters", "opponent_skaters", "power_play_seconds",
]

# Fixed category lists (all values seen in the 2016-17 to 2022-23 training data). Using the
# same lists for every table keeps the encoding identical on the validation and test sets;
# a value never seen in training becomes missing, which XGBoost handles natively.
CATEGORIES = {
    "shot_type": ["backhand", "bat", "between-legs", "cradle", "deflected", "poke",
                  "slap", "snap", "tip-in", "wrap-around", "wrist"],
    "last_event_type": ["blocked-shot", "delayed-penalty", "faceoff", "game-end", "giveaway", "goal",
                        "hit", "missed-shot", "penalty", "period-end", "shot-on-goal", "stoppage", "takeaway"],
}


def load_part4_dataset(directory=PROCESSED_DIR):
    """Read the part 4 table (one row per shot/goal, 2016-17 to 2022-23 regular seasons).

    The dtypes file written next to the CSV is used so nullable integers (e.g. is_goal)
    and strings come back exactly as they were saved.
    """
    directory = Path(directory)
    dtypes = json.loads((directory / "shots_features_II_dtypes.json").read_text(encoding="utf-8"))
    return pd.read_csv(directory / "shots_features_II_2016_2022_regular.csv", dtype=dtypes)


def split_train_val(df, seed=SPLIT_SEED, val_size=VAL_SIZE):
    """Return (train_df, val_df), identical to the split of the part 3 notebook.

    Shots whose distance or angle is unknown (target net not identified) are dropped
    first, for every model, so all models see the same validation shots. The split is
    80/20, stratified on the target to keep the goal rate (about 9.5 %) in both parts.
    """
    data = df.dropna(subset=BASIC_FEATURES)
    train_df, val_df = train_test_split(
        data, test_size=val_size, stratify=data[TARGET], random_state=seed
    )
    return train_df, val_df


def prepare_features(df, features=FULL_FEATURES):
    """Return a numeric matrix XGBoost can use from a table of shots.

    Nullable pandas types become plain floats (missing values become NaN, which XGBoost
    accepts), booleans become 0/1, and the categorical columns get the fixed categories
    of CATEGORIES (use enable_categorical=True when training).
    """
    X = pd.DataFrame(index=df.index)
    for col in features:
        if col in CATEGORICAL_FEATURES:
            X[col] = pd.Categorical(df[col], categories=CATEGORIES[col])
        else:
            X[col] = df[col].astype("float64")
    return X
