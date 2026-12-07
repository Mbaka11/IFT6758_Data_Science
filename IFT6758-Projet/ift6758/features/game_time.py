"""Elapsed-time feature for NHL events."""

import pandas as pd


def add_game_time_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with an Int64 game_time_seconds column.

    Requires game_type, period, period_type and period_time (MM:SS).
    Shootouts and invalid or missing values become pd.NA.
    Raises ValueError if required columns are missing or the output already exists.
    """
    required = ("game_type", "period", "period_type", "period_time")
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if "game_time_seconds" in df.columns:
        raise ValueError("game_time_seconds already exists")

    # Parse the elapsed clock strictly: two digits for minutes and seconds.
    clock_parts = df["period_time"].astype("string").str.extract(
        r"\A([0-9]{2}):([0-5][0-9])\Z"
    )
    minutes = pd.to_numeric(clock_parts[0], errors="coerce")
    seconds = pd.to_numeric(clock_parts[1], errors="coerce")
    clock_seconds = minutes * 60 + seconds
    period = pd.to_numeric(df["period"], errors="coerce").astype("Float64")

    regulation = df["period_type"].eq("REG") & period.isin([1, 2, 3])
    regular_ot = (
        df["period_type"].eq("OT")
        & df["game_type"].eq(2)
        & period.eq(4)
        & clock_seconds.le(300)
    )
    playoff_ot = (
        df["period_type"].eq("OT")
        & df["game_type"].eq(3)
        & period.ge(4)
        & period.mod(1).eq(0)
    )
    valid = (
        df["game_type"].isin([2, 3])
        & clock_seconds.between(0, 1200)
        & (regulation | regular_ot | playoff_ot)
    ).fillna(False)

    # All supported preceding periods last 1200 seconds; shootouts stay missing.
    elapsed = (period - 1) * 1200 + clock_seconds
    # Reject values outside Int64 instead of overflowing on corrupted periods.
    valid &= elapsed.ge(0).fillna(False) & elapsed.lt(2**63).fillna(False)
    result = df.copy()
    result["game_time_seconds"] = elapsed.where(valid).astype("Int64")
    return result
