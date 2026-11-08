"""Clean raw shot logs and build shot features, using only information known before each game."""

import numpy as np
import pandas as pd

PRIOR_WEIGHT = 200  # Shots of league-average shooting blended into each rolling rate.

SHOT_FEATURES = [
    "distance_ft", "loc_x_ft", "abs_x_ft", "loc_y_ft", "shot_angle_deg", "is_three",
    "is_corner_three", "action_type", "zone",
]
CONTEXT_FEATURES = ["period", "seconds_left_period", "late_clock_period", "is_home", "month"]
PLAYER_FEATURES = ["shooter_fg_vs_expected", "shooter_prior_shots", "shooter_three_rate"]
DEFENSE_FEATURES = ["opponent_fg_allowed"]
CATEGORICAL_FEATURES = ["action_type", "zone"]


def load_shots(paths) -> pd.DataFrame:
    """Read season files and keep one tidy row per shot."""
    columns = [
        "GAME_ID", "GAME_EVENT_ID", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "PERIOD",
        "MINUTES_REMAINING", "SECONDS_REMAINING", "ACTION_TYPE", "SHOT_TYPE",
        "SHOT_ZONE_BASIC", "SHOT_DISTANCE", "LOC_X", "LOC_Y", "SHOT_MADE_FLAG",
        "GAME_DATE", "HTM", "VTM", "TEAM_NAME",
    ]
    shots = pd.concat((pd.read_csv(path, usecols=columns) for path in paths), ignore_index=True)
    shots["date"] = pd.to_datetime(shots["GAME_DATE"].astype(str), format="%Y%m%d")
    # The NBA season starts in the fall, so Jan-Jun games belong to the previous year's season.
    start_year = shots["date"].dt.year - (shots["date"].dt.month < 8).astype(int)
    shots["season"] = start_year.astype(str) + "-" + ((start_year + 1) % 100).astype(str).str.zfill(2)
    return shots.sort_values(["date", "GAME_ID", "GAME_EVENT_ID"]).reset_index(drop=True)


def add_shot_features(shots: pd.DataFrame) -> pd.DataFrame:
    """Add features describing the shot itself and the game situation."""
    df = shots.copy()
    df["made"] = df["SHOT_MADE_FLAG"].astype(int)
    df["distance_ft"] = np.hypot(df["LOC_X"], df["LOC_Y"]) / 10  # The feed uses tenths of a foot.
    df["loc_x_ft"] = df["LOC_X"] / 10
    df["abs_x_ft"] = df["loc_x_ft"].abs()
    df["loc_y_ft"] = df["LOC_Y"] / 10
    df["shot_angle_deg"] = np.degrees(np.arctan2(df["abs_x_ft"], df["loc_y_ft"]))
    df["is_three"] = (df["SHOT_TYPE"] == "3PT Field Goal").astype(int)
    df["is_corner_three"] = df["SHOT_ZONE_BASIC"].str.contains("Corner").astype(int)
    df["action_type"] = df["ACTION_TYPE"]
    df["zone"] = df["SHOT_ZONE_BASIC"]

    df["period"] = df["PERIOD"].clip(upper=5)  # All overtimes are treated alike.
    df["seconds_left_period"] = df["MINUTES_REMAINING"] * 60 + df["SECONDS_REMAINING"]
    df["late_clock_period"] = (df["seconds_left_period"] <= 24).astype(int)
    team_code = df["TEAM_NAME"].map(_team_code_lookup(df))
    df["is_home"] = (team_code == df["HTM"]).astype(int)
    df["opponent_code"] = np.where(df["is_home"] == 1, df["VTM"], df["HTM"])
    df["month"] = df["date"].dt.month
    return df


def _team_code_lookup(df: pd.DataFrame) -> dict:
    """Match team names to tricodes: a team's code is the one in all of its games."""
    lookup = {}
    for name, games in df.groupby("TEAM_NAME"):
        codes = pd.concat([games["HTM"], games["VTM"]]).value_counts()
        lookup[name] = codes.index[0]
    return lookup


def _prior_totals(df: pd.DataFrame, keys: list, values: dict) -> pd.DataFrame:
    """Cumulative totals per key from strictly earlier game dates, so a game never sees itself."""
    daily = df.groupby(keys + ["date"], sort=True).agg(**values).reset_index()
    names = list(values)
    daily[names] = daily.groupby(keys)[names].cumsum()
    daily[names] = daily.groupby(keys)[names].shift(1).fillna(0)
    return df[keys + ["date"]].merge(daily, on=keys + ["date"], how="left")


def add_history_features(df: pd.DataFrame, expected: pd.Series) -> pd.DataFrame:
    """Add rolling shooter skill and opponent defense.

    `expected` is the make probability from a shot-only model. Comparing makes with it
    measures shooting skill separately from how hard a player's shots are.
    """
    df = df.copy().reset_index(drop=True)
    df["_made"], df["_expected"] = df["made"], expected.to_numpy()
    shooter = _prior_totals(
        df, ["PLAYER_ID"],
        {"made_sum": ("_made", "sum"), "exp_sum": ("_expected", "sum"),
         "shot_sum": ("_made", "size"), "three_sum": ("is_three", "sum")},
    )
    df["shooter_prior_shots"] = shooter["shot_sum"].to_numpy()
    df["shooter_fg_vs_expected"] = (
        (shooter["made_sum"] - shooter["exp_sum"]) / (shooter["shot_sum"] + PRIOR_WEIGHT)
    ).to_numpy()
    df["shooter_three_rate"] = (
        (shooter["three_sum"] + 0.4 * PRIOR_WEIGHT) / (shooter["shot_sum"] + PRIOR_WEIGHT)
    ).to_numpy()

    defense = _prior_totals(
        df, ["opponent_code"],
        {"made_sum": ("_made", "sum"), "exp_sum": ("_expected", "sum"), "shot_sum": ("_made", "size")},
    )
    df["opponent_fg_allowed"] = (
        (defense["made_sum"] - defense["exp_sum"]) / (defense["shot_sum"] + PRIOR_WEIGHT)
    ).to_numpy()
    return df.drop(columns=["_made", "_expected"])
