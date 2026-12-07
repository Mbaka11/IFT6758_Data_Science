"""Dashboard page: pick a game, ping it and show the xG of each team."""
import datetime
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from common import TEAM_COLORS, game_minute
from ift6758.client import schedule
from ift6758.client.game_client import GameClient, game_summary

RINK_IMAGE = Image.open(Path(__file__).resolve().parents[1] / "figures" / "nhl_rink.png")

st.title("Live expected goals (xG)")
serving_client = st.session_state.serving_client


def xg_chart(predictions, teams):
    """Cumulative xG of each team over the game, with a marker on every actual goal."""
    predictions = predictions.assign(game_minute=game_minute(predictions))

    fig = go.Figure()
    for team, color in zip(teams, TEAM_COLORS):
        shots = predictions[predictions["team"] == team["abbrev"]].sort_values("game_minute")
        shots = shots.assign(cumulative_xg=shots["goal_probability"].cumsum())
        # Step line starting at (0, 0): the xG only changes when a shot is taken
        fig.add_scatter(x=[0, *shots["game_minute"]], y=[0, *shots["cumulative_xg"]], mode="lines",
                        line_shape="hv", line_color=color, name=team["name"])
        goals = shots[shots["is_goal"] == 1]
        fig.add_scatter(x=goals["game_minute"], y=goals["cumulative_xg"], mode="markers",
                        marker=dict(color=color, size=11, symbol="star"), name=f"{team['abbrev']} goals")
    for end_of_period in range(20, int(predictions["game_minute"].max()), 20):
        fig.add_vline(x=end_of_period, line_dash="dot", line_color="gray")
    fig.update_layout(xaxis_title="Game time (minutes)", yaxis_title="Cumulative xG", hovermode="x unified")
    return fig


def shot_map(predictions, home, away, rank_labels=False):
    """Shots on the NHL rink picture: size = xG, outline = goal. The home team attacks right, the away team left."""
    shots = predictions.dropna(subset=["x", "y", "target_net_x"])
    if rank_labels:
        shots = shots.assign(rank=shots["goal_probability"].rank(ascending=False, method="first").astype(int))
    # Flip so that every shot is taken toward the net it attacks, then mirror the away team
    toward_net = shots["x"] * (shots["target_net_x"] / 89)
    plot_x = toward_net.where(shots["team"] == home["abbrev"], -toward_net)

    fig = go.Figure()
    # The rink picture spans the whole ice surface: x in [-100, 100] feet, y in [-42.5, 42.5]
    fig.add_layout_image(source=RINK_IMAGE, xref="x", yref="y", x=-100, y=42.5, sizex=200, sizey=85,
                         sizing="stretch", layer="below")
    for team, color in zip((home, away), TEAM_COLORS):
        team_shots = shots["team"] == team["abbrev"]
        is_goal = shots.loc[team_shots, "is_goal"] == 1
        fig.add_scatter(
            x=plot_x[team_shots], y=shots.loc[team_shots, "y"], name=team["name"],
            mode="markers+text" if rank_labels else "markers",
            text=shots.loc[team_shots, "rank"] if rank_labels else None, textposition="top center",
            textfont=dict(color="black", size=16),
            marker=dict(color=color, opacity=0.7, size=8 + 60 * shots.loc[team_shots, "goal_probability"],
                        line=dict(color="black", width=is_goal.map({True: 3, False: 0}))),
            customdata=shots.loc[team_shots, ["period", "period_time", "goal_probability"]],
            hovertemplate="Period %{customdata[0]} - %{customdata[1]}<br>xG: %{customdata[2]:.2f}<extra></extra>",
        )
    fig.update_xaxes(range=[-102, 102], visible=False)
    fig.update_yaxes(range=[-44, 44], visible=False, scaleanchor="x")
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.08))
    return fig


# Schedule lookups are cached so that the NHL API is not queried at every click
find_games_on_date = st.cache_data(ttl=600)(schedule.games_on_date)
find_teams = st.cache_data(ttl=3600)(schedule.teams)
find_team_games = st.cache_data(ttl=600)(schedule.team_games)


# --- Game request ---
st.header("Game")
find_by = st.radio("Find a game", ["Game ID", "By date", "By team"], horizontal=True)
game_id = ""
try:
    if find_by == "Game ID":
        game_id = st.text_input("Game ID", value="2021020329").strip()
    elif find_by == "By date":
        date = st.date_input("Date", value=datetime.date(2023, 6, 3))
        games = find_games_on_date(str(date))
        if not games:
            st.info("No game on this date.")
        else:
            labels = {game["id"]: game["label"] for game in games}
            game_id = str(st.selectbox("Game", list(labels), format_func=labels.get))
    else:
        teams = find_teams()
        team = st.selectbox("Team", list(teams), format_func=lambda abbrev: f"{teams[abbrev]} ({abbrev})")
        today = datetime.date.today()
        first_year = today.year if today.month >= 9 else today.year - 1
        season = st.selectbox("Season", [f"{y}{y + 1}" for y in range(first_year, first_year - 6, -1)],
                              format_func=lambda s: f"{s[:4]}-{s[4:]}")
        games = find_team_games(team, season)
        labels = {game["id"]: game["label"] for game in games}
        game_id = str(st.selectbox("Game", list(labels), format_func=labels.get)) if labels else ""
        if not labels:
            st.info("No game played yet for this team and season.")
except Exception as error:
    st.error(f"Could not read the NHL schedule: {error}")

if st.button("Ping game", disabled=not game_id):
    # A new game starts from scratch; the same game keeps its tracker
    client = st.session_state.game_client
    if client is None or str(client.game_id) != game_id:
        st.session_state.game_client = GameClient(game_id)
    try:
        st.session_state.game_client.update(serving_client)
    except Exception as error:
        st.error(f"Could not process the game: {error}")

game_client = st.session_state.game_client
if game_client is not None and game_client.last_game is not None:
    summary = game_summary(game_client.last_game)
    home, away = summary["home"], summary["away"]

    st.subheader(f"{away['name']} @ {home['name']}")
    left, middle, right = st.columns(3)
    left.metric("Period", summary["period"])
    middle.metric("Time remaining", summary["time_remaining"])
    right.metric("Score (away - home)", f"{away['score']} - {home['score']}")

    predictions = game_client.predictions
    xg_by_team = predictions.groupby("team")["goal_probability"].sum() if len(predictions) else {}
    for column, team in zip(st.columns(2), (home, away)):
        xg = float(xg_by_team.get(team["abbrev"], 0))
        column.metric(f"{team['name']}: xG (actual goals: {team['score']})",
                      f"{xg:.2f}", delta=f"{xg - team['score']:+.2f}")

    if len(predictions):
        st.subheader("Cumulative xG over time")
        st.plotly_chart(xg_chart(predictions, (home, away)), width="stretch")

        st.subheader("Shot map")
        # Views: all shots, one period (overtimes included), or the 5 shots with the highest xG
        period_labels = {n: str(n) if n <= 3 else ("OT" if n == 4 else f"OT{n - 3}")
                         for n in sorted(predictions["period"].unique())}
        views = ["All shots", *(f"Period {label}" for label in period_labels.values()), "Top 5 by xG"]
        view = st.radio("View", views, horizontal=True)
        if view == "Top 5 by xG":
            shown = predictions.nlargest(5, "goal_probability")
        elif view == "All shots":
            shown = predictions
        else:
            shown = predictions[predictions["period"] == {f"Period {v}": k for k, v in period_labels.items()}[view]]
        st.caption(f"{home['name']} attacks to the right, {away['name']} to the left. "
                   "Bigger marker = higher xG, black outline = goal.")
        st.plotly_chart(shot_map(shown, home, away, rank_labels=(view == "Top 5 by xG")), width="stretch")

        st.subheader("Top 5 shots by xG")
        top = predictions.nlargest(5, "goal_probability")
        st.dataframe(
            top.assign(Goal=top["is_goal"].map({1: "Yes", 0: "No"}), xG=top["goal_probability"].round(3))
               [["period", "period_time", "team", "xG", "Goal"]]
               .rename(columns={"period": "Period", "period_time": "Time", "team": "Team"}),
            hide_index=True, width="stretch")

    st.subheader("Shots and goal probabilities")
    st.dataframe(predictions, width="stretch")
