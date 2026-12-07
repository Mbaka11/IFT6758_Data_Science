"""Page comparing two models on the shots of the game loaded in the dashboard."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import brier_score_loss, log_loss

from common import game_minute, list_models
from ift6758.client.game_client import game_summary

MODEL_COLORS = ("#2ca02c", "#9467bd")

st.title("Model comparison")

serving_client = st.session_state.serving_client
game_client = st.session_state.game_client
if game_client is None or game_client.predictions.empty:
    st.info("Ping a game on the Dashboard page first: the models are compared on its shots.")
    st.stop()

try:
    names = list(list_models(serving_client))
except Exception as error:
    st.error(f"Model list unavailable: {error}")
    st.stop()

left, right = st.columns(2)
model_1 = left.selectbox("Model 1", names, index=names.index("xg-lr-distance") if "xg-lr-distance" in names else 0)
model_2 = right.selectbox("Model 2", names, index=names.index("xg-lr-angle") if "xg-lr-angle" in names else 0)


def predict_with_models(model_names, shots, workspace):
    """Probabilities of each model for the same shots.

    The service serves one model at a time, so the models are swapped one after the other,
    and the model that was active at the start is put back at the end.
    """
    original = st.session_state.active_model
    probabilities = {}
    try:
        for name in model_names:
            result = serving_client.download_registry_model(workspace, name, "latest")
            if not result["success"]:
                raise RuntimeError(f"{name}: {result['error']}")
            known = shots.dropna(subset=serving_client.features)
            probabilities[name] = serving_client.predict(known)["goal_probability"]
    finally:
        if original:
            serving_client.download_registry_model(workspace, *original.split(":"))
    # Only the shots that every model could predict, so that the comparison is fair
    return pd.DataFrame(probabilities).dropna()


if st.button("Compare models"):
    if model_1 == model_2:
        st.warning("Pick two different models.")
    else:
        try:
            with st.spinner("Predicting with both models..."):
                probs = predict_with_models([model_1, model_2], game_client.predictions,
                                            st.session_state.workspace)
            st.session_state.comparison = {"game_id": game_client.game_id, "probs": probs}
        except Exception as error:
            st.error(f"Could not compare the models: {error}")

comparison = st.session_state.get("comparison")
if comparison is None or comparison["game_id"] != game_client.game_id:
    st.stop()

probs = comparison["probs"]
shots = game_client.predictions.loc[probs.index]
shots = shots.assign(game_minute=game_minute(shots))
summary = game_summary(game_client.last_game)
teams = (summary["home"], summary["away"])
models = list(probs.columns)

# --- Totals and quality on this game ---
rows = []
for name in models:
    row = {"Model": name}
    for team in teams:
        row[f"{team['abbrev']} xG"] = round(probs.loc[shots["team"] == team["abbrev"], name].sum(), 2)
    row["Log loss"] = round(log_loss(shots["is_goal"], probs[name], labels=[0, 1]), 4)
    row["Brier score"] = round(brier_score_loss(shots["is_goal"], probs[name]), 4)
    rows.append(row)
st.subheader("Totals and quality on this game")
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption(" - ".join(f"{team['name']}: {team['score']} actual goals" for team in teams)
           + f". Compared on {len(probs)} shots predicted by both models. Lower log loss / Brier = better.")

# --- Cumulative xG curves, one chart per team ---
st.subheader("Cumulative xG over time")
for column, team in zip(st.columns(2), teams):
    team_shots = shots[shots["team"] == team["abbrev"]].sort_values("game_minute")
    fig = go.Figure()
    for name, color in zip(models, MODEL_COLORS):
        cumulative = probs.loc[team_shots.index, name].cumsum()
        fig.add_scatter(x=[0, *team_shots["game_minute"]], y=[0, *cumulative], mode="lines",
                        line_shape="hv", line_color=color, name=name)
    goals = team_shots[team_shots["is_goal"] == 1]
    fig.add_scatter(x=goals["game_minute"], y=[0] * len(goals), mode="markers", name="Goals",
                    marker=dict(color="black", size=11, symbol="star"))
    fig.update_layout(title=team["name"], xaxis_title="Game time (minutes)", yaxis_title="Cumulative xG",
                      hovermode="x unified", legend=dict(orientation="h", y=-0.25))
    column.plotly_chart(fig, width="stretch")
