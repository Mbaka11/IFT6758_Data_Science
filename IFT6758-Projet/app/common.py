"""Helpers shared by the pages of the Streamlit app."""
import os

import streamlit as st

SERVING_IP = os.environ.get("SERVING_IP", "127.0.0.1")
SERVING_PORT = int(os.environ.get("SERVING_PORT", "5000"))
TEAM_COLORS = ("#1f77b4", "#ff7f0e")  # home, away


@st.cache_data(ttl=300)
def list_models(_serving_client):
    """Registry models and versions; cached so that W&B is not queried at every click."""
    return _serving_client.models()


def game_minute(predictions):
    """Minute of the game (0 to 60 and beyond) of each shot, from its period and period time."""
    minutes, seconds = predictions["period_time"].str.split(":", expand=True).astype(int).T.values
    return (predictions["period"] - 1) * 20 + minutes + seconds / 60
