"""Page describing the extra features of the app (bonus, milestone 3 part 6)."""
import streamlit as st

st.title("About the extra features (bonus)")
st.write(
    "- **Model dropdowns**: the model and version lists are read from the W&B registry through "
    "the prediction service (`/models` endpoint), so there is no need to type names. "
    "A name that is not in the list can still be typed.\n"
    "- **Cumulative xG chart**: for each team, the xG of every shot is summed over game time, "
    "with a star on each actual goal, to see how the game unfolded compared to its score.\n"
    "- **Shot map**: shots are drawn on the NHL rink, bigger when their xG is higher, with a black "
    "outline for goals. A selector shows all shots, one period (overtimes included) or the "
    "5 shots with the highest xG, numbered by rank.\n"
    "- **Top 5 shots**: the five shots with the highest xG, with their period, time and team.\n"
    "- **Game finder**: a game can be picked by date or by team and season, using the NHL schedule API, "
    "instead of typing its ID.\n"
    "- **Model comparison**: two registry models predict the xG of the same shots of the loaded game. "
    "The page shows their cumulative xG curves, their totals against the actual goals, and their "
    "log loss and Brier score on this game (indicative only, a single game has few goals)."
)
