"""Streamlit app: live expected goals (xG) for NHL games.

Run from the repository root:
    uv run streamlit run app/streamlit_app.py

The prediction service (serving/app.py) must be running. Its address is read from the
SERVING_IP and SERVING_PORT environment variables (default 127.0.0.1:5000).
"""
import streamlit as st

from common import SERVING_IP, SERVING_PORT, list_models
from ift6758.serving_client import ServingClient

st.set_page_config(page_title="Live xG", layout="wide")

# Streamlit reruns the script on every interaction, so the clients live in session_state;
# otherwise the tracker of already processed shots would be lost at each click.
if "serving_client" not in st.session_state:
    st.session_state.serving_client = ServingClient(ip=SERVING_IP, port=SERVING_PORT)
    st.session_state.game_client = None
    # The service may already serve another model than the default one (e.g. after a page reload)
    try:
        st.session_state.active_model = st.session_state.serving_client.active_model()
    except Exception:
        st.session_state.active_model = None
serving_client = st.session_state.serving_client

# Pages of the app, listed in the sidebar
navigation = st.navigation([
    st.Page("dashboard.py", title="Dashboard", default=True),
    st.Page("model_comparison.py", title="Model comparison"),
    st.Page("about.py", title="About the extra features"),
])

# --- Sidebar: model selection ---
with st.sidebar:
    st.header("Model")
    workspace = st.text_input("Workspace", value="wandb-registry-model", key="workspace")

    # Dropdowns filled from the registry; a name that is not in the list can also be typed
    try:
        available = list_models(serving_client)
    except Exception as error:
        available = {}
        st.caption(f"Model list unavailable ({error}), type the names.")
    names = list(available)
    active = (st.session_state.active_model or "").split(":")[0]
    default = names.index(active) if active in names else None
    model = st.selectbox("Model", names, index=default, accept_new_options=True)
    version = st.selectbox("Version", available.get(model, ["latest"]), accept_new_options=True)
    if st.button("Download model"):
        try:
            result = serving_client.download_registry_model(workspace, model, version)
            if result["success"]:
                st.success(f"Active model: {result['model']}")
            else:
                raise RuntimeError(result["error"])
        except Exception as error:
            st.error(f"Download failed, the previous model stays active: {error}")

navigation.run()
