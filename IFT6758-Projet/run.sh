#!/usr/bin/env bash
set -euo pipefail

: "${WANDB_API_KEY:?Exporte WANDB_API_KEY dans ton terminal avant de lancer ce script}"

network="ift6758-m3"

if ! docker network inspect "$network" >/dev/null 2>&1; then
  docker network create "$network" >/dev/null
fi

# Démarrer Flask en arrière-plan. Streamlit le joindra sous le nom « serving ».
serving_id=$(docker run --detach --rm \
  --name ift6758-m3-serving \
  --network "$network" \
  --network-alias serving \
  --env WANDB_API_KEY \
  ift6758-serving:local)

# Arrêter aussi Flask lorsque le script se termine.
trap 'docker stop "$serving_id" >/dev/null' EXIT

# Démarrer Streamlit au premier plan pour garder ses logs dans le terminal.
docker run --rm \
  --name ift6758-m3-streamlit \
  --network "$network" \
  --env SERVING_IP=serving \
  --env SERVING_PORT=5000 \
  --publish 8501:8501 \
  ift6758-streamlit:local