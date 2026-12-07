#!/usr/bin/env bash
set -euo pipefail

docker build -t ift6758-serving:local -f Dockerfile.serving .
docker build -t ift6758-streamlit:local -f Dockerfile .