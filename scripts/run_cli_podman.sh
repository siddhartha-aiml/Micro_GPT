#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

IMAGE_NAME="localhost/lecter-micro-gpt:latest"

if ! command -v podman >/dev/null 2>&1; then
    echo "Error: podman is not installed or not on PATH." >&2
    exit 1
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
    if ! podman info >/dev/null 2>&1; then
        echo "Podman machine is not running. Starting default podman machine..."
        podman machine start
    fi
fi

# Build the image automatically if it does not exist yet
if ! podman image exists "${IMAGE_NAME}"; then
    echo "==> Image ${IMAGE_NAME} not found. Building..."
    podman build -t "${IMAGE_NAME}" -f "${PROJECT_DIR}/Containerfile" "${PROJECT_DIR}"
fi

# Use -T when stdin is not a TTY (e.g., --once automated runs or pipes)
COMPOSE_RUN_ARGS=(--rm)
if [[ ! -t 0 ]]; then
    COMPOSE_RUN_ARGS+=(-T)
fi

exec podman compose -f "${PROJECT_DIR}/compose.yaml" run "${COMPOSE_RUN_ARGS[@]}" lecter-cli "$@"
