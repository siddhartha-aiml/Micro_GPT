#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

IMAGE_NAME="localhost/lecter-micro-gpt:latest"
export LECTER_PORT="${LECTER_PORT:-8008}"
HEALTH_URL="http://127.0.0.1:${LECTER_PORT}/health"
MAX_WAIT_SECONDS=60

if ! command -v podman >/dev/null 2>&1; then
    echo "Error: podman is not installed or not on PATH." >&2
    exit 1
fi

# Ensure Podman machine is running on macOS
if [[ "$(uname -s)" == "Darwin" ]]; then
    if ! podman info >/dev/null 2>&1; then
        echo "Podman machine is not running. Starting default podman machine..."
        podman machine start
    fi
fi

if [[ ! -f "${PROJECT_DIR}/checkpoints/lecter_sft_best.pt" ]]; then
    echo "Error: checkpoints/lecter_sft_best.pt not found." >&2
    echo "Run Stage 1 pretraining and Stage 2 SFT before deploying." >&2
    exit 1
fi

echo "==> Building container image (${IMAGE_NAME})..."
podman build --format docker -t "${IMAGE_NAME}" -f "${PROJECT_DIR}/Containerfile" "${PROJECT_DIR}"

echo "==> Starting lecter-api with Podman Compose..."
podman compose -f "${PROJECT_DIR}/compose.yaml" up -d --force-recreate lecter-api

echo "==> Waiting for ${HEALTH_URL} to become healthy..."
elapsed=0
while (( elapsed < MAX_WAIT_SECONDS )); do
    if response="$(curl -fsS "${HEALTH_URL}" 2>/dev/null)"; then
        echo "==> lecter-api is healthy!"
        echo "${response}"
        break
    fi
    sleep 2
    elapsed=$((elapsed + 2))
done

if (( elapsed >= MAX_WAIT_SECONDS )); then
    echo "Error: lecter-api failed to become healthy within ${MAX_WAIT_SECONDS}s." >&2
    podman logs --tail 50 lecter-api >&2 || true
    exit 1
fi

cat <<EOF

========================================================================
King Lecter of Asguard — Micro-GPT Podman Deployment Ready
========================================================================
API Server:   http://127.0.0.1:${LECTER_PORT} (container port 8000)
Health Check: curl -s http://127.0.0.1:${LECTER_PORT}/health

Create a session & chat via API:
  SESSION_ID=\$(curl -s -X POST http://127.0.0.1:${LECTER_PORT}/sessions \\
    -H "Content-Type: application/json" \\
    -d '{"persona_id":"wife","scene":"royal_chambers","mood":"warm"}' \\
    | python3 -c "import sys,json; print(json.load(sys.stdin)['session_id'])")

  curl -s -X POST "http://127.0.0.1:${LECTER_PORT}/sessions/\${SESSION_ID}/chat" \\
    -H "Content-Type: application/json" \\
    -d '{"message":"You return late from the war council, my lord.","stream":false}'

Launch Interactive CLI inside Podman:
  ./scripts/run_cli_podman.sh --persona wife --scene royal_chambers --mood warm

Single-turn non-interactive CLI test inside Podman:
  ./scripts/run_cli_podman.sh --persona army_chief --scene war_tent --mood strategic \\
    --once "The northern scouts report movement at the pass, Your Majesty."

View logs / stop deployment:
  podman logs -f lecter-api
  podman compose down
========================================================================
EOF
