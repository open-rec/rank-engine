#!/usr/bin/env bash
set -euo pipefail

exec uvicorn core.server.main:app --app-dir "$(dirname "${BASH_SOURCE[0]}")" \
  --host "${RANK_HOST:-0.0.0.0}" \
  --port "${RANK_PORT:-8123}" \
  --workers "${RANK_WORKERS:-1}"
