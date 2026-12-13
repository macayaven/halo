#!/bin/sh
# Loopback rehearsal with fresh local state and no cloud credentials.
set -eu
cd "$(dirname "$0")/.."
umask 077
py=${PYTHON:-python3}
: "${PIGUARD_SANDBOX_IMAGE:?Set PIGUARD_SANDBOX_IMAGE to an approved local Python image ID}"
image=$(docker --host unix:///var/run/docker.sock image inspect --format '{{.Id}}' -- "$PIGUARD_SANDBOX_IMAGE")
state=${PIGUARD_DEMO_STATE:-$(mktemp -d "${TMPDIR:-/tmp}/piguard-fnk0025.XXXXXX")}
mkdir -p "$state"
exec env -i "PATH=$PATH" "HOME=$HOME" "PYTHONDONTWRITEBYTECODE=1" \
  "PIGUARD_VISITOR_DB_PATH=$state/owners.sqlite" "PIGUARD_VERIFIER_DB_PATH=$state/verifier.sqlite" \
  "PIGUARD_SANDBOX_IMAGE=$image" PIGUARD_KIT=fnk0025 \
  "$py" -m uvicorn app:app --host 127.0.0.1 --port "${PORT:-17867}" --no-access-log --log-level warning
