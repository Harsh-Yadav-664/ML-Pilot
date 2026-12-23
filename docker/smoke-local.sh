#!/usr/bin/env bash
# Disposable single-user smoke. No host ports, bind mounts or external network.
set -euo pipefail
container=$(docker run --rm --detach --network none --cpus 2 --memory 3g \
    --pids-limit 256 --cap-drop ALL --security-opt no-new-privileges \
    -e MLPILOT_PRIVATE_LOGS=1 -e JOB_WORKERS=1 "${1:-mlpilot:local}")
trap 'docker stop "$container" >/dev/null' EXIT
docker exec -i "$container" python - <<'PY'
import os
from pathlib import Path
import time

import httpx

assert os.getuid() != 0
with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False, timeout=5) as client:
    for _ in range(90):
        try:
            if client.get("/health").status_code == 200:
                break
        except httpx.TransportError:
            pass
        time.sleep(1)
    else:
        raise SystemExit("Health check timed out")
    assert client.get("/").status_code == 200
    projects = "/api/v1/projects/"
    assert client.get(projects).status_code == 401
    assert client.get(projects, headers={"Authorization": "Bearer wrong"}).status_code == 401
    token = Path("/data/token")
    assert token.stat().st_mode & 0o077 == 0
    client.headers["Authorization"] = "Bearer " + token.read_text().strip()
    assert client.get(projects).status_code == 200
    print("Health, UI, private token file, rejected and authorized requests passed")
PY
if docker logs "$container" 2>&1 | grep -F '#token=' >/dev/null; then
    echo 'Unexpected sign-in link in container logs' >&2
    exit 1
fi
echo 'No sign-in link in container logs'
