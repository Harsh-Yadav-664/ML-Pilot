# Private single-operator score review

From a clean checkout with Docker, build and smoke-test the wheel and UI together.

```sh
docker build -f docker/Dockerfile -t mlpilot:local .
bash docker/smoke-local.sh mlpilot:local
```

The smoke test creates disposable state. It checks non-root execution, health,
the UI, owner-only token permissions, missing and wrong credentials, successful
API access and absence of the startup sign-in link in container logs. It opens
no ports and allows no external network. Record the source commit and image ID
when repeating the test. Base tags and Python dependency ranges can change.

For a local session with retained data, use a dedicated volume and a loopback
binding. Keep the host, volume and browser profile private.

```sh
docker run --rm --name mlpilot-private --cpus 2 --memory 3g --pids-limit 256 \
  --cap-drop ALL --security-opt no-new-privileges \
  -e MLPILOT_PRIVATE_LOGS=1 -e JOB_WORKERS=1 \
  -v mlpilot-private:/data -p 127.0.0.1:8000:8000 mlpilot:local
```

The operator uses the token in /data/token in the local UI's #token= fragment.
Keep it out of chat, tickets, command arguments and shared logs. Private logging
suppresses the CLI sign-in link. Treat the remaining logs, reports, project
metadata, filenames, connection settings and backups as sensitive. The bearer
token grants access to the entire instance. Never share it among tenants.
The interactive command permits outbound connections. Restrict egress at the
host when access to external providers, databases or endpoints is unwanted.

## What to expect

- One API process admits up to eight queued or running audit jobs across
  projects. HTTP 429 gives a 30-second retry hint. Additional API processes
  would need coordinated admission. The example runs one job at a time.
- The service copies each upload into a private job directory with exclusive
  file creation. It refuses files over 200 MiB each and rejects pickle models.
  Multipart parsing can consume temporary disk before these checks. Budget for
  that separately and enforce request limits at any ingress.
- Cancel via POST /api/v1/projects/{project_id}/jobs/{job_id}/cancel. A queued
  cancellation removes the inputs after the database update. Running jobs
  check at step boundaries. An in-flight native call can continue until it
  returns. A late request can lose to completion. The job can end cancelled
  while the existing audit view reports failure with a cancellation reason.
- Successful and failed jobs attempt file removal. Stale running jobs are
  marked failed during restart recovery and their input directories reclaimed.
  Disk errors or a crash between commit and cleanup can leave files. Inspect
  retained state under the operator's retention policy.
- Health indicates HTTP liveness. Check actual jobs and free disk separately.
  Multi-user authorization, hard per-job deadlines, disaster recovery and
  capacity under concurrent tenants still need separate testing.
