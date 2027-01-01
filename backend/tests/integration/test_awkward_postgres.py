"""A run, its scores and its export on the Postgres real companies have: a schema that is not
``public``, UUID keys, mixed-case names, money columns and a server whose clock is not in UTC."""

from __future__ import annotations

import io
import os
import zipfile

import pytest

from app.jobs import handlers
from tests.fixtures.api import API
from tests.fixtures.gateway import recording_gateway
from tests.fixtures.postgres import pg_spec
from tests.integration.conftest import admin_connection
from tests.integration.test_export_bundle import run_script, started_run
from tests.integration.test_run_loop_api import finished, runs_url
from tests.integration.test_tasks_api import take_snapshot

SCHEMA = "mlpilot_awkward"
ROLE, PASSWORD = "mlpilot_awkward_ro", "awkward-test-pass-7712"
SPEC = f"""
name: churn
description: No order in the next 30 days.
entity: {{table: {SCHEMA}.Customers, key: id, created_at: "Signup At"}}
eligibility: ['"Signup At" < :cutoff']
target:
  type: binary
  window: {{start: ":cutoff", end: ":cutoff + interval '30 days'"}}
  expression: {{table: {SCHEMA}.order_items, agg: count, compare: "= 0"}}
horizon: 30d
cutoffs: {{start: 2023-09-01, end: 2024-11-01, every: 1 month}}
split: {{val_from: 2024-05-01, test_from: 2024-08-01}}
metric: pr_auc
"""
SETUP = f"""
DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;
CREATE SCHEMA {SCHEMA};
CREATE TABLE {SCHEMA}."Customers" (id uuid PRIMARY KEY, "Signup At" timestamptz NOT NULL, city text);
CREATE TABLE {SCHEMA}.order_items (id uuid PRIMARY KEY,
  customer_id uuid REFERENCES {SCHEMA}."Customers" (id), "Total $" numeric(12, 2), placed_at timestamptz);
SELECT setseed(0.5);
INSERT INTO {SCHEMA}."Customers"
  SELECT md5('c' || i)::uuid, '2023-01-01 00:00+00'::timestamptz + random() * interval '200 days',
         (ARRAY['O''Fallon', 'Zürich', NULL])[1 + i % 3] FROM generate_series(1, 200) i;
INSERT INTO {SCHEMA}.order_items
  SELECT md5('o' || i || '-' || n)::uuid, md5('c' || i)::uuid, (random() * 100)::numeric(12, 2),
         '2023-07-20 00:00+00'::timestamptz + random() * interval '530 days'
  FROM generate_series(1, 200) i, generate_series(1, 5 + i % 30) n;
CREATE ROLE {ROLE} LOGIN PASSWORD '{PASSWORD}';
ALTER ROLE {ROLE} SET timezone = 'Asia/Kolkata';
GRANT USAGE ON SCHEMA {SCHEMA} TO {ROLE};
GRANT SELECT ON ALL TABLES IN SCHEMA {SCHEMA} TO {ROLE};
"""


def drop(admin) -> None:
    admin.run(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    if admin.run("SELECT 1 FROM pg_roles WHERE rolname = :r", r=ROLE):
        admin.run(f"DROP OWNED BY {ROLE}")
        admin.run(f"DROP ROLE {ROLE}")


@pytest.fixture
def awkward_pg():
    spec = pg_spec()
    admin = admin_connection(spec)
    drop(admin)
    for statement in SETUP.split(";\n"):
        if statement.strip():
            admin.run(statement)
    try:
        yield spec
    finally:
        drop(admin)
        admin.close()


async def test_a_run_scores_and_exports(client, project_id, awkward_pg, monkeypatch, tmp_path):
    monkeypatch.setenv("AWKWARD_PW", PASSWORD)
    gateway = recording_gateway()
    monkeypatch.setattr(handlers, "make_gateway", lambda: gateway)
    created = await client.post(
        f"{API}/projects/{project_id}/connections/",
        json={
            "name": "awkward",
            "dialect": "postgres",
            "host": awkward_pg.host,
            "port": awkward_pg.port,
            "database": awkward_pg.database,
            "username": ROLE,
            "password_env": "AWKWARD_PW",
        },
    )
    assert created.status_code == 201, created.text
    connection = created.json()["id"]
    tables = [f"{SCHEMA}.Customers", f"{SCHEMA}.order_items"]
    version = await take_snapshot(client, project_id, connection, "2025-01-01T00:00:00Z", tables)
    _, run_id = await started_run(client, project_id, connection, version, SPEC)
    started = await client.post(runs_url(project_id, f"/{run_id}/start"), json={"max_rounds": 1})
    assert started.status_code == 202, started.text
    job = await finished(client, project_id, started.json()["job_id"])
    assert job["status"] == "succeeded", job

    scored = await client.post(
        runs_url(project_id, f"/{run_id}/score"), json={"cutoff": "2024-11-01T00:00:00"}
    )
    assert scored.status_code == 200, scored.text
    assert scored.json()["summary"]["n_scored"] == 200
    assert len(scored.json()["preview"][0]["entity_id"]) == 36  # a readable UUID

    bundle = await client.get(runs_url(project_id, f"/{run_id}/export"))
    assert bundle.status_code == 200, bundle.text
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as z:
        z.extractall(tmp_path / "out")
    (root,) = (tmp_path / "out").iterdir()
    url = (
        f"postgresql://{ROLE}:{PASSWORD}@{awkward_pg.host}:{awkward_pg.port}/{awkward_pg.database}"
    )
    env = {**os.environ, "MLPILOT_DB_URL": url}
    verified = await run_script(root, env, "--verify")
    assert "OK: reproduced within 1e-6" in verified.stdout, verified.stdout + verified.stderr
    again = await run_script(root, env, "--cutoff", "2024-11-01", "--out", "s.csv")
    assert again.returncode == 0, again.stdout + again.stderr
    assert len((root / "s.csv").read_text().splitlines()) == 201
