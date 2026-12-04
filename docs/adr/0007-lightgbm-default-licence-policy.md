# 0007. LightGBM by default, optional engines, permissive licences only

**Status:** Accepted. Implemented in `ml/models/engines/`.

## Context

A good default model must be fast, strong on tabular data and free for commercial use. Some attractive models have licences that forbid exactly the use this project is for.

## Decision

- LightGBM is the default engine. XGBoost, scikit-learn models, and the optional AutoGluon and TabICL sit behind one engine interface and are used only if installed.
- Every dependency and default model must have a permissive licence (MIT, BSD, Apache-2.0, PostgreSQL). Non-commercial or "not for production" packages and weights are not defaults and not bundled.
- Every run records the engine name and version, so results can be reproduced (the run manifest).

## Consequences

- A model that is slightly better but not freely usable is out of the default path.
- Optional engines mean an engine can be missing; asking for one that is not installed fails with a clear error, not a silent swap.

## Optional tools: licence check

Checked against each project's `LICENSE` file at the pinned version. None is a backend dependency or a default.

| Tool | Pinned in | Licence | Checked | Used for |
|---|---|---|---|---|
| garak 0.18.0 (NVIDIA) | `backend/requirements-redteam.txt` | Apache-2.0 | 2026-12-05 | red-team probes (#206); its PyPI metadata has no licence field, the licence is the repository's `LICENSE` |
| PyRIT 1.2.1 (Microsoft) | `backend/requirements-redteam.txt` | MIT | 2026-12-05 | red-team converters (#206) |
| promptfoo 0.127.0 | npm (named in `requirements-redteam.txt`) | MIT | 2026-12-05 | red-team plugins (#206) |

These tools pull in many transitive packages whose licences were not audited; they stay opt-in, in their own environment, and nothing is bundled. Re-check the licence when the pin changes.

## Alternatives considered

- **AutoGluon as the default.** Strong, but heavy to install and slow for one run per feature. Kept as an option, and as the benchmark to beat (#67).
- **A neural tabular model as the default.** Slower and less predictable. Rejected for now.

## Evidence and issues

`test_engines.py`, `test_engine_e2e.py`, `test_rerun.py`. Issues: #40, #94, #67.
