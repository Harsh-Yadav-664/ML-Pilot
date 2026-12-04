# 0007. LightGBM by default, optional engines, permissive licences only

**Status:** Accepted. Implemented in `ml/models/engines/`.

## Context

A good default model must be fast, strong on tabular data and free for commercial use. Some attractive models have licences that forbid exactly the use this project is for.

## Decision

- LightGBM is the default engine. XGBoost, CatBoost, scikit-learn models, and the optional AutoGluon and TabICL sit behind one engine interface; the optional ones are used only if installed.
- CatBoost (Apache-2.0) is a required dependency since #199: with a time budget (`mlpilot build --budget 5m`) the model search (`ml/models/search.py`) tries LightGBM and CatBoost configurations by successive halving on the validation rows and averages the best one to three. Without a budget the run's model is LightGBM, as before.
- Every dependency and default model must have a permissive licence (MIT, BSD, Apache-2.0, PostgreSQL). Non-commercial or "not for production" packages and weights are not defaults and not bundled.
- Every run records the engine name and version, so results can be reproduced (the run manifest).

### Licence checks

- **Every runtime dependency** is checked by `python -m scripts.check_licences` (and by `tests/unit/test_licences.py` in CI): it walks `requirements.txt` and everything it requires on the machine, reads each licence from the package metadata, and fails on any licence it cannot show to be permissive. The few reviewed exceptions are listed in the script with a reason (certifi and tqdm are MPL-2.0 and used unmodified; `nvidia-nccl-cu12`/`-cu13`, which xgboost pulls in on Linux x86-64, carries NVIDIA's licence, predates #199 and needs its own review).
- **CatBoost** 1.2.10, checked on 2026-12-04: package metadata "Apache License, Version 2.0". Its own requirements (graphviz, matplotlib, plotly, scipy, six, numpy, pandas) are MIT, PSF-based or BSD.
- **TabICL** 2.2.1, checked on 2026-12-04 from the licence text in its PyPI metadata (the repository's LICENSE file): BSD-3-Clause (Soda team, Inria), except `src/tabicl/forecast`, which is Apache-2.0 (derived from TabPFN-TS by Prior Labs). Its pretrained weights on Hugging Face (`jingang/TabICL`, `jingang/TabICL-clf`) are tagged `license:bsd-3-clause`. The licences would allow it as a default, but it **stays optional**: it needs PyTorch (a large install) and, in the #197 benchmark, about 10x the CPU time of MLPilot's LightGBM. It is not in the budgeted search's portfolio. Re-check the licences of the code and the weights before changing that.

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

`test_engines.py`, `test_engine_e2e.py`, `test_rerun.py`, `test_model_search.py`, `test_licences.py`. Issues: #40, #94, #67, #199.
