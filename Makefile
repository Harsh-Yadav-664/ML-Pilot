# `make benchmark DATASET=rel-f1` runs every method over every seed on a RelBench task, then writes
# benchmarks/results/RESULTS.md from the result files (issue #65; the published table is the
# hand-written benchmarks/RESULTS.md, issue #66). It needs `pip install -r
# benchmarks/requirements.txt` and downloads the dataset on first use. Method d (strong model) is
# skipped, and says so, unless MLPILOT_BENCH_STRONG_MODEL=provider:model and that provider's API key
# are set; method c uses MLPILOT_BENCH_CHEAP_MODEL the same way and runs on the offline stub without.
PYTHON ?= python
DATASET ?= rel-f1
TASK ?= driver-dnf
METHODS ?= a b c d
SEEDS ?= 0 1 2
BENCH = $(PYTHON) benchmarks/relbench/run.py

.PHONY: benchmark
benchmark:
	@fail=0; \
	for m in $(METHODS); do for s in $(SEEDS); do \
		$(BENCH) --dataset $(DATASET) --task $(TASK) --method $$m --seed $$s || fail=1; \
	done; done; \
	$(BENCH) --aggregate || fail=1; \
	exit $$fail

# `make benchmark-openml` is the single-table builder benchmark (issues #67 and #197): MLPilot's
# builder, default and tuned LightGBM, AutoGluon (medium, best quality) and TabICL (if installed) on
# OpenML binary, multiclass and regression datasets, every seed, then benchmarks/openml/RESULTS.md
# from the result files. OPENML_SUBSET=quick (4 small datasets) or all (the 24 of DATASETS in
# benchmarks/openml/openml_harness.py); OPENML_DATASETS overrides it with explicit OpenML ids. It
# needs `pip install -r benchmarks/openml/requirements.txt` and downloads the datasets on first use.
# MLPilot runs on the offline stub (no feature is proposed) unless
# MLPILOT_BENCH_CHEAP_MODEL=provider:model and that provider's API key are set.
OPENML = $(PYTHON) benchmarks/openml/openml_run.py
OPENML_SUBSET ?= quick
OPENML_DATASETS ?= $(shell $(OPENML) --print-datasets $(OPENML_SUBSET))
OPENML_METHODS ?= mlpilot mlpilot_budget lgbm_default lgbm_tuned ag_medium ag_best tabicl
OPENML_SEEDS ?= 0
AG_SECONDS ?= 90
TUNE_TRIALS ?= 25
TUNE_SECONDS ?= 60
CPU_USD_PER_HOUR ?= 0.048

.PHONY: benchmark-openml
benchmark-openml:
	@fail=0; \
	for d in $(OPENML_DATASETS); do for m in $(OPENML_METHODS); do for s in $(OPENML_SEEDS); do \
		$(OPENML) --dataset $$d --method $$m --seed $$s --ag-seconds $(AG_SECONDS) \
			--tune-trials $(TUNE_TRIALS) --tune-seconds $(TUNE_SECONDS) \
			--cpu-usd-per-hour $(CPU_USD_PER_HOUR) || fail=1; \
	done; done; done; \
	$(OPENML) --aggregate || fail=1; \
	exit $$fail
