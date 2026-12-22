SHELL := /usr/bin/env bash
.DEFAULT_GOAL := help

UV  ?= uv
PY  ?= python
RUFF ?= ruff

MC_MAPPING_ARGS ?=
LOG_DIR      ?=

TREE_IGNORE := .venv|binary_models|logging|*pyc|tests|datasets|.pytest_cache|.ruff_cache|.git|assets|feature_engineering|.vscode

TARGET_IP ?= 192.168.1.0/24

.PHONY: help sync sync-lean test test.cov clean lab-day lint style tree update-cade build preflight deps.check scan \
        bin.test bin.unsw label mc-label capex-label merge overall.perf overall.scrape \
        study-a-rg3 study-b-rg3 study-c-rg3 study-c-llm-rg3

help: 
	@echo "Targets:"
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "Examples:"
	@echo "  make sync         # full deployment env: torch + xgboost + cade + dev"
	@echo "  make sync-lean    # torch + dev only, no xgboost (matches CI; avoids the"
	@echo "                    # nvidia-nccl-cu12/cu13 file collision between torch and xgboost's GPU wheel)"
	@echo "  make test"
	@echo "  make lab-day ARGS=\"--dry-run\"   # submit every deck simulation to Slurm"
	@echo "  make label UNLABELED_DATASET_PATH=datasets/CEFlows2/CEFlows2_merged.csv"
	@echo "  make mc-label  UNLABELED_DATASET_PATH=datasets/CEFlows2/CEFlows2_merged.csv MC_MAPPING_ARGS='--mapping 192.168.1.192,192.168.1.103,XMasAttack'"
	@echo "  make capex-label FLOWS_CSV=flows.csv GT_CSV='capex_gt_a.csv capex_gt_b.csv' [FLOW_TZ=America/New_York]"
	@echo "  make merge     LABELED_DATASET_PATH=datasets/CEFlows2/indiv"
	@echo "  make overall.perf   LOG_DIR=logs"
	@echo "  make overall.scrape LOG_DIR=logs"

sync: ## Full deployment env: torch + xgboost + cade + dev
	$(UV) sync --group lambda-torch

sync-lean: ## torch + dev only (matches CI; skips xgboost to avoid its nvidia-nccl-cu12 vs torch's cu13 collision)
	$(UV) sync --group torch

test: 
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
	NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
	PYTORCH_ENABLE_MPS_FALLBACK=1 \
	$(UV) run pytest -q

test.cov:
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
	NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
	PYTORCH_ENABLE_MPS_FALLBACK=1 \
	$(UV) run pytest --cov=src --cov-report=term-missing --cov-report=xml

bin.test: 
	$(UV) run firce \
		datasets/CETrain/combined_data.csv \
		datasets/CEFlows2/CEFlows2_merged.csv \
	 	--log2File --modelVariant "feedforward" --ceType "approx_tce" --max_rows 100000 \
	 	--useCircularLogger --debug --useMLP --useAC \
		--pipeline simulation

bin.unsw:
	$(UV) run firce \
		datasets/UNSW_NB15/NF-UNSW-NB15-v3.csv \
		datasets/CEFlows2/CEFlows2_merged.csv \
	 	--log2File --modelVariant "feedforward" --ceType "approx_tce" --max_rows 100000 \
	 	--useCircularLogger --debug --useMLP --useAC --unsw \
		--pipeline simulation

label:
	@if [ -z "$(UNLABELED_DATASET_PATH)" ]; then echo "ERROR: set UNLABELED_DATASET_PATH=..."; exit 1; fi
	$(UV) run scripts/labeling.py --dataset_path "$(UNLABELED_DATASET_PATH)"

mc-label:
	@if [ -z "$(UNLABELED_DATASET_PATH)" ]; then echo "ERROR: set UNLABELED_DATASET_PATH=..."; exit 1; fi
	@if [ -z "$(MC_MAPPING_ARGS)" ]; then echo "ERROR: set MC_MAPPING_ARGS='--mapping SRC_IP,DST_IP,ATTACK_NAME [--mapping ...]'"; exit 1; fi
	$(UV) run scripts/mc_labeling.py "$(UNLABELED_DATASET_PATH)" $(MC_MAPPING_ARGS)

capex-label:
	@if [ -z "$(FLOWS_CSV)" ]; then echo "ERROR: set FLOWS_CSV=..."; exit 1; fi
	@if [ -z "$(GT_CSV)" ]; then echo "ERROR: set GT_CSV=..."; exit 1; fi
	$(UV) run scripts/capex_labeling.py "$(FLOWS_CSV)" $(GT_CSV) $(if $(FLOW_TZ),--flowTz "$(FLOW_TZ)")

merge:
	@if [ -z "$(LABELED_DATASET_PATH)" ]; then echo "ERROR: set LABELED_DATASET_PATH=..."; exit 1; fi
	$(UV) run scripts/merge.py --dataset_path "$(LABELED_DATASET_PATH)"

overall.perf: 
	@if [ -n "$(LOG_DIR)" ]; then \
		$(UV) run scripts/overall_perf_stats.py --log_dir "$(LOG_DIR)"; \
	else \
		$(UV) run scripts/overall_perf_stats.py
	fi

overall.scrape:
	@if [ -n "$(LOG_DIR)" ]; then \
		$(UV) run scripts/overall_stats_scraper.py --log-dir "$(LOG_DIR)"; \
	else \
		$(UV) run scripts/overall_stats_scraper.py --log-dir ./logging/ac; \
	fi

lint: 
	uv run $(RUFF) format .
	uv run $(RUFF) check . --fix

style: lint

tree: ## Print repo tree (ignoring common dirs)
	tree -a --dirsfirst -I "$(TREE_IGNORE)" .

update-cade:
	$(UV) remove cade-firce || true
	$(UV) add "cade-firce @ git+ssh://git@github.com/DFAIR-LAB-Augusta/CADE_FIRCE.git@dev"

build: ## Build sdist/wheel
	$(UV) build

clean: ## Remove build & test artifacts
	rm -rf dist build *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} + && rm -rf .pytest_cache
	
preflight: ## Build + run twine metadata checks
	$(UV) build
	$(UV) tool run twine check dist/*

deps.check: ## Check for dependency issues
	$(UV) run deptry .

scan: ## Basic Nmap scans of devices
	$(UV) run scripts/scanner.py \
		--targets "$(TARGET_IP)" \
		--exclude 192.168.1.1 \
		--output-dir ./logging/scans \
		--include-closed \
		--stages 1 2 3 \
		--aggressive \
		--sudo

study-a-rg3: ## Study A on the rg3 preset, five deck seeds, primary model (about 35 min)
	$(UV) run python -m firce.experiments --preset rg3 --seeds 17 42 67 92 117 --modelVariant feedforward --useMLP --ceType ice --out datasets/RG3_derived/results

study-b-rg3: ## Study B (SHAP and LIME) on the rg3 preset, five deck seeds, primary model (runtime not yet measured)
	$(UV) run python -m firce.experiments --preset rg3 --seeds 17 42 67 92 117 --modelVariant feedforward --useMLP --ceType ice --studyB --studyBExplainer both --out datasets/RG3_derived/results

study-c-rg3: ## Study C (report scoring) on the rg3 preset, five deck seeds, primary model; Study B run included (about 13 min)
	$(UV) run python -m firce.experiments --preset rg3 --seeds 17 42 67 92 117 --modelVariant feedforward --useMLP --ceType ice --studyB --studyBExplainer both --studyC --out datasets/RG3_derived/results

SEEDS ?= 17
RUN_ID ?=
study-c-llm-rg3: ## Study C with four US-origin LLMs x three prompt strategies on rg3; run on Slurm (SEEDS, RUN_ID overridable)
	$(UV) run python -m firce.experiments --preset rg3 --seeds $(SEEDS) --modelVariant feedforward --useMLP --ceType ice --studyB --studyBExplainer both --studyC --noveltyLlmModels phi4-mini olmo2-7b granite33-8b llama31-8b --noveltyPromptStrategies zero_shot few_shot cot $(if $(RUN_ID),--runId $(RUN_ID)) --out datasets/RG3_derived/results

ARGS ?=
lab-day: ## Submit every deck simulation to Slurm (ARGS="--dry-run", "--only a,b", "--skip d2-sweep")
	bash scripts/slurm/lab_day.sh $(ARGS)
