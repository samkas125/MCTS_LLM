.PHONY: install test lint vllm-server mcts grpo sft eval loop ablations download-data preprocess setup-data

export PYTHONPATH := $(shell pwd):$(PYTHONPATH)
export HF_HOME := /workspace/.cache/huggingface
export HF_DATASETS_CACHE := /workspace/.cache/huggingface/datasets
export TRANSFORMERS_CACHE := /workspace/.cache/huggingface/transformers
export PIP_CACHE_DIR := /workspace/.cache/pip

install:
	pip install -e ".[dev]"

test:
	pytest tests/ -v

lint:
	ruff check mcts_llm/ tests/ scripts/
	ruff format --check mcts_llm/ tests/ scripts/

format:
	ruff format mcts_llm/ tests/ scripts/

# vLLM server for MCTS data generation (full GPU)
vllm-server:
	bash scripts/start_vllm_server.sh

# Data pipeline
download-data:
	python -c "from mcts_llm.data.download import download_all_datasets; download_all_datasets('data/raw')"

preprocess:
	python -c "from mcts_llm.data.preprocess import preprocess_all; preprocess_all('data/raw', 'data/processed')"

# Download + preprocess in one step
setup-data: download-data preprocess

# Pipeline stages
mcts:
	python scripts/run_mcts.py

grpo:
	python scripts/run_grpo.py --max-problems 100

sft:
	python scripts/run_sft.py

eval:
	python scripts/run_eval.py

# Full pipeline
loop:
	python scripts/run_loop.py $(LOOP_ARGS)

ablations:
	python scripts/run_ablations.py
