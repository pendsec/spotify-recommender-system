PYTHON ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: setup data download preprocess playlists real-playlists eval eda notebooks test lint format

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev,notebooks]"

data: download preprocess playlists real-playlists

download:
	$(BIN)/recsys download

preprocess:
	$(BIN)/recsys preprocess

playlists:
	$(BIN)/recsys make-playlists --benchmark synthetic

real-playlists:
	$(BIN)/recsys download-playlists
	$(BIN)/recsys make-playlists --benchmark real

eval:
	$(BIN)/recsys evaluate

eda:
	$(BIN)/jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb \
		notebooks/03_real_playlists.ipynb

notebooks:
	$(BIN)/jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

test:
	$(BIN)/pytest

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .
