# Usage: make setup | train | serve | replay | stream | clean | distclean   (see README "How to run")
# HTTP pipeline: open two terminals — `make serve` in one, `make replay` in the other.
# File worker:   `make stream` runs the full pipeline in a single process (no server needed).
#
# Needs only a shell, make, curl and internet. Python does NOT need to be installed:
# `make setup` fetches a pinned uv, which downloads Python $(PYTHON_VERSION) if missing.

PYTHON_VERSION := 3.12
UV_VERSION     := 0.13.9

# Where to install uv if it is not already on PATH. Override: make setup UV_INSTALL_DIR=/some/dir
UV_INSTALL_DIR ?= $(HOME)/.local/bin

# Prefer a uv already on PATH. Its exact version does not change the result, because the
# Python version and every package version are pinned.
UV := $(or $(shell command -v uv 2>/dev/null),$(UV_INSTALL_DIR)/uv)

VENV := .venv
BIN  := $(VENV)/bin

.PHONY: setup train serve replay stream test clean distclean

setup: $(VENV)/.installed

# Install the pinned uv. UV_NO_MODIFY_PATH=1: do not edit the user's .bashrc/.zshrc.
$(UV_INSTALL_DIR)/uv:
	curl -LsSf https://astral.sh/uv/$(UV_VERSION)/install.sh \
		| env UV_INSTALL_DIR="$(UV_INSTALL_DIR)" UV_NO_MODIFY_PATH=1 sh

# Rebuilt only when requirements.txt changes.
$(VENV)/.installed: requirements.txt | $(UV)
	rm -rf $(VENV)
	$(UV) venv --python $(PYTHON_VERSION) $(VENV)
	$(UV) pip install --python $(BIN)/python -r requirements.txt
	touch $@

# Fit the model and write models/model.joblib + models/model_meta.json
train: setup
	PYTHONPATH=src $(BIN)/python -m sessionrisk.train

# Start the HTTP scoring service (keep running in terminal 1)
serve: setup
	PYTHONPATH=src $(BIN)/uvicorn sessionrisk.app:app --host 0.0.0.0 --port 8000

# Replay stream_sessions.csv through the running service (run in terminal 2)
replay: setup
	PYTHONPATH=src $(BIN)/python -m sessionrisk.replay

# Standalone file worker — scores stream_sessions.csv without a running server
stream: setup
	PYTHONPATH=src $(BIN)/python -m sessionrisk.stream

test: setup
	PYTHONPATH=src:tests $(BIN)/pytest

clean:
	rm -rf output .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

# clean + remove the virtualenv (uv itself and its Python cache are left in place)
distclean: clean
	rm -rf $(VENV)
