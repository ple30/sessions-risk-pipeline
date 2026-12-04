# Usage: make setup | eda | clean | distclean   (see README "How to run")
#
# Needs only a POSIX shell, make, curl and internet. Python does NOT need to be installed:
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

.PHONY: setup eda clean distclean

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

# Print the sensor names found in the training data
eda: setup
	PYTHONPATH=src $(BIN)/python -m sessionrisk.eda

clean:
	rm -rf output .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

# clean + remove the virtualenv (uv itself and its Python cache are left in place)
distclean: clean
	rm -rf $(VENV)
