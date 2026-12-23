# For Linux and macOS. On Windows use the commands in the README.
# make run    -> sets up .venv the first time, then serves the app on http://127.0.0.1:7860
# make test   -> all tests;  make check -> the accuracy check (needs DENTEX, see README)
PORT ?= 7860
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: run install install-dev test lint check docker

run: install
	$(PY) -m uvicorn thirtytwo.server:app --host 127.0.0.1 --port $(PORT) --no-access-log

install: $(VENV)/.installed
install-dev: $(VENV)/.installed-dev

$(VENV)/.installed: requirements.txt
	python3 -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip uninstall -y opencv-python
	$(PY) -m pip install --force-reinstall --no-deps opencv-python-headless==5.0.0.93
	touch $@

$(VENV)/.installed-dev: $(VENV)/.installed requirements-training.txt requirements-dev.txt
	$(PY) -m pip install -r requirements-training.txt -r requirements-dev.txt
	touch $@

test: install-dev
	$(PY) -m pytest

lint: install-dev
	$(PY) -m ruff check .

check: install-dev
	$(PY) tools/accuracy_check.py

docker:
	docker build -t thirtytwo .
	docker run --rm -p $(PORT):7860 -v thirtytwo-weights:/home/user/assets thirtytwo
