PYTHON ?= .venv/bin/python
SYSTEM_PYTHON ?= python3
ARGS ?=

.PHONY: help eagle controllers network test requirements

help:
	@echo "make eagle ARGS='train --help'   Run any EAGLE command"
	@echo "make controllers ARGS='--network networks/v0.json'"
	@echo "make network ARGS='--network networks/v0.json --cli'"
	@echo "make test                      Run EAGLE, os-ken controller, and Mininet unit tests"
	@echo "make requirements              Regenerate requirements.txt from uv.lock"

eagle:
	$(PYTHON) -m EAGLE $(ARGS)

controllers:
	$(PYTHON) -m osken $(ARGS)

network:
	sudo $(SYSTEM_PYTHON) -m mininet $(ARGS)

test:
	$(PYTHON) -m unittest discover -s EAGLE/tests
	$(PYTHON) -m unittest discover -s osken/tests
	$(SYSTEM_PYTHON) -m unittest discover -s mininet/tests

requirements:
	uv export --locked --no-hashes --format requirements-txt --output-file requirements.txt
