.PHONY: setup all collect ingest sysid bench test clean
PY ?= python3

setup:
	./scripts/setup_menagerie.sh
	$(PY) -m pip install -e ".[dev]"

all: collect ingest sysid bench
collect:
	$(PY) -m armsimid.cli collect
ingest:
	$(PY) -m armsimid.cli ingest
sysid:
	$(PY) -m armsimid.cli sysid
bench:
	$(PY) -m armsimid.cli bench
test:
	$(PY) -m pytest -q
clean:
	rm -rf data results
