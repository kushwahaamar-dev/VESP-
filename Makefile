PYTHON := ./tvb_env/bin/python
# Globally installed pytest plugins in this environment pull in undeclared
# dependencies, so autoloading is disabled for a clean run.
PYTEST := PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest

.PHONY: test lint check patient-hup185 clean

test:
	$(PYTEST) tests/

lint:
	$(PYTHON) -m ruff check --select F,E9 vep/ tests/ patient_pipeline.py

check: lint test

patient-hup185:
	$(PYTHON) patient_pipeline.py --patient HUP185 --duration 6000 \
		--output reports/HUP185.html

clean:
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
