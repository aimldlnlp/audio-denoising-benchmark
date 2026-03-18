PYTHON ?= python

.PHONY: install test run-fast run-full clean

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e .[dev]

test:
	PYTHONPATH=src $(PYTHON) -m pytest -q

run-fast:
	PYTHONPATH=src $(PYTHON) -m audio_denoising_benchmark.cli full --config configs/fast_dev.yaml

run-full:
	PYTHONPATH=src $(PYTHON) -m audio_denoising_benchmark.cli full --config configs/full_benchmark.yaml

clean:
	rm -rf .pytest_cache build dist src/*.egg-info
