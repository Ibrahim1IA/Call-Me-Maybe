PYTHON = uv run python
PACKAGE = src
# Extra CLI options: make run ARGS="--input path/to/tests.json"
ARGS ?=

.PHONY: install run debug clean lint lint-strict test

install:
	uv sync

run:
	$(PYTHON) -m $(PACKAGE) $(ARGS)

debug:
	$(PYTHON) -m pdb -m $(PACKAGE) $(ARGS)

clean:
	find . -type d -name "__pycache__" -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

test:
	uv run pytest -q
