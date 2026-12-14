PYTHON = uv run python
PACKAGE = src

ARGS = --functions_definition data/input/functions_definition.json \
		--input data/input/function_calling_tests.json \
		--output data/output/function_calls.json

install:
	uv sync

run:
	$(PYTHON) -m $(PACKAGE) $(ARGS)

debug:
	$(PYTHON) -m pdb -m $(PACKAGE) $(ARGS) --debug

clean:
	find . -type d -name "__pycache__" -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs


.PHONY: install run debug clean lint 