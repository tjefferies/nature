.PHONY: help install test test-data lint format format-check ci

help:
	@echo "make install       uv sync (the library, its dependencies and the dev group)"
	@echo "make test          the tests, on the CPU, with the synthetic sample stores"
	@echo "make test-data     the data tooling's tests (its own uv project, in data/)"
	@echo "make lint          ruff check"
	@echo "make format        ruff format"
	@echo "make format-check  ruff format --check"
	@echo "make ci            format-check, lint and test"

install:
	uv sync

test:
	uv run python -m pytest tests/

test-data:
	uv run --project data --group transform --group test python -m pytest data/tests

lint:
	uv run ruff check nature/ tests/

format:
	uv run ruff format nature/ tests/

format-check:
	uv run ruff format --check nature/ tests/

ci: format-check lint test test-data
