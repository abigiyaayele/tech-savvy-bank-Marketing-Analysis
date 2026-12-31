.PHONY: setup audit lint test

setup:
	uv sync

audit:
	uv run bankmkt audit-2024

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

test:
	uv run pytest --cov=bankmkt --cov-report=term-missing
