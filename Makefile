.PHONY: setup audit pipeline dashboard lint test

setup:
	uv sync

audit:
	uv run bankmkt audit-2024

pipeline: audit
	uv run bankmkt telegram
	uv run bankmkt phone

dashboard:
	uv run streamlit run src/bankmkt/dashboard.py

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

test:
	uv run pytest --cov=bankmkt --cov-report=term-missing
