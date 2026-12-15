.DEFAULT_GOAL := help
.PHONY: help install fmt lint typecheck test cov check demo clean

help: ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-10s %s\n", $$1, $$2}'

install: ## Install deps + git hooks
	uv sync --all-groups
	uv run pre-commit install

fmt: ## Format and autofix
	uv run ruff format .
	uv run ruff check --fix .

lint: ## Lint (no changes)
	uv run ruff format --check .
	uv run ruff check .

typecheck: ## mypy --strict
	uv run mypy

test: ## Offline unit tests
	uv run pytest

cov: ## Tests with coverage
	uv run pytest --cov --cov-report=term-missing

check: lint typecheck test ## Everything CI runs

demo: ## Ingest AAPL + MSFT latest 10-K and run a query (needs VERITAS_SEC_USER_AGENT)
	uv run veritas ingest AAPL MSFT
	uv run veritas search "How much did cloud revenue grow and why?" --ticker MSFT --item 7 --top-k 3

clean: ## Remove caches (keeps ./data)
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
