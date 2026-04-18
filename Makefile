.PHONY: help up down logs ingest test lint fmt clean install

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## Install runtime + dev deps
	pip install -r requirements.txt -r requirements-dev.txt
	pip install -e .

up:  ## Start Postgres + API via docker compose
	docker compose up -d --build

down:  ## Stop services (keeps data)
	docker compose down

logs:  ## Tail API logs
	docker compose logs -f api

ingest:  ## Fetch 200 recent cs.LG papers
	python scripts/ingest.py --query "cat:cs.LG" --max 200

test:  ## Run tests
	pytest -v

lint:  ## Lint with ruff
	ruff check src tests

fmt:  ## Format with ruff
	ruff format src tests

clean:  ## Remove containers + volumes (DELETES DATA)
	docker compose down -v
