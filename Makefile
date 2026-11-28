.PHONY: download features train serve test
download:
	python -m src.download
features:
	docker compose up -d --wait postgres
	python -m src.features --postgres
train:
	python -m src.models
serve:
	docker compose up --build -d
test:
	python -m pytest -q
