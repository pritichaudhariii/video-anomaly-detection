.PHONY: install test train report up

install:
	pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[agent,qdrant,api,dev]"

test:
	pytest -q

train:
	python -m vad.train --data data/UCF-Crime --epochs 15 --out runs/r3d18

report:
	vad report $(VIDEO) --checkpoint runs/r3d18/best.pt

up:
	docker compose up --build
