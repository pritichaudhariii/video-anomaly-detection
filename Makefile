.PHONY: install test bench agent-eval train report up

install:
	pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[agent,qdrant,api,dev]"

test:
	pytest -q

bench:
	pip install -e ".[bench]"
	vad bench --arch r3d_18 r2plus1d_18 mc3_18 --batch 1 4 --clips 20 --onnx --md docs/benchmark.md

agent-eval:
	vad agent-eval --md docs/agent-eval.md

train:
	python -m vad.train --data data/UCF-Crime --epochs 15 --out runs/r3d18

report:
	vad report $(VIDEO) --checkpoint runs/r3d18/best.pt

up:
	docker compose up --build
