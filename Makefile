# Shortcuts. On Windows without `make`, copy the command after the target name.
export PYTHONPATH := src:.
DATA ?= data/mvtec

.PHONY: help install sample train train-sample export quantize benchmark pipeline serve demo test lint format docker-build notebook

help:          ## list commands
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /\t/'

install:       ## install everything (training + dev)
	pip install -r requirements-dev.txt

sample:        ## synthetic MVTec-style images in data/synthetic (no download)
	python -c "from defect.data import make_synthetic_dataset; make_synthetic_dataset('data/synthetic', size=128)"

train:         ## fine-tune on MVTec AD in $(DATA) (GPU recommended)
	python -m defect.train --data $(DATA) --epochs 10 --mlflow

train-sample:  ## quick CPU run on the synthetic images (random init, no download)
	python -m defect.train --data data/synthetic --image-size 128 --epochs 3 --workers 0 --no-pretrained

export:        ## PyTorch -> ONNX, with an output check
	python -m defect.export_onnx

quantize:      ## ONNX FP32 -> INT8 (static, calibrated on training images)
	python -m defect.quantize

benchmark:     ## size, latency, throughput and accuracy of the 3 variants -> results/benchmark.md
	python -m defect.benchmark --threads 4

pipeline: export quantize benchmark   ## everything after training

serve:         ## API at http://localhost:8000/docs (serves models/model.int8.onnx)
	uvicorn app.main:app --reload --port 8000

demo:          ## Streamlit demo with Grad-CAM
	streamlit run app/streamlit_app.py

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check --fix .

docker-build:  ## serving image (ONNX Runtime only, no PyTorch)
	docker build -t defect-detection-api .

notebook:      ## regenerate notebooks/train_kaggle.ipynb
	python scripts/build_notebook.py
