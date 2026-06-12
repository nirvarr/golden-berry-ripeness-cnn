.PHONY: env install scrape dedupe label split train-mobilenet train-resnet train-custom evaluate figures app test clean

# One-shot conda env setup
env:
	conda env create -f environment.yml

install:
	pip install -e ".[dev]"

# --- Data pipeline ---
scrape:
	python -m golden_berry.data.scrape --out data/raw --per-query 200

dedupe:
	python -m golden_berry.data.deduplicate --src data/raw

label:
	python -m golden_berry.data.label --src data/raw --out data/processed

split:
	python -m golden_berry.data.split --src data/processed

# --- Training ---
train-mobilenet:
	python -m golden_berry.models.train --config configs/mobilenet.yaml

train-resnet:
	python -m golden_berry.models.train --config configs/resnet.yaml

train-custom:
	python -m golden_berry.models.train --config configs/custom_cnn.yaml

# --- Evaluation ---
# usage: make evaluate CONFIG=configs/mobilenet.yaml WEIGHTS=models/mobilenet_v2_best.pt
evaluate:
	python -m golden_berry.models.evaluate --config $(CONFIG) --weights $(WEIGHTS)

# --- Reporting ---
figures:
	python scripts/generate_figures.py

# --- Web app ---
app:
	streamlit run app.py

test:
	pytest tests/

clean:
	rm -rf models/*.pt reports/figures/*.png
