# Golden Berry Ripeness Classification (CNN)

Binary classification of *Physalis peruviana* (golden berry) into **ripe** vs **unripe** using CNNs. WQD7025 Research Project.

## Setup

```bash
conda env create -f environment.yml
conda activate golden-berry
```

## Pipeline

```bash
make scrape      # download images from web search → data/raw/
make dedupe      # remove near-duplicates via perceptual hashing
make label       # interactive Tk GUI: r=ripe, u=unripe, s=skip, q=quit
make split       # 70/15/15 train/val/test stratified split
make train-mobilenet
make train-resnet
make train-custom
make evaluate CONFIG=configs/mobilenet.yaml WEIGHTS=models/mobilenet_v2_best.pt
```

## Project layout

```
golden-berry-cnn/
├── data/{raw,interim,processed,external}/   # gitignored
├── models/                                   # trained checkpoints (gitignored)
├── notebooks/                                # exploratory analysis
├── reports/figures/                          # plots, confusion matrices
├── configs/                                  # one YAML per model
├── src/golden_berry/
│   ├── data/        # scrape, dedupe, label, split, dataset
│   ├── features/    # augmentation pipelines
│   ├── models/      # architectures, train, evaluate
│   └── visualization/
└── tests/
```

## Models compared
- **MobileNetV2** — edge/real-time target
- **ResNet50** — strong baseline
- **Custom CNN** — 4-block sanity check
