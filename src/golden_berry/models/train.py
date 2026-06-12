"""Training loop with early stopping and best-checkpoint saving."""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn, optim
from torch.utils.data import DataLoader

from golden_berry.data.dataset import CLASS_TO_IDX, GoldenBerryDataset
from golden_berry.device import select_device
from golden_berry.features.transforms import eval_transform, train_transform
from golden_berry.models.architectures import build_model


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _seed_worker(_worker_id: int) -> None:
    """Make each DataLoader worker's RNG deterministic given the global seed."""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def train(cfg: dict) -> None:
    seed = cfg.get("seed", 42)
    _seed_everything(seed)
    device = select_device()
    print(f"[train] device={device}  model={cfg['model']}")

    train_ds = GoldenBerryDataset(cfg["data_root"], "train", train_transform())
    val_ds = GoldenBerryDataset(cfg["data_root"], "val", eval_transform())
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            f"Empty split: train={len(train_ds)} val={len(val_ds)} "
            f"under data_root={cfg['data_root']!r}"
        )
    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg.get("num_workers", 2), pin_memory=True,
                              worker_init_fn=_seed_worker, generator=loader_gen)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg.get("num_workers", 2), pin_memory=True,
                            worker_init_fn=_seed_worker)

    model = build_model(cfg["model"], pretrained=cfg.get("pretrained", True)).to(device)

    if cfg.get("class_weights", "auto") == "auto":
        counts = Counter(lbl for _, lbl in train_ds.samples)
        n_classes = len(CLASS_TO_IDX)
        total = sum(counts.values())
        # Index over the full label space so a class missing from the train
        # split yields a defined (large) weight instead of mis-indexing.
        weights = torch.tensor(
            [total / (n_classes * counts[i]) if counts[i] else 0.0 for i in range(n_classes)],
            dtype=torch.float32, device=device,
        )
        print(f"[train] class counts={dict(counts)}  weights={[round(w, 3) for w in weights.tolist()]}")
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val = 0.0
    patience = cfg.get("early_stop_patience", 5)
    bad_epochs = 0

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
        train_loss = loss_sum / total
        train_acc = correct / total

        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                v_loss += criterion(out, y).item() * x.size(0)
                v_correct += (out.argmax(1) == y).sum().item()
                v_total += x.size(0)
        val_loss = v_loss / v_total
        val_acc = v_correct / v_total
        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        dt = time.perf_counter() - t0
        print(f"[epoch {epoch:>3}/{cfg['epochs']}] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}  ({dt:.1f}s)")

        if val_acc > best_val:
            best_val = val_acc
            bad_epochs = 0
            ckpt = out_dir / f"{cfg['model']}_best.pt"
            torch.save(model.state_dict(), ckpt)
            print(f"  ↳ saved {ckpt}")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[train] early stop at epoch {epoch} (no improvement for {patience} epochs)")
                break

    (out_dir / f"{cfg['model']}_history.json").write_text(json.dumps(history, indent=2))
    print(f"[train] best val_acc={best_val:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    train(cfg)


if __name__ == "__main__":
    main()
