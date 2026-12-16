"""Audit data, train all five folds or recompute metrics from saved predictions."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

if __package__:
    from .data import EEGWindows
    from .geometry import LAYOUTS
    from .metrics import NOTICE, aggregate, classification_metrics, selection_score
    from .model import VARIANTS, BandDyGraph
else:
    from data import EEGWindows
    from geometry import LAYOUTS
    from metrics import NOTICE, aggregate, classification_metrics, selection_score
    from model import VARIANTS, BandDyGraph


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def audit(data):
    print("fold  train subjects  validation subjects  train windows  validation windows")
    for fold in range(1, 6):
        train, val = data.split_indices(fold)
        a = {data.index[i][0] for i in train}
        b = {data.index[i][0] for i in val}
        if not a or not b or a & b or len(a | b) != len(data.subjects):
            raise ValueError(f"Invalid subject partition in fold {fold}")
        print(f"{fold:4}  {len(a):14}  {len(b):19}  {len(train):13}  {len(val):18}")


def train_epoch(model, loader, device, optimizer, scaler):
    model.train()
    loss_sum = 0.0
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled(), dtype=torch.float16):
            loss = F.cross_entropy(model(x)["logits"], y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item() * x.shape[0]
    return loss_sum / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    logits, labels, subjects = [], [], []
    for x, y, sid in loader:
        with torch.autocast(device.type, enabled=amp, dtype=torch.float16):
            scores = model(x.to(device, non_blocking=True))["logits"]
        logits.append(scores.float().cpu().numpy())
        labels.append(y.numpy())
        subjects.append(sid.numpy())
    return {
        "logits": np.concatenate(logits),
        "labels": np.concatenate(labels),
        "subjects": np.concatenate(subjects),
    }


def train_fold(data, args, device, fold):
    folder = args.output / f"fold_{fold}"
    folder.mkdir()
    train, val = data.split_indices(fold)
    options = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers else None,
    )
    train_loader = DataLoader(Subset(data, train), shuffle=True, **options)
    val_loader = DataLoader(Subset(data, val), shuffle=False, **options)
    model = BandDyGraph(args.dataset, variant=args.variant, k=args.k).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.amp)

    best_score = -np.inf
    with (folder / "history.jsonl").open("w", encoding="utf-8") as history:
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, train_loader, device, optimizer, scaler)
            predictions = predict(model, val_loader, device, scaler.is_enabled())
            metrics = classification_metrics(**predictions)
            score = selection_score(metrics)
            row = dict(epoch=epoch, loss=loss, score=score, **metrics)
            history.write(json.dumps(row, allow_nan=False) + "\n")
            history.flush()
            if score > best_score:  # Keep the first epoch in a tie.
                best_score = score
                torch.save(model.state_dict(), folder / "best.pt")
                np.savez(folder / "predictions.npz", **predictions)
                write_json(folder / "best.json", row)
            print(
                f"fold {fold} | epoch {epoch}/{args.epochs} | loss {loss:.5f} | "
                f"score {score:.5f} | best {best_score:.5f}",
                flush=True,
            )
    (folder / "complete").touch()


def report(output):
    rows, seen = [], set()
    for fold in range(1, 6):
        folder = output / f"fold_{fold}"
        if not (folder / "complete").is_file():
            raise ValueError(f"Missing or incomplete fold {fold}")
        with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
            metrics = classification_metrics(**saved)
            subjects = set(saved["subjects"].tolist())
        if seen & subjects:
            raise ValueError("A subject appears in multiple validation folds")
        seen.update(subjects)
        best = json.loads((folder / "best.json").read_text(encoding="utf-8"))
        if any(not np.isclose(v, best[k], rtol=0, atol=1e-12) for k, v in metrics.items()):
            raise ValueError(f"Predictions and selected metrics disagree in fold {fold}")
        rows.append(dict(fold=fold, epoch=best["epoch"], **metrics))

    result = {"notice": NOTICE, "folds": rows, "summary": aggregate(rows)}
    write_json(output / "report.json", result)
    print(NOTICE)
    for key, values in result["summary"].items():
        print(f"{key:15} {100 * values['mean']:.2f} +/- {100 * values['std']:.2f} %")
    return result


def train(data, args):
    device = torch.device(args.device)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Choose cpu or cuda")
    if min(args.epochs, args.batch_size, args.lr) <= 0 or min(args.workers, args.weight_decay) < 0:
        raise ValueError("Invalid training parameters")
    if not 1 <= args.k < LAYOUTS[args.dataset].n_channels or (args.variant == "E4" and args.k != 6):
        raise ValueError("Invalid k for this layout or variant")
    # One random stream across the entire experiment, including model initialization.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    args.output.mkdir(parents=True, exist_ok=False)
    config = {k: v for k, v in vars(args).items() if k not in {"output", "data", "action"}}
    config.update(
        amp=args.amp and device.type == "cuda",
        torch_version=str(torch.__version__),
        folds=data.folds,
        notice=NOTICE,
    )
    write_json(args.output / "config.json", config)
    print(NOTICE, flush=True)
    for fold in range(1, 6):
        train_fold(data, args, device, fold)
    report(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("audit", help="Check subject splits without training")
    fit = actions.add_parser("train", help="Train and report all five folds")
    summary = actions.add_parser("report", help="Recompute metrics without training")
    for command in (check, fit):
        command.add_argument("--dataset", choices=LAYOUTS, required=True)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--split", choices=("paper", "stratified"), default="paper")
        command.add_argument("--seed", type=int, default=2026)
    for command in (fit, summary):
        command.add_argument("--output", type=Path, required=True)
    fit.add_argument("--variant", choices=VARIANTS, default="E0")
    fit.add_argument("--k", type=int, default=6, help="Initial local neighbor count")
    fit.add_argument("--epochs", type=int, default=300)
    fit.add_argument("--batch-size", type=int, default=128)
    fit.add_argument("--lr", type=float, default=0.001)
    fit.add_argument("--weight-decay", type=float, default=0.0001)
    fit.add_argument("--workers", type=int, default=2)
    fit.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    fit.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if args.action == "report":
        report(args.output)
        return
    data = EEGWindows(args.data, args.dataset, args.split, args.seed)
    audit(data)
    if args.action == "train":
        train(data, args)


if __name__ == "__main__":
    main()
