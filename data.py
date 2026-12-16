"""Subject-wise splits and lazy access to per-participant EEG windows."""

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset

if __package__:
    from .folds import PAPER_FOLDS, WINDOW_DIGESTS
    from .geometry import LAYOUTS
else:
    from folds import PAPER_FOLDS, WINDOW_DIGESTS
    from geometry import LAYOUTS


@dataclass(frozen=True)
class Subject:
    path: Path
    label: int
    ids: tuple[int, ...]


def read_subject(path: Path, dataset: str, *, rate: int = 128) -> Subject:
    layout = LAYOUTS[dataset]
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    expected = (layout.n_channels, 4 * rate)
    if x.dtype != np.float32 or x.ndim != 3 or x.shape[1:] != expected:
        raise ValueError(f"{path.name}: expected float32 [windows, {expected[0]}, {expected[1]}]")
    if meta.get("sfreq") != rate:
        raise ValueError(f"{path.name}: expected sfreq {rate}")
    if tuple(meta.get("ch_names", layout.ch_names)) != layout.ch_names:
        raise ValueError(f"{path.name}: unexpected channel order")
    ids = tuple(meta["kept_original_window_ids"])
    if not ids or len(ids) != len(x) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError(f"{path.name}: invalid or missing original window indices")
    if any(b <= a for a, b in zip(ids, ids[1:])):
        raise ValueError(f"{path.name}: window indices must be strictly increasing")

    # Also accept labeled exports created before the numeric file convention.
    prefixes = {"HC": 0, "MDD": 1} if dataset == "modma" else {"CTRL": 0, "DEP": 1}
    inferred = prefixes.get(path.stem.split("_")[0])
    label = meta.get("label", inferred)
    if type(label) is not int or label not in (0, 1):
        raise ValueError(f"{path.name}: label must be 0 or 1")
    if inferred is not None and inferred != label:
        raise ValueError(f"{path.name}: conflicting label and filename prefix")
    return Subject(path, label, ids)


def validation_rows(ids):
    """Choose the larger parity group on the original 2-second grid, ties even."""
    odd = sum(i % 2 for i in ids)
    parity = int(2 * odd > len(ids))
    return [row for row, original in enumerate(ids) if original % 2 == parity]


def assign_folds(subjects, dataset: str, split: str, seed: int):
    if split == "paper":
        payload = [(s.label, s.ids) for s in subjects]
        digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
        if len(subjects) != len(PAPER_FOLDS[dataset]) or digest != WINDOW_DIGESTS[dataset]:
            raise ValueError(
                "Cohort, order, labels or retained windows differ from the paper. "
                "Check preprocessing, or explicitly use --split stratified for a new experiment."
            )
        return PAPER_FOLDS[dataset]
    if split != "stratified":
        raise ValueError("Expected 'paper' or 'stratified'")
    labels = [s.label for s in subjects]
    if min(labels.count(0), labels.count(1)) < 5:
        raise ValueError("Five-fold stratification requires at least five subjects per class")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = np.zeros(len(subjects), dtype=int)
    for fold, (_, held_out) in enumerate(splitter.split(np.zeros(len(labels)), labels), 1):
        folds[held_out] = fold
    return tuple(folds.tolist())


class EEGWindows(Dataset):
    """Index windows by subject and row. Each worker caches at most eight mappings."""

    def __init__(self, directory: Path, dataset: str, split="paper", seed=2026):
        paths = sorted(directory.glob("*.npy"), key=lambda p: p.stem)
        if not paths:
            raise FileNotFoundError(f"No .npy recordings in {directory}")
        self.subjects = [read_subject(p, dataset) for p in paths]
        self.folds = assign_folds(self.subjects, dataset, split, seed)
        self.index = [
            (sid, row) for sid, s in enumerate(self.subjects) for row in range(len(s.ids))
        ]
        self._cache = OrderedDict()

    def split_indices(self, fold):
        if fold not in range(1, 6):
            raise ValueError("Expected fold 1 through 5")
        train, val = [], []
        offset = 0
        for s, held_out in zip(self.subjects, self.folds, strict=True):
            if held_out == fold:
                val.extend(offset + row for row in validation_rows(s.ids))
            else:
                train.extend(range(offset, offset + len(s.ids)))
            offset += len(s.ids)
        return train, val

    def __len__(self):
        return len(self.index)

    def __getstate__(self):
        # Avoid pickling open memory maps when DataLoader spawns workers.
        return {**self.__dict__, "_cache": OrderedDict()}

    def __getitem__(self, i):
        sid, row = self.index[i]
        subject = self.subjects[sid]
        if sid not in self._cache:
            if len(self._cache) >= 8:
                self._cache.popitem(last=False)
            self._cache[sid] = np.load(subject.path, mmap_mode="c", allow_pickle=False)
        self._cache.move_to_end(sid)
        x = torch.from_numpy(self._cache[sid][row])
        return x, subject.label, sid
