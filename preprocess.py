"""Convert local MODMA and P-ADIC MATLAB recordings into 128 Hz windows."""

import argparse
import json
from pathlib import Path

import h5py
import mne
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

if __package__:
    from .data import read_subject
    from .geometry import LAYOUTS
else:
    from data import read_subject
    from geometry import LAYOUTS


def modma_recordings(folder):
    """Read the 129-row resting export, excluding its final reference channel."""
    paths = sorted(folder.glob("*.mat"), key=lambda p: p.stem)
    if not paths:
        raise FileNotFoundError(f"No MODMA .mat files found in {folder}")
    for path in paths:
        prefix = path.stem.split("_")[0]
        if prefix not in {"HC", "MDD"}:
            raise ValueError("Prefix each MODMA filename with HC_ or MDD_ using the cohort labels")
        arrays = [
            v for v in loadmat(path).values()
            if isinstance(v, np.ndarray) and v.ndim == 2 and 129 in v.shape and max(v.shape) >= 1000
        ]
        if len(arrays) != 1:
            raise ValueError(f"Expected a single 129-channel data matrix in {path.name}")
        x = arrays[0]
        yield int(prefix == "MDD"), (x if x.shape[0] == 129 else x.T)[:128]


def padic_recordings(folder):
    """Stream the G field of the control and depression groups in MATLAB order."""
    for label, name in enumerate(("controls", "dep")):
        with h5py.File(folder / f"{name}_c1_new.mat", "r") as mat:
            refs = mat[f"{name}_r/G"][()]
            for ref in refs.ravel():
                matrix = mat[ref]
                # The control recordings are wrapped in one extra MATLAB cell.
                if h5py.check_dtype(ref=matrix.dtype) is not None:
                    matrix = mat[matrix[()].item()]
                if matrix.ndim != 2 or matrix.shape[1] != 19:
                    raise ValueError(f"Expected time by 19 channels, got {matrix.shape}")
                yield label, matrix[()].T


def robust_z(values):
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    return 0.6745 * (values - median) / (mad + 1e-12)


def clean_recording(x, dataset):
    """Filter and re-reference one recording. Return a 250 Hz signal in volts."""
    layout = LAYOUTS[dataset]
    rate, low = (250, 0.5) if dataset == "modma" else (500, 1.0)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != layout.n_channels or x.shape[1] < 4 * rate:
        raise ValueError("Check the recording duration and channel order")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite input samples")
    # Unit convention of the two MATLAB exports: convert microvolts to volts.
    if np.max(np.abs(x)) > 1.0:
        x = x * 1e-6
    info = mne.create_info(list(layout.ch_names), rate, ch_types="eeg")
    raw = mne.io.RawArray(x, info, verbose=False)
    raw.set_montage(layout.make_montage(), match_case=False)
    if rate != 250:
        raw.resample(250, npad="auto", verbose=False)
    raw.filter(low, 45.0, fir_design="firwin", verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)

    uv = raw.get_data() * 1e6
    std = uv.std(axis=1)
    power = (uv ** 2).mean(axis=1) + 1e-12
    kurtosis = (uv ** 4).mean(axis=1) / power ** 2
    bad = (std < 0.05) | (np.abs(robust_z(std)) > 8) | (np.abs(robust_z(kurtosis)) > 8)
    if bad.any():
        raw.info["bads"] = [name for name, flag in zip(raw.ch_names, bad) if flag]
        raw.interpolate_bads(reset_bads=True, verbose=False)
    return raw.get_data()


def make_windows(signal):
    """Reject artifacts before scaling. Keep original indices for validation."""
    windows, ids = [], []
    for i, start in enumerate(range(0, signal.shape[1] - 999, 500)):
        x = signal[:, start:start + 1000]
        if (np.ptp(x, axis=1) > 400e-6).mean() > 0.2:
            continue
        normalized = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-12)
        windows.append(normalized.astype(np.float32))
        ids.append(i)
    if not windows:
        raise ValueError("No usable windows. Check input units and recording quality.")
    return resample_windows(np.stack(windows)), ids


def resample_windows(windows):
    """Convert independently standardized 250 Hz windows, preserving their order."""
    if windows.ndim != 3 or windows.shape[-1] != 1000 or windows.dtype != np.float32:
        raise ValueError("Expected float32 [windows, electrodes, 1000]")
    resampled = resample_poly(
        windows, 64, 125, axis=-1, window=("kaiser", 8.6), padtype="antireflect"
    )
    if not np.isfinite(resampled).all():
        raise ValueError("Non-finite windows after resampling")
    return resampled.astype(np.float32, copy=False)


def prepared_subjects(dataset, source, from_250hz):
    if from_250hz:
        paths = sorted(source.glob("*.npy"), key=lambda p: p.stem)
        if not paths:
            raise FileNotFoundError(f"No 250 Hz windows in {source}")
        for path in paths:
            subject = read_subject(path, dataset, rate=250)
            data = np.load(path, mmap_mode="r", allow_pickle=False)
            yield subject.label, resample_windows(data), subject.ids
        return
    records = modma_recordings(source) if dataset == "modma" else padic_recordings(source)
    for label, x in records:
        windows, ids = make_windows(clean_recording(x, dataset))
        yield label, windows, ids


def prepare(dataset: str, source: Path, destination: Path, *, from_250hz=False):
    if not source.is_dir():
        raise FileNotFoundError(source)
    destination.mkdir(parents=True, exist_ok=False)
    subjects = prepared_subjects(dataset, source, from_250hz)
    for i, (label, windows, ids) in enumerate(subjects, start=1):
        # Preserve ordering without copying filenames or demographic metadata.
        stem = destination / f"s{i:04d}"
        np.save(stem.with_suffix(".npy"), windows, allow_pickle=False)
        metadata = {
            "label": label,
            "sfreq": 128,
            "ch_names": LAYOUTS[dataset].ch_names,
            "kept_original_window_ids": ids,
        }
        stem.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
        print(f"{stem.name}: {len(ids)} windows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=LAYOUTS, required=True)
    parser.add_argument("--source", type=Path, required=True, help="MATLAB or window directory")
    parser.add_argument("--output", type=Path, required=True, help="New window directory")
    parser.add_argument(
        "--from-250hz", action="store_true", help="Read cleaned, standardized 250 Hz windows"
    )
    args = parser.parse_args()
    prepare(args.dataset, args.source, args.output, from_250hz=args.from_250hz)


if __name__ == "__main__":
    main()
