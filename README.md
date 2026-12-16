# BandDyGraph

**Band-specific dynamic sensor graphs for cross-subject depression recognition from resting-state electroencephalography**

BandDyGraph processes a four-second EEG window in five frequency bands. In each band, the electrode layout determines which sensors can exchange information. The waveform and node features determine the edge weights for that window. A second graph pools information across five scalp regions. A joint gate scales the band features before classification.

This repository contains the PyTorch model, MATLAB data readers, preprocessing, the five-fold training and evaluation protocol, and the four architecture controls in the paper. The code runs independently of the original experiment environment. No participant data, trained weights or external baseline implementations are included.

## Quick start

Use Python 3.10 or newer in a fresh environment. For GPU training, install the PyTorch build appropriate for your CUDA environment first. From the repository root, install the dependencies and check the command-line interface.

```bash
python -m pip install -e .
python run.py --help
```

Run the scripts directly from the repository root. Installing the project also makes the model available as `from banddygraph import BandDyGraph` in other projects.

The validation environment used Python 3.13.3, PyTorch 2.14.1, NumPy 2.5.4, SciPy 1.18.1, MNE 1.13.2, scikit-learn 1.9.1 and h5py 3.14.0.

To inspect a randomly initialized model without downloading recordings, run the following Python example from the repository root.

```python
import torch
from model import BandDyGraph

model = BandDyGraph("padic").eval()
x = torch.randn(2, 19, 512)  # Two windows from one subject
with torch.inference_mode():
    out = model(x, return_diagnostics=True)

print(out["logits"].shape)       # [2, 2]
print(out["band_gates"].shape)   # [2, 5]
print(out["graphs"].shape)       # [2, 5, 19, 19]
subject_logits = out["logits"].double().mean(0)
```

The input is a float32 tensor of shape `[windows, electrodes, 512]` sampled at 128 Hz. Logit 0 corresponds to the control group and logit 1 to major depressive disorder (MDD). Use `BandDyGraph("modma")` for the 128-electrode layout. Inspect `geometry.LAYOUTS[dataset].ch_names` for the required order.

## Data preparation

Obtain the data from the original providers under their access and use terms. Keep recordings, labels, predictions and checkpoints private. The ignored `data/` and `outputs/` directories are convenient local locations.

| Dataset | Required input | Layout used in this implementation |
| --- | --- | --- |
| [MODMA](https://doi.org/10.1038/s41597-022-01211-x) | Resting EEG at 250 Hz, one MATLAB file per participant | E1 through E128 in numerical order, excluding the final reference channel |
| [P-ADIC](https://doi.org/10.1371/journal.pone.0255529) · [Dryad data](https://doi.org/10.5061/dryad.8gtht76pw) | Control and depression groups at 500 Hz | 19 electrodes, with T3/T4/T5/T6 represented as T7/T8/P7/P8 |

- **MODMA** — Place the 129-channel matrix exports in `data/raw/modma/`. Prefix each original filename with `HC_` or `MDD_` according to the dataset labels. Keep the original participant code and order within each group. The reader sorts the resulting stems lexicographically.
- **P-ADIC** — Place `controls_c1_new.mat` and `dep_c1_new.mat` in `data/raw/padic/`. The reader follows the MATLAB order of the `G` field, controls first. It assumes the following channel order, which should be checked before using a different export.

```text
Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2
```

Generate the window caches once. Each output directory must be new.

```bash
python preprocess.py --dataset modma --source data/raw/modma --output data/modma
python preprocess.py --dataset padic --source data/raw/padic --output data/padic
python run.py audit --dataset modma --data data/modma
python run.py audit --dataset padic --data data/padic
```

The readers interpret amplitudes above 1 in absolute maximum as microvolts and otherwise assume volts. Preprocessing brings P-ADIC to 250 Hz, then filters MODMA at 0.5–45 Hz and P-ADIC at 1–45 Hz. It applies average referencing, interpolates bad channels and extracts four-second windows every two seconds. A window is discarded if more than 20% of channels exceed 400 µV peak to peak. Each channel is standardized within each retained window before polyphase resampling to 128 Hz.

### Window format and folds

One `.npy` file holds all windows from one subject. A matching `.json` file stores `label` (0 or 1), `sfreq` (128), `ch_names` in signal order, and `kept_original_window_ids` (strictly increasing zero-based indices on the original two-second grid). A gap in those indices preserves the timing of a discarded window. Never split one participant across files.

The default `--split paper` uses fold numbers indexed by subject order. A checksum covers the ordered labels and retained window indices. It catches many changes to the cohort and preprocessing but cannot verify participant identity or signal content. Preserve the documented order. For a different cohort, pass `--split stratified` to both `audit` and `train`. This generates a new five-fold subject split and requires at least five participants per class.

| Dataset | Subjects | Retained windows | Validation windows across five folds |
| --- | ---: | ---: | ---: |
| MODMA | 49 | 6,835 | 3,440 |
| P-ADIC | 124 | 67,223 | 33,642 |

### Reusing standardized 250 Hz windows

If you already have cleaned four-second windows, use the same file format with `sfreq` set to 250 and 1,000 samples per channel. The following commands replace the MATLAB preprocessing step. They apply only the final resampling operation.

```bash
python preprocess.py --dataset modma --from-250hz --source data/clean250/modma --output data/modma
python preprocess.py --dataset padic --from-250hz --source data/clean250/padic --output data/padic
```

In the validation environment, this conversion reproduced every archived 128 Hz window exactly. Starting from the original MATLAB recordings reproduced all retained window indices in both datasets. Some amplitudes differed from the archived inputs, particularly on interpolated channels. The largest absolute differences after standardization and resampling were 0.0762 on MODMA and 0.0470 on P-ADIC. Exact numerical reproduction from the raw exports is therefore not guaranteed.

## Training and evaluation

```bash
python run.py train --dataset modma --data data/modma --output outputs/modma/E0
python run.py train --dataset padic --data data/padic --output outputs/padic/E0
```

Each command trains all five folds and writes a report. Use a new output path for each experiment to prevent overwrites. The default device is CUDA when available. Use `--device cpu --workers 0` for a small CPU run. Run `python run.py train --help` for all options.

- **Training** uses all retained windows from four folds. It runs 300 epochs with unweighted cross-entropy, Adam, a learning rate of 0.001, weight decay of 0.0001 and a batch size of 128. The random seed is 2026, set once before the five folds. CUDA runs enable automatic mixed precision and TensorFloat-32 by default.
- **Validation** uses the remaining subjects. For each subject, the larger of the even and odd original window index groups is retained. Ties favor even indices. This prevents overlap within the validation sequence.
- **Epoch selection** keeps the first maximum of `0.4 × window accuracy + 0.6 × window macro-F1`. **The same validation fold is used for epoch selection and reporting.** Interpret the metrics as selection-conditioned validation results. An independent test estimate requires a separate selection set.
- **Subject predictions** use the class with the higher mean logit across a subject's validation windows. Accuracy and macro-F1 are computed separately at both levels. Reported means give equal weight to each fold. The population standard deviation uses a divisor of five.

Each run stores its configuration and fold assignments in `config.json`. Each fold contains `history.jsonl`, `best.pt`, `best.json` and `predictions.npz`. The latter contains raw logits, labels and local subject indices. To regenerate `report.json` from these predictions without training, run

```bash
python run.py report --output outputs/modma/E0
python run.py report --output outputs/padic/E0
```

### Reference results

Five-fold mean ± standard deviation in percent for the complete model. The report stores fractions and prints percentages. Hardware and library versions can affect training and epoch selection.

| Dataset | Window accuracy | Window macro-F1 | Subject accuracy | Subject macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| MODMA | 82.03 ± 8.81 | 81.55 ± 8.88 | 87.70 ± 12.53 | 87.12 ± 13.09 |
| P-ADIC | 79.26 ± 4.98 | 67.28 ± 6.71 | 86.45 ± 5.25 | 76.94 ± 9.90 |

### Ablations and neighborhood size

| `--variant` | Frequency input | Graph weights | Band gate | Reported on |
| --- | --- | --- | --- | --- |
| E0 (default) | Five bands | Window-specific | Learned | Both datasets |
| E1 | Broadband | Window-specific | None | Both datasets |
| E2 | Five bands | Static spatial prior | Learned | Both datasets |
| E3 | Broadband | Static spatial prior | None | MODMA |
| E4 | Five bands | No graph | Learned | MODMA |

The static variants share edge weights across windows while retaining adaptive feature pooling. The broadband variants use one 1–45 Hz branch. The five-band variants use delta (1–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz) and low gamma (30–45 Hz).

```bash
python run.py train --dataset modma --data data/modma --variant E1 --output outputs/modma/E1
python run.py train --dataset modma --data data/modma --variant E2 --output outputs/modma/E2
python run.py train --dataset modma --data data/modma --variant E3 --output outputs/modma/E3
python run.py train --dataset modma --data data/modma --variant E4 --output outputs/modma/E4
python run.py train --dataset padic --data data/padic --variant E1 --output outputs/padic/E1
python run.py train --dataset padic --data data/padic --variant E2 --output outputs/padic/E2
```

The initial local neighbor count `--k` defaults to 6. Candidate sets also include the electrode itself and the closest electrode in each other scalp region. The mask is then symmetrized. To reproduce the two additional MODMA settings, run

```bash
python run.py train --dataset modma --data data/modma --k 4 --output outputs/modma/E0_k4
python run.py train --dataset modma --data data/modma --k 8 --output outputs/modma/E0_k8
```

## Inspecting a trained model

Load a state dictionary into the same dataset layout, variant and neighborhood configuration used during training. The checkpoint includes the candidate mask, so the constructor alone cannot change the neighborhood of a saved model.

```python
import torch
from model import BandDyGraph

model = BandDyGraph("modma", variant="E0", k=6)
state = torch.load("outputs/modma/E0/fold_1/best.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()

@torch.inference_mode()
def explain(windows):
    # Supply the nonoverlapping float32 windows of one held-out subject.
    result = model(windows, return_diagnostics=True)
    terms = result["band_contributions"].mean(0)
    margin = result["logits"].mean(0)
    torch.testing.assert_close(terms.sum() + result["bias"], margin[1] - margin[0])
    return terms, result["bias"]
```

Gate weights describe how the model scales each band. Signed contributions include the linear classifier weights, so they can favor either class. Positive contributions favor MDD. Negative contributions favor controls. For long recordings, process windows in batches and average contributions over all windows, weighting batches by their size.

This research model has no established clinical diagnostic use. Learned graph weights describe interactions between sensors in the classifier and should not be interpreted as measured brain connectivity.
