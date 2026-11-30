# Surgical Gesture Recognition on JIGSAWS (LSTM, Multi-Head Attention & Hybrid Sequence Models)

Modular Python implementation for Leave-One-User-Out (LOUO) surgical gesture recognition on the JIGSAWS Suturing kinematic dataset (10 gestures: `G1`–`G6`, `G8`–`G11`; 8 subjects: `B`–`I`).

## Repository Structure

```text
.
├── config.py                     # Gesture labels, LOUO users, defaults, class weights, feature groups
├── data/
│   ├── dataset.py                # Pickle loader, LOUO splitting, per-trial z-score normalization
│   └── windowing.py              # Causal padded sliding windows, delay alignment, feature-group masking
├── models/
│   ├── lstm.py                   # Stacked LSTM & Multi-Head Attention LSTM variants (lstm, lstm_mha_middle, lstm_mha_late)
│   └── hybrids.py                # Confidence-gated LSTM+CRF fusion & LSTM+HMM Viterbi decoding
├── evaluation/
│   ├── metrics.py                # LOUO accuracy/F1, confusion matrix, transition matrix & transition filter
│   └── plots.py                  # Training curves, gesture timelines + confidence, matrices, ablation heatmaps
├── scripts/
│   ├── train.py                  # Train single-user or full LOUO models (14 or 21 features, optional feature masking)
│   ├── evaluate_louo.py          # Evaluate saved LOUO models & generate confusion/transition plots
│   ├── grid_search.py            # Window size x label delay LOUO ablation study & heatmaps
│   └── run_hybrids.py            # Run LSTM+CRF or LSTM+HMM post-processing on a saved LSTM model
├── requirements.txt
└── .gitignore
```

## Installation

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

## Dataset Format (`.pkl` Structure)

The preprocessed JIGSAWS Suturing `.pkl` files are not included in this repository (obtain the raw kinematic data from the [JIGSAWS dataset](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/)). All scripts expect a pickled Python `dict` with the following keys:

| Key | Type | Required by Code | Description |
| :--- | :--- | :---: | :--- |
| `all_users` | `list[str]` | Yes | Subject IDs for LOUO splits: `['B', 'C', 'D', 'E', 'F', 'G', 'H', 'I']` |
| `user_to_trial_names` | `dict[str, list[str]]` | Yes | Maps each user ID to their trial names (39 trials total in JIGSAWS Suturing) |
| `all_data` | `dict[str, np.ndarray]` | Yes | Maps each trial name to a 2D array of shape `(T, num_features + 1)`, where the last column is the integer gesture label (`0`–`9`) |
| `col_names` | `list[str]` | Optional | Feature column names ending with `'label'` |
| `dataset_name` | `str` | Optional | Dataset identifier (metadata) |
| `classes` | `list[str]` | Optional | Gesture names in index order `0`–`9` |
| `num_classes` | `int` | Optional | Number of gesture classes (`10`) |
| `all_trial_names` | `list[str]` | Optional | Flat list of all trial names |

### Label Mapping (`label` column)

| Index | `0` | `1` | `2` | `3` | `4` | `5` | `6` | `7` | `8` | `9` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gesture** | `G1` | `G2` | `G3` | `G4` | `G5` | `G6` | `G8` | `G9` | `G10` | `G11` |

### Supported Feature Layouts

The training scripts infer `num_features = seq.shape[1] - 1` automatically and support both dataset variants used in the thesis:

1. **14-Feature Dataset (5 Hz, 21,543 frames across 39 trials)** — array shape `(T, 15)`:
   - Columns `0–6` (Left arm): `pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, gripper`
   - Columns `7–13` (Right arm): `pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, gripper`
   - Column `14`: `label` (`0`–`9`)

2. **21-Feature Dataset (10 Hz, 43,067 frames across 39 trials)** — array shape `(T, 22)`:
   - Columns `0–9` (Left arm): `pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, l_vel_a, l_vel_b, l_vel_c, gripper`
   - Columns `10–19` (Right arm): `pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, l_vel_a, l_vel_b, l_vel_c, gripper`
   - Column `20`: `gripper_state`
   - Column `21`: `label` (`0`–`9`)

### Minimal Example

```python
import pickle
import numpy as np

dataset = {
    "dataset_name": "JIGSAWS_Suturing_10Hz",
    "classes": ["G1", "G2", "G3", "G4", "G5", "G6", "G8", "G9", "G10", "G11"],
    "num_classes": 10,
    "col_names": [
        "pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z", "l_vel_a", "l_vel_b", "l_vel_c", "gripper",
        "pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z", "l_vel_a", "l_vel_b", "l_vel_c", "gripper",
        "gripper_state", "label",
    ],
    "all_users": ["B", "C", "D", "E", "F", "G", "H", "I"],
    "user_to_trial_names": {
        "B": ["Suturing_B001", "Suturing_B002", ...],
        # ...
    },
    "all_trial_names": ["Suturing_B001", "Suturing_B002", ...],
    "all_data": {
        "Suturing_B001": np.zeros((1000, 22), dtype=np.float32),  # last col = int label in [0..9]
        # ...
    },
}

with open("jigsaws_21features_10Hz.pkl", "wb") as f:
    pickle.dump(dataset, f)
```

## Usage

Run all commands from the repository root using `python -m scripts.<script>`.

### 1. Train LSTM or Multi-Head Attention LSTM (LOUO)

```bash
# Baseline 2-layer LSTM (automatically detects 14 or 21 features from the pickle)
python -m scripts.train \
    --data-pkl /path/to/standarized_corrected_21features_10Hz.pkl \
    --arch lstm \
    --window-size 128 \
    --delay 10 \
    --output-dir outputs/lstm_21f \
    --save-plots

# Multi-Head Attention LSTM (middle or late fusion)
python -m scripts.train \
    --data-pkl /path/to/standarized_corrected_21features_10Hz.pkl \
    --arch lstm_mha_middle \
    --window-size 128 \
    --delay 10 \
    --padding pre \
    --output-dir outputs/lstm_mha_middle

# Feature-contribution ablation (zero-mask position features)
python -m scripts.train \
    --data-pkl /path/to/standarized_corrected_21features_10Hz.pkl \
    --arch lstm \
    --mask-groups pos \
    --output-dir outputs/ablation_no_pos
```

### 2. Evaluate Saved LOUO Models & Generate Matrices

```bash
python -m scripts.evaluate_louo \
    --data-pkl /path/to/standarized_corrected_21features_10Hz.pkl \
    --model-template "outputs/lstm_21f/{user}_user_out_lstm_ws128_d10.keras" \
    --window-size 128 \
    --delay 10 \
    --output-dir outputs/evaluation \
    --apply-transition-filter \
    --save-trial-plots
```

### 3. Window Size × Delay Grid Search Ablation

```bash
python -m scripts.grid_search \
    --data-pkl /path/to/standarized_corrected_21features_10Hz.pkl \
    --arch lstm \
    --window-sizes 32 64 128 256 512 \
    --delays 0 2 5 10 15 \
    --output-dir outputs/ablation
```

### 4. Hybrid Sequence Post-Processing (LSTM+CRF & LSTM+HMM)

```bash
# Confidence-gated LSTM + CRF fusion
python -m scripts.run_hybrids \
    --data-pkl /path/to/standarized_corrected_21features_10Hz.pkl \
    --lstm-model outputs/lstm_21f/B_user_out_lstm_ws128_d10.keras \
    --user B \
    --mode crf \
    --crf-threshold 0.75 \
    --save-plots

# LSTM + GaussianHMM Viterbi decoding
python -m scripts.run_hybrids \
    --data-pkl /path/to/standarized_corrected_21features_10Hz.pkl \
    --lstm-model outputs/lstm_21f/B_user_out_lstm_ws128_d10.keras \
    --user B \
    --mode hmm
```
