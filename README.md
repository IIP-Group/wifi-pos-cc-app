# Wi-Fi-based Positioning: A Channel Charting App

This repository contains the channel charting (CC) pipeline of the paper *Wi-Fi-Based Positioning: A Channel Charting App* [1]: semi-supervised training of a positioning function from uplink Wi-Fi CSI and anchor visits logged by scanning QR codes, together with the evaluation, baseline, ablation, and hyperparameter-optimization code. The CC triplet loss implementation in this pipeline is based on the tutorial in https://dichasus.inue.uni-stuttgart.de/tutorials/tutorial/channelcharting/.

## Files

| File | Content | Paper |
|---|---|---|
| `feature_engineering.py` | CSI features: \|H\| stacked into a vector and l2-normalized | Sec. III-A |
| `create_dataset.py` | Train/validation/test splits (evaluation runs A and B), timestamp triplets, velocity-loss neighbors (+p), anchor-vicinity sets | Sec. III-B, IV-B |
| `helper.py` | Dataset loading, in-between anchor-area circles (center c_n, radius r_n), results I/O | Sec. III-B |
| `NN_model.py` | MLP positioning function and the four training losses (triplet, velocity limit, anchor-vicinity MSE, in-between anchor-area) | Sec. III-B, III-C |
| `main.py` | Training entry point; defaults are the tuned training parameters | Table "Training parameters" |
| `optuna_study.py` | Multi-objective hyperparameter optimization (validation p95 / mean / median error) | Sec. III-C |
| `offline_evaluation.py` | Mean, median, and 95th-percentile positioning error; channel chart plots | Sec. IV-B, IV-C |
| `fit_affine_transform.py` | Affine alignment of the triplet-only baseline to real-world coordinates | Sec. IV-E |
| `cc_to_map_overlay.py` | Position estimates overlaid on the floor plan | Sec. IV-C, IV-E (map overlays) |
| `make_wifi_dataset.py` | Builds the `.npz` dataset from the raw CSI and the QR scan log: 50 ms windows as samples, anchor-vicinity labels with T^a = 1 s | Sec. II, III-B, IV-A |
| `qr_code_anchor_app/` | QR code anchor logger that produces the anchor visits log (see its README) | Sec. II-B |

## Data

All scripts read their inputs from a data directory `<data_path>` with the following layout:

```
<data_path>/
├── caez-wifi-hallway-proximity-labels.npz
└── caez-wifi-hallway-proximity-labels-config/
    ├── caez-wifi-hallway-proximity-labels.json         # all 42 anchor locations
    ├── caez-wifi-hallway-proximity-labels-<n>anc.json  # n = 30/20/15/10/5 anchor subsets for the ablation (Sec. IV-D)
    ├── hallway_map_clean.png                           # floor plan
    └── hallway_map_calibration.json                    # floor plan pixel <-> meter calibration points
```

The above filenames belong to the measured dataset introduced in the paper. The data itself can be obtained from the [CAEZ website](https://caez.ee.ethz.ch), where the dataset is named **CAEZ-WIFI-HALLWAY-PROX** and the `.npz` file is listed under "Preprocessed CSI Features".

The CSI data was recorded with our software-defined, distributed Wi-Fi CSI sniffer testbed [2], whose source code is available at [IIP-Group/wifi_csi_sniffer](https://github.com/IIP-Group/wifi_csi_sniffer).

The `.npz` file can also be rebuilt from the raw data published there, i.e., the uplink CSI per AP (`ap<b>/take1.h5`) and the QR scan log (`*_qr_scans.csv`):

```bash
python make_wifi_dataset.py <raw_measurement_folder> --output <data_path>/caez-wifi-hallway-proximity-labels.npz
```

Rebuilding requires about 17 GB of RAM and takes a few minutes.

## Usage

Set `data_path` in `main.py` (or pass `--data-path`) to `<data_path>`. All other scripts take it as a required argument.

Train and evaluate a single run:

```bash
python main.py --eval-mode test_first10          # evaluation run A; test_subSamp for run B
python offline_evaluation.py --payload results/<run>/offline_eval_payload.pkl
python cc_to_map_overlay.py --payload results/<run>/offline_eval_payload.pkl \
    --positions cc_pos_test_first10 --data-path <data_path>
```

Reproduce the experiments of the paper (additional arguments are forwarded to `main.py`):

```bash
./run_evaluation_runs.sh <data_path>             # evaluation runs A and B
./run_baselines.sh <data_path>                   # triplet-only and triplet + anchor-vicinity MSE baselines
./run_anchor_ablation.sh <data_path>             # ablation over the number of anchor locations
python optuna_study.py --data-path <data_path>   # hyperparameter optimization
```

Training parameters can be overridden via command-line flags (e.g., `--epochs`, `--triplets`, `--batch_size`, `--Tc`, `--p`, `--triplet-margin`, `--loss-weight-triplet`, `--loss-weight-anc-mse`, `--no-speed-constraint-inst`, `--no-inbetween-anchor-area-constraint`); see `python main.py --help`.

## Citation

If you use our code, or parts of it, you must cite the following reference:

```bibtex
@misc{zumegen2026wifi,
  author        = {Zumegen, Frederik and {\"O}zdemir, Fatih and Tirkkonen, Olav and Studer, Christoph},
  title         = {{Wi-Fi}-Based Positioning: A Channel Charting App},
  year          = {2026},
  month         = {12},
  journal       = {arXiv:2612.03925}
}
```

If you use our CAEZ-WIFI datasets, or parts of them, you must cite the following reference:

```bibtex
@inproceedings{zumegen2024software,
  author    = {Zumegen, Frederik and Studer, Christoph},
  title     = {A Software-Defined and Distributed {Wi-Fi} Channel-State Information Acquisition Testbed},
  booktitle = {Proc. Asilomar Conf. Signals, Syst., Comput.},
  month     = oct,
  year      = {2024}
}
```

## References

[1] F. Zumegen, F. Özdemir, O. Tirkkonen, and C. Studer, "Wi-Fi-Based Positioning: A Channel Charting App," [arXiv:2612.03925](http://arxiv.org/abs/2612.03925), Dec. 2026.

[2] F. Zumegen and C. Studer, "A Software-Defined and Distributed Wi-Fi Channel-State Information Acquisition Testbed," Proc. Asilomar Conf. Signals, Syst., Comput., Oct. 2024. Source code: [IIP-Group/wifi_csi_sniffer](https://github.com/IIP-Group/wifi_csi_sniffer).
