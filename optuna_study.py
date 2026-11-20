# Author: Frederik Zumegen <fzumegen@iis.ee.ethz.ch>
"""Hyperparameter search with Optuna (Tc, batch_size, triplet margin M, velocity-loss step p, loss weights, inbetween-anchor-area epsilon).

Multi-objective study: Pareto-optimal over validation p95, mean, and median localization error
(best value per metric across epochs).
"""

import argparse
import os

import numpy as np
import optuna
import torch

from create_dataset import Data
from helper import get_config_path, load_features_and_assoc_center
from NN_model import TripletNetwork
from offline_evaluation import compute_localization_errors

# Align dataset / training defaults with main.py unless overridden on the CLI.
DATASET_NAME = "caez-wifi-hallway-proximity-labels.npz"
ANC_POS_FILE = "caez-wifi-hallway-proximity-labels.json"  # in the config directory next to the dataset
NUMBER_OF_ANC_POS = 42
TEST_SUBSAMP_FRACTION = 0.2
EVAL_MODE = "test_first10"
TRAINING_PARAMS = {
    "nr_of_triplets": int(300000),
    "epochs": 20,
    "learning_rate": 1e-3,
}
SPEED_CONSTRAINT_INST = True
INBETWEEN_ANCHOR_AREA_CONSTRAINT = True
PHYS_PLAUSIBLE_SPEED_M_S = 1.5

SEARCH_SPACE = {
    "Tc": (1.0, 3.0),
    "batch_size_choices": [128, 256, 512, 1024],
    "triplet_margin": (1.0, 3.0),
    "p": (5, 30),
    "inbetween_anchor_area_epsilon": (-0.5, 0.5),
    "loss_weight_triplet": (0.01, 10.0),
    "loss_weight_inst_speed": (0.01, 10.0),
    "loss_weight_anc_mse": (0.01, 10.0),
    "loss_weight_inbetween_anchor": (0.01, 10.0),
}

LOSS_WEIGHT_KEYS = (
    "loss_weight_triplet",
    "loss_weight_inst_speed",
    "loss_weight_anc_mse",
    "loss_weight_inbetween_anchor",
)


def _study_storage_url(storage_dir, study_name, storage_override=None):
    if storage_override is not None:
        return storage_override
    return f"sqlite:///{os.path.join(storage_dir, study_name)}.db"


def _set_best_epoch_user_attrs(trial, best_p95, best_mean, best_median):
    trial.set_user_attr("best_p95_m", best_p95)
    trial.set_user_attr("best_mean_m", best_mean)
    trial.set_user_attr("best_median_m", best_median)


def create_objective(
    device,
    feat_vec,
    timestamps,
    UE_pos,
    assoc_center,
    assoc_center_radius,
    training_params,
    anc_pos_path,
    number_of_anc_pos,
    test_subSamp_fraction,
    eval_mode,
    speed_constraint_inst,
    inbetween_anchor_area_constraint,
):
    def objective_fn(trial):
        tc_lo, tc_hi = SEARCH_SPACE["Tc"]
        m_lo, m_hi = SEARCH_SPACE["triplet_margin"]
        eps_lo, eps_hi = SEARCH_SPACE["inbetween_anchor_area_epsilon"]
        p_lo, p_hi = SEARCH_SPACE["p"]
        Tc = trial.suggest_float("Tc", tc_lo, tc_hi)
        batch_size = trial.suggest_categorical("batch_size", SEARCH_SPACE["batch_size_choices"])
        triplet_margin = trial.suggest_float("triplet_margin", m_lo, m_hi)
        p = trial.suggest_int("p", p_lo, p_hi)
        inbetween_anchor_area_epsilon = trial.suggest_float(
            "inbetween_anchor_area_epsilon", eps_lo, eps_hi
        )
        loss_weights = {
            key: trial.suggest_float(key, *SEARCH_SPACE[key], log=True)
            for key in LOSS_WEIGHT_KEYS
        }

        dataset = Data(
            feat_vec,
            timestamps,
            UE_pos,
            number_of_anc_pos,
            Tc=Tc,
            nr_of_triplets=training_params["nr_of_triplets"],
            anc_pos_path=anc_pos_path,
            test_subSamp_fraction=test_subSamp_fraction,
            eval_mode=eval_mode,
            assoc_center=assoc_center,
            assoc_center_radius=assoc_center_radius,
            p=p,
        )
        model = TripletNetwork(
            input_dim=feat_vec.shape[0],
            learning_rate=training_params["learning_rate"],
            triplet_margin=triplet_margin,
        )

        best_p95 = float("inf")
        best_mean = float("inf")
        best_median = float("inf")
        valid_mask = getattr(dataset, "valid_pos_mask_validation", None)

        def on_epoch_end(epoch, trained_model):
            nonlocal best_p95, best_mean, best_median
            cc_pos = trained_model.predict(
                device,
                test_data=dataset.val_data,
                batch_size=batch_size,
                verbose=False,
            )
            errors = compute_localization_errors(cc_pos, dataset.pos_validation, valid_mask)
            if errors is None:
                raise RuntimeError("localization errors undefined for pos_validation split")
            mean_err, median_err, p95_err = errors
            best_mean = min(best_mean, mean_err)
            best_median = min(best_median, median_err)
            best_p95 = min(best_p95, p95_err)

        model.train_model(
            device,
            dataset,
            epochs=training_params["epochs"],
            batch_size=batch_size,
            phys_plausible_speed_m_s=PHYS_PLAUSIBLE_SPEED_M_S,
            speed_constraint_inst=speed_constraint_inst,
            inbetween_anchor_area_constraint=inbetween_anchor_area_constraint,
            inbetween_anchor_area_epsilon=inbetween_anchor_area_epsilon,
            loss_weight_triplet=loss_weights["loss_weight_triplet"],
            loss_weight_inst_speed=loss_weights["loss_weight_inst_speed"],
            loss_weight_anc_mse=loss_weights["loss_weight_anc_mse"],
            loss_weight_inbetween_anchor=loss_weights["loss_weight_inbetween_anchor"],
            on_epoch_end=on_epoch_end,
        )

        _set_best_epoch_user_attrs(trial, best_p95, best_mean, best_median)
        return best_p95, best_mean, best_median

    return objective_fn


def _print_summary(study):
    print(f"Pareto-optimal trials ({len(study.best_trials)}):")
    for trial in sorted(study.best_trials, key=lambda t: (t.values[0], t.values[1], t.values[2])):
        p95_err, mean_err, median_err = trial.values
        print(
            f"  trial {trial.number}: p95={p95_err:.4g} m, mean={mean_err:.4g} m, "
            f"median={median_err:.4g} m | params={trial.params}"
        )


def main():
    parser = argparse.ArgumentParser(description="Optuna study for channel charting HPs")
    parser.add_argument("--n-trials", type=int, default=1000, help="Number of Optuna trials")
    parser.add_argument(
        "--study-name",
        type=str,
        default="channel_charting_p95_val_first10_multi_1000",
        help="Optuna study name (SQLite storage). Use a new name when search ranges change.",
    )
    parser.add_argument(
        "--storage",
        type=str,
        default=None,
        help='Optuna storage URL (default: sqlite under ./optuna_studies/)',
    )
    parser.add_argument("--data-path", type=str, required=True, help="Directory containing the dataset")
    parser.add_argument("--dataset-name", type=str, default=DATASET_NAME)
    parser.add_argument("--epochs", type=int, default=TRAINING_PARAMS["epochs"])
    parser.add_argument(
        "--eval-mode",
        type=str,
        default=EVAL_MODE,
        choices=["test_first10", "test_subSamp"],
        help="Train/test split mode (default: test_first10)",
    )
    args = parser.parse_args()

    training_params = dict(TRAINING_PARAMS)
    training_params["epochs"] = args.epochs

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print("GPU device count:", torch.cuda.device_count())
    torch.manual_seed(0)
    np.random.seed(0)

    feat_vec, timestamps, ue_pos, assoc_center, assoc_center_radius = load_features_and_assoc_center(
        args.data_path, args.dataset_name
    )
    print(f"eval_mode: {args.eval_mode}")
    print(f"phys_plausible_speed_m_s: {PHYS_PLAUSIBLE_SPEED_M_S}")

    storage_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "optuna_studies")
    os.makedirs(storage_dir, exist_ok=True)
    storage = _study_storage_url(storage_dir, args.study_name, args.storage)

    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        load_if_exists=True,
        directions=["minimize", "minimize", "minimize"],
    )

    objective_fn = create_objective(
        device,
        feat_vec,
        timestamps,
        ue_pos,
        assoc_center,
        assoc_center_radius,
        training_params,
        os.path.join(get_config_path(args.data_path), ANC_POS_FILE),
        NUMBER_OF_ANC_POS,
        TEST_SUBSAMP_FRACTION,
        args.eval_mode,
        SPEED_CONSTRAINT_INST,
        INBETWEEN_ANCHOR_AREA_CONSTRAINT,
    )

    study.optimize(objective_fn, n_trials=args.n_trials, show_progress_bar=True)

    print(f"Storage: {storage}")
    _print_summary(study)


if __name__ == "__main__":
    main()
