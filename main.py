# Author: Frederik Zumegen <fzumegen@iis.ee.ethz.ch>
# Based on tutorial: https://dichasus.inue.uni-stuttgart.de/tutorials/tutorial/channelcharting/

import numpy as np
import os
import torch
import argparse

from create_dataset import Data
from NN_model import TripletNetwork
from helper import (
    get_anc_positions_unique,
    get_config_path,
    get_run_results_path,
    load_features_and_assoc_center,
    plot_loss,
    save_offline_evaluation_payload,
)

### Modify this ###
data_path = '/home/fzumegen/caez-wifi-datasets/npz_datasets/'
dataset_name = 'caez-wifi-hallway-proximity-labels.npz'
results_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', '')

# Training parameters (defaults, can be overridden by command-line arguments)
training_params = {
    'Tc': 1.456,
    'nr_of_triplets': int(5e6),
    'epochs': 100,
    'batch_size': 256,
    'learning_rate': 1e-3,
    'triplet_margin': 1.684,
    'p': 13,
    'inbetween_anchor_area_epsilon': -0.078,
    'loss_weight_triplet': 0.011,
    'loss_weight_inst_speed': 0.025,
    'loss_weight_anc_mse': 0.126,
    'loss_weight_inbetween_anchor': 1.066,
    'phys_plausible_speed_m_s': 1.5,  # fixed in optuna study (not searched)
}
# Number of anchor locations to use for the anchor-vicinity MSE loss (semi-supervised learning);
number_of_anc_pos = 42 # set to 0 for unsupervised learning
# JSON with anchor locations, located in the config directory next to the dataset (see helper.get_config_path)
anc_pos_file = 'caez-wifi-hallway-proximity-labels.json' # set to None for unsupervised learning
test_subSamp_fraction = 0.2  # random holdout fraction when eval_mode=test_subSamp
eval_mode = "test_first10"  # "test_first10" (evaluation run A) or "test_subSamp" (evaluation run B)
speed_constraint_inst = True # Toggle velocity limit loss.
inbetween_anchor_area_constraint = True # Toggle inbetween anchor area constraint.
### ---------- ###

# Parse command-line arguments
parser = argparse.ArgumentParser(description='Train channel charting model')
parser.add_argument('--lr', type=float, default=None,
                    help='Learning rate (default: use value from training_params)')
parser.add_argument('--Tc', type=float, default=None,
                    help='Allowed time difference between reference and close sample (default: use value from training_params)')
parser.add_argument('--triplets', type=int, default=None,
                    help='Number of triplets (default: use value from training_params)')
parser.add_argument('--epochs', type=int, default=None,
                    help='Number of training epochs (default: use value from training_params)')
parser.add_argument('--batch_size', type=int, default=None,
                    help='Batch size (default: use value from training_params)')
parser.add_argument('--triplet-margin', type=float, default=None,
                    help='Classic triplet-loss margin M (default: use value from training_params)')
parser.add_argument('--loss-weight-triplet', type=float, default=None,
                    help='Weight on the triplet-loss term (default: use value from training_params)')
parser.add_argument('--loss-weight-anc-mse', type=float, default=None,
                    help='Weight on the anc-pos MSE term (default: use value from training_params)')
parser.add_argument('--data-path', type=str, default=None,
                    help='Directory containing the dataset (default: use value from config)')
parser.add_argument('--results-path', type=str, default=None,
                    help='Directory for run results (default: use value from config)')
parser.add_argument('--eval-mode', type=str, default=None, choices=['test_first10', 'test_subSamp'],
                    help='Which test holdout to use for this run (default: use value from config)')
parser.add_argument('--anc-pos-file', type=str, default=None,
                    help='Filename of the JSON with anc-pos / unused-anc-pos in the config directory next to the dataset (default: use value from config)')
parser.add_argument('--p', type=int, default=None,
                    help='Training-index step p for the velocity-loss neighbor (default: use value from training_params)')
parser.add_argument('--inbetween-anchor-area-epsilon', type=float, default=None,
                    help='Margin added to assoc_center radius in inbetween-anchor-area loss (default: training_params)')
parser.add_argument('--phys-plausible-speed', type=float, default=None,
                    help='Speed limit v_max (m/s) for the velocity loss (default: training_params)')
parser.add_argument('--number-of-anc-pos', type=int, default=None,
                    help='Anchor locations for MSE loss; 0 disables anchor-vicinity MSE (default: use value from config)')
parser.add_argument('--cuda-device', type=int, default=0,
                    help='CUDA device index to use (default: 0; ignored if CUDA is unavailable)')
speed_inst_group = parser.add_mutually_exclusive_group()
speed_inst_group.add_argument('--speed-constraint-inst', dest='speed_constraint_inst', action='store_true',
                              help='Enable velocity limit loss (overrides config)')
speed_inst_group.add_argument('--no-speed-constraint-inst', dest='speed_constraint_inst', action='store_false',
                              help='Disable velocity limit loss (overrides config)')
inbetween_group = parser.add_mutually_exclusive_group()
inbetween_group.add_argument('--inbetween-anchor-area-constraint', dest='inbetween_anchor_area_constraint',
                             action='store_true',
                             help='Enable inbetween-anchor-area constraint (overrides config)')
inbetween_group.add_argument('--no-inbetween-anchor-area-constraint', dest='inbetween_anchor_area_constraint',
                             action='store_false',
                             help='Disable inbetween-anchor-area constraint (overrides config)')
parser.set_defaults(
    speed_constraint_inst=None,
    inbetween_anchor_area_constraint=None,
)

args = parser.parse_args()

# Update training_params and config with command-line arguments if provided
if args.lr is not None:
    training_params['learning_rate'] = args.lr
if args.Tc is not None:
    training_params['Tc'] = args.Tc
if args.triplets is not None:
    training_params['nr_of_triplets'] = args.triplets
if args.epochs is not None:
    training_params['epochs'] = args.epochs
if args.batch_size is not None:
    training_params['batch_size'] = args.batch_size
if args.triplet_margin is not None:
    training_params['triplet_margin'] = args.triplet_margin
if args.loss_weight_triplet is not None:
    training_params['loss_weight_triplet'] = args.loss_weight_triplet
if args.loss_weight_anc_mse is not None:
    training_params['loss_weight_anc_mse'] = args.loss_weight_anc_mse
if args.data_path is not None:
    data_path = args.data_path
if args.results_path is not None:
    results_path = args.results_path
if args.eval_mode is not None:
    eval_mode = args.eval_mode
if args.anc_pos_file is not None:
    anc_pos_file = args.anc_pos_file
if args.p is not None:
    training_params['p'] = args.p
if args.inbetween_anchor_area_epsilon is not None:
    training_params['inbetween_anchor_area_epsilon'] = args.inbetween_anchor_area_epsilon
if args.phys_plausible_speed is not None:
    training_params['phys_plausible_speed_m_s'] = args.phys_plausible_speed
if args.number_of_anc_pos is not None:
    number_of_anc_pos = args.number_of_anc_pos
if args.speed_constraint_inst is not None:
    speed_constraint_inst = args.speed_constraint_inst
if args.inbetween_anchor_area_constraint is not None:
    inbetween_anchor_area_constraint = args.inbetween_anchor_area_constraint
anc_pos_path = os.path.join(get_config_path(data_path), anc_pos_file) if anc_pos_file is not None else None

# To use GPU in Pytorch to speed up computation
if torch.cuda.is_available():
    if args.cuda_device < 0 or args.cuda_device >= torch.cuda.device_count():
        raise ValueError(
            f"Invalid --cuda-device {args.cuda_device}; "
            f"available devices: 0..{torch.cuda.device_count() - 1}"
        )
    device = torch.device(f"cuda:{args.cuda_device}")
    print('GPU device count:', torch.cuda.device_count())
    print(f'Using CUDA device: {args.cuda_device} ({torch.cuda.get_device_name(args.cuda_device)})')
else:
    device = torch.device("cpu")
    print('CUDA unavailable; using CPU')
torch.manual_seed(0)
np.random.seed(0)

feat_vec, timestamps, UE_pos, assoc_center, assoc_center_radius = load_features_and_assoc_center(data_path, dataset_name)

# Tc: allowed time difference between a reference sample and a close sample
dataset = Data(feat_vec,timestamps,UE_pos,number_of_anc_pos,Tc=training_params['Tc'],nr_of_triplets=training_params['nr_of_triplets'],anc_pos_path=anc_pos_path,eval_mode=eval_mode,test_subSamp_fraction=test_subSamp_fraction,assoc_center=assoc_center,assoc_center_radius=assoc_center_radius,p=training_params['p'])
model = TripletNetwork(
    input_dim=feat_vec.shape[0],
    learning_rate=training_params['learning_rate'],
    triplet_margin=training_params['triplet_margin'],
)
train_loss, val_loss = model.train_model(
    device,
    dataset,
    epochs=training_params['epochs'],
    batch_size=training_params['batch_size'],
    phys_plausible_speed_m_s=training_params['phys_plausible_speed_m_s'],
    speed_constraint_inst=speed_constraint_inst,
    inbetween_anchor_area_constraint=inbetween_anchor_area_constraint,
    inbetween_anchor_area_epsilon=training_params['inbetween_anchor_area_epsilon'],
    loss_weight_triplet=training_params['loss_weight_triplet'],
    loss_weight_inst_speed=training_params['loss_weight_inst_speed'],
    loss_weight_anc_mse=training_params['loss_weight_anc_mse'],
    loss_weight_inbetween_anchor=training_params['loss_weight_inbetween_anchor'],
)
train_loss = np.array([elem.cpu().detach().numpy() for elem in train_loss])
val_loss = np.array([elem.cpu().detach().numpy() for elem in val_loss])
run_results_path = get_run_results_path(
    dataset,
    results_path,
    dataset_name,
    training_params=training_params,
    speed_constraint_inst=speed_constraint_inst,
    inbetween_anchor_area_constraint=inbetween_anchor_area_constraint,
)
plot_loss(train_loss, run_results_path, val_loss=val_loss)
embedding_model_path = os.path.join(run_results_path, "embedding_model.pt")
torch.save(
    {
        "state_dict": model.embedding_model.state_dict(),
        "input_dim": feat_vec.shape[0],
    },
    embedding_model_path,
)
print(f"Saved embedding model to: {embedding_model_path}")
if dataset.eval_mode == "test_first10":
    cc_pos_test = model.predict(device, test_data=dataset.test_data_first10)
    test_payload = {
        "cc_pos_test_first10": cc_pos_test,
        "timestamps_test_first10": dataset.timestamps_test_first10,
        "pos_test_first10": dataset.pos_test_first10,
        "valid_pos_mask_test_first10": dataset.valid_pos_mask_test_first10,
        "rgb_test_first10": dataset.rgb_test_first10,
    }
else:
    cc_pos_test = model.predict(device, test_data=dataset.test_data_subSamp)
    test_payload = {
        "cc_pos_test_subSamp": cc_pos_test,
        "timestamps_test_subSamp": dataset.timestamps_test_subSamp,
        "pos_test_subSamp": dataset.pos_test_subSamp,
        "valid_pos_mask_test_subSamp": dataset.valid_pos_mask_test_subSamp,
        "rgb_test_subSamp": dataset.rgb_test_subSamp,
    }

# Store everything needed for offline plotting/evaluation.
payload = {
    "eval_mode": dataset.eval_mode,
    "train_loss": train_loss,
    "val_loss": val_loss,
    "timestamps_train": dataset.timestamps_train,
    "pos_train": dataset.pos_train,
    "valid_pos_mask_train": dataset.valid_pos_mask_train,
    "rgb_train": dataset.rgb_train,
    "anc_positions": dataset.anc_positions,
    "test_subSamp_fraction": test_subSamp_fraction,
    "anc_positions_unique": get_anc_positions_unique(dataset),
    **test_payload,
}
payload_path = save_offline_evaluation_payload(run_results_path, payload)
print(f"Run directory: {run_results_path}")
