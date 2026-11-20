import numpy as np
import matplotlib.pyplot as plt
import os
import pickle

from feature_engineering import feature_extraction_simple

def get_config_path(data_path):
	"""Directory next to the dataset with the anchor-location JSONs, the floor plan PNG and its calibration."""
	return os.path.join(data_path, 'caez-wifi-hallway-proximity-labels-config')

def compute_assoc_center(pos, timestamps):
	"""
	Build assoc_center and assoc_center_radius from pos/timestamps.

	The array is initialized with NaN values. Only rows where pos has NaN entries
	are potentially filled by the midpoint between the previous and next finite
	position in time. If one neighbor is missing, the row remains NaN.

	Returns:
	- assoc_center: same shape as pos
	- assoc_center_radius: shape (N,), NaN except for rows where
	  assoc_center could be computed; then stores the equal distance from
	  assoc_center to the previous/next finite positions.
	"""
	print(f"Building assoc_center and assoc_center_radius from pos/timestamps...")
	if pos is None:
		return None, None

	pos_arr = np.asarray(pos, dtype=np.float64)
	timestamps_arr = np.asarray(timestamps).reshape(-1)
	if pos_arr.ndim != 2:
		raise ValueError("pos must be a 2D array.")
	if pos_arr.shape[0] != timestamps_arr.shape[0]:
		raise ValueError("pos and timestamps must contain the same number of samples.")

	time_order = np.argsort(timestamps_arr, kind="stable")
	pos_sorted = pos_arr[time_order]
	assoc_sorted = np.full_like(pos_sorted, np.nan, dtype=np.float64)
	dist_sorted = np.full((pos_sorted.shape[0],), np.nan, dtype=np.float64)
	valid_rows = np.isfinite(pos_sorted).all(axis=1)

	n_samples = pos_sorted.shape[0]
	prev_valid_idx = np.full(n_samples, -1, dtype=np.int64)
	last_valid = -1
	for i in range(n_samples):
		if valid_rows[i]:
			last_valid = i
		prev_valid_idx[i] = last_valid

	next_valid_idx = np.full(n_samples, -1, dtype=np.int64)
	next_valid = -1
	for i in range(n_samples - 1, -1, -1):
		if valid_rows[i]:
			next_valid = i
		next_valid_idx[i] = next_valid

	for i in range(n_samples):
		if valid_rows[i]:
			continue
		prev_i = prev_valid_idx[i]
		next_i = next_valid_idx[i]
		if prev_i != -1 and next_i != -1:
			assoc_sorted[i] = 0.5 * (pos_sorted[prev_i] + pos_sorted[next_i])
			dist_sorted[i] = np.linalg.norm(assoc_sorted[i] - pos_sorted[prev_i])
		else:
			assoc_sorted[i] = np.nan

	assoc_center = np.empty_like(assoc_sorted)
	assoc_center[time_order] = assoc_sorted
	assoc_center_radius = np.full_like(dist_sorted, np.nan, dtype=np.float64)
	assoc_center_radius[time_order] = dist_sorted
	return assoc_center, assoc_center_radius

def plot_loss(loss, results_path, val_loss=None):
	plt.figure()
	plt.plot(range(loss.shape[0]), loss, label='Training loss')
	if val_loss is not None:
		plt.plot(range(val_loss.shape[0]), val_loss, label='Validation loss')
	plt.yscale('log')
	plt.grid()
	plt.legend()
	plt.xlabel('Epochs')
	plt.ylabel('Loss (log scale)')
	plt.savefig(results_path + 'loss_vs_epochs.png', format='png')

def get_anc_positions_unique(dataset):
	"""Unique 2D anchor positions used for the anchor-vicinity MSE targets."""
	if getattr(dataset, "anc_positions", None) is not None:
		arr = np.asarray(dataset.anc_positions, dtype=np.float64)
	else:
		arr = np.empty((0, 2), dtype=np.float64)
	if arr.size == 0:
		return arr.reshape(0, 2)
	return np.unique(arr.reshape(-1, 2), axis=0)

def get_run_results_path(
	dataset,
	results_path,
	dataset_name,
	training_params,
	speed_constraint_inst=False,
	inbetween_anchor_area_constraint=False,
):
	"""Create (if needed) and return the run-specific results directory."""
	runID_parts = [
		f"ep_{training_params['epochs']}",
		f"bs_{training_params['batch_size']}",
		f"triplets_{len(dataset.triplets) / 1e6:g}e6",
	]
	if dataset.number_of_anc_pos > 0:
		runID_parts.insert(0, "sem_sup")
		runID_parts.append(f"anc_{dataset.number_of_anc_pos}loaded")
	# Add dataset name (without extension) to runID
	dataset_basename = os.path.splitext(os.path.basename(dataset_name))[0]
	runID_parts.append(f"ds_{dataset_basename}")
	if speed_constraint_inst:
		runID_parts.append(f"speedLimInst_{training_params['phys_plausible_speed_m_s']:g}".replace(".", "p"))
	if inbetween_anchor_area_constraint:
		runID_parts.append("inbAnc")
	runID_parts.append(f"eval_{dataset.eval_mode}")
	runID = "_".join(runID_parts)

	# Create subfolder
	run_results_path = os.path.join(results_path, runID)
	if not os.path.exists(run_results_path):
		os.makedirs(run_results_path)
		print(f"Created results directory: {run_results_path}")
	else:
		print(f"Using existing results directory: {run_results_path}")
	
	# Ensure path ends with separator
	if not run_results_path.endswith(os.sep):
		run_results_path += os.sep
	return run_results_path

def save_offline_evaluation_payload(run_results_path, payload, filename="offline_eval_payload.pkl"):
	"""Persist all data needed for offline plotting/evaluation."""
	out_dir = run_results_path.rstrip(os.sep)
	payload_path = os.path.join(out_dir, filename)
	with open(payload_path, "wb") as f:
		pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
	print(f"Saved offline evaluation payload to: {payload_path}")
	return payload_path

def load_dataset(data_path, dataset_name):
	"""
	Load a CAEZ-WIFI dataset.

	Returns:
	- H: CSI array; binned format (N, B) of objects with (K, A, W) entries, or dense (N, B, A, W)
	- UE_pos: proximity-labeled UE positions (anchor location, NaN when not near an anchor visit)
	- timestamps
	"""
	dataset = np.load(os.path.join(data_path, dataset_name), allow_pickle=True)
	if 'csi_bins' in dataset.files:
		H = dataset['csi_bins']
	else:
		H = dataset['H']
	return H, dataset['pos'], dataset['timestamps']

def load_features_and_assoc_center(data_path, dataset_name):
	"""Load the dataset, extract CSI features and compute the in-between anchor-area circles."""
	H, UE_pos, timestamps = load_dataset(data_path, dataset_name)
	print("Loaded data from: " + data_path)
	feat_vec, keep_mask = feature_extraction_simple(H)
	removed_count = int(np.size(keep_mask) - np.count_nonzero(keep_mask))
	if removed_count > 0:
		timestamps = np.asarray(timestamps)[keep_mask]
		UE_pos = np.asarray(UE_pos)[keep_mask]
		print(f"Applied keep-mask after feature extraction. Removed {removed_count} samples from timestamps/positions.")
	print(f"Feature matrix shape: {feat_vec.shape}")
	assoc_center, assoc_center_radius = compute_assoc_center(UE_pos, timestamps)
	return feat_vec, timestamps, UE_pos, assoc_center, assoc_center_radius
