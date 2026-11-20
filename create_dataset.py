import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset
import json
import os
from collections import defaultdict

class OnTheFlyTripletDataset(Dataset):
    """Triplet dataset that stores only indices and fetches features on demand."""

    def __init__(
        self,
        feat_training,
        ref_idx,
        close_idx,
        far_idx,
        ref_pnext_idx,
    ):
        self.feat_training = np.asarray(feat_training)
        self.ref_idx = np.asarray(ref_idx, dtype=np.int64)
        self.close_idx = np.asarray(close_idx, dtype=np.int64)
        self.far_idx = np.asarray(far_idx, dtype=np.int64)
        self.ref_pnext_idx = np.asarray(ref_pnext_idx, dtype=np.int64)

    def __len__(self):
        return self.ref_idx.shape[0]

    def __getitem__(self, idx):
        r_idx = int(self.ref_idx[idx])
        c_idx = int(self.close_idx[idx])
        f_idx = int(self.far_idx[idx])
        r_pnext_idx = int(self.ref_pnext_idx[idx])

        ref = torch.tensor(self.feat_training[r_idx], dtype=torch.float32)
        close = torch.tensor(self.feat_training[c_idx], dtype=torch.float32)
        far = torch.tensor(self.feat_training[f_idx], dtype=torch.float32)
        ref_pnext = torch.tensor(self.feat_training[r_pnext_idx], dtype=torch.float32)

        return (
            ref,
            close,
            far,
            ref_pnext,
            torch.tensor(r_idx, dtype=torch.long),
            torch.tensor(r_pnext_idx, dtype=torch.long),
        )

class Data(Dataset):
    @staticmethod
    def _compute_global_rgb_from_positions(positions):
        """Compute one global RGB code from all finite GT positions."""
        pos = np.asarray(positions, dtype=np.float64)
        n = pos.shape[0]
        rgb = np.full((n, 3), 0.6, dtype=np.float64)  # gray for invalid GT positions
        finite = np.isfinite(pos).all(axis=1)
        if not np.any(finite):
            return rgb
        finite_pos = pos[finite]

        def _normalize_safe(values):
            den = np.max(values) - np.min(values)
            if den <= 0:
                return np.zeros_like(values, dtype=np.float64)
            return (values - np.min(values)) / den

        center_point = np.zeros(2, dtype=np.float64)
        center_point[0] = 0.5 * (np.min(finite_pos[:, 0], axis=0) + np.max(finite_pos[:, 0], axis=0))
        center_point[1] = 0.5 * (np.min(finite_pos[:, 1], axis=0) + np.max(finite_pos[:, 1], axis=0))

        rgb_finite = np.zeros((finite_pos.shape[0], 3), dtype=np.float64)
        rgb_finite[:, 0] = 1.0 - 0.9 * _normalize_safe(finite_pos[:, 0])
        rgb_finite[:, 1] = 0.8 * _normalize_safe(np.square(np.linalg.norm(finite_pos - center_point, axis=1)))
        rgb_finite[:, 2] = 0.9 * _normalize_safe(finite_pos[:, 1])
        rgb[finite] = rgb_finite
        return rgb

    def __init__(self, feat_vec, timestamps, UE_pos, number_of_anc_pos=42, Tc=5, nr_of_triplets=None, anc_pos_path=None, eval_mode="test_first10", test_subSamp_fraction=0.2, test_window_minutes=10.0, val_window_minutes=10.0, assoc_center=None, assoc_center_radius=None, p=10):
        # eval_mode selects which test holdout is active for this run (one per run, more train data):
        # - "test_first10" (evaluation run A): hold out first test_window_minutes + validation;
        #   train on all post-val samples
        # - "test_subSamp" (evaluation run B): hold out validation + random test_subSamp_fraction
        #   of non-val samples (including the first 10 minutes, which may enter training)
        if eval_mode not in {"test_first10", "test_subSamp"}:
            raise ValueError("eval_mode must be 'test_first10' or 'test_subSamp'.")
        self.eval_mode = eval_mode
        p = int(p)
        if p < 1:
            raise ValueError("p must be a positive integer (index step for velocity-loss neighbor).")
        self.p = p
        self.total_samples = feat_vec.shape[1]
        timestamps_arr = np.asarray(timestamps).reshape(-1)
        if timestamps_arr.shape[0] != self.total_samples:
            raise ValueError("timestamps length must match number of samples in feat_vec.")
        self.test_subSamp_fraction = float(test_subSamp_fraction)
        self.test_window_seconds = 60.0 * float(test_window_minutes)
        self.val_window_seconds = 60.0 * float(val_window_minutes)
        t0 = float(timestamps_arr[0])
        elapsed = timestamps_arr - t0
        self.index_test_first10 = np.where(elapsed < self.test_window_seconds)[0]
        self.index_validation = np.where(
            (elapsed >= self.test_window_seconds) & (elapsed < (self.test_window_seconds + self.val_window_seconds))
        )[0]

        if self.eval_mode == "test_first10":
            excluded = np.concatenate([self.index_test_first10, self.index_validation])
            self.index_train = np.setdiff1d(np.arange(self.total_samples), excluded, assume_unique=False)
            self.index_test_subSamp = np.array([], dtype=np.int64)
        else:
            index_pool = np.setdiff1d(np.arange(self.total_samples), self.index_validation, assume_unique=False)
            n_pool = len(index_pool)
            if n_pool == 0:
                raise ValueError("No samples remain after excluding the validation window.")
            n_test_sub = int(np.floor(n_pool * self.test_subSamp_fraction))
            if n_pool - n_test_sub == 0:
                raise ValueError("Random split left zero training samples. Reduce test_subSamp_fraction.")
            perm = np.random.permutation(n_pool)
            self.index_test_subSamp = np.sort(index_pool[perm[:n_test_sub]])
            self.index_train = np.sort(index_pool[perm[n_test_sub:]])

        self.n_test_first10 = len(self.index_test_first10)
        self.n_validation = len(self.index_validation)
        self.n_test_subSamp = len(self.index_test_subSamp)
        self.n_train = len(self.index_train)
        self.train_samples = self.n_train
        if self.n_train == 0:
            raise ValueError("Split produced zero training samples.")
        print(f"eval_mode={self.eval_mode}")
        print(
            f"Split sizes: train={self.n_train}, val={self.n_validation}, "
            f"test_first10={self.n_test_first10}, test_subSamp={self.n_test_subSamp}"
        )

        # In-between anchor-area circles (center c_n, radius r_n) aligned with the original sample axis.
        # Note: the circles are computed on the full timeline before the split (helper.compute_assoc_center),
        # so a training sample next to a split boundary can get a circle spanned by an anchor visit that lies
        # in the validation/test set. This leaks anchor locations (not CSI) across the split.
        self.assoc_center_train = None
        self.assoc_center_validation = None
        self.assoc_center_radius_train = None
        self.assoc_center_radius_validation = None
        self.assoc_center_valid_idcs_train = np.array([], dtype=np.int64)
        self.assoc_center_valid_idcs_validation = np.array([], dtype=np.int64)
        if assoc_center is not None and assoc_center_radius is not None:
            assoc_center_arr = np.asarray(assoc_center, dtype=np.float64)
            if assoc_center_arr.ndim != 2:
                raise ValueError("assoc_center must be a 2D array.")
            if assoc_center_arr.shape[0] != self.total_samples:
                raise ValueError("assoc_center rows must match number of samples in feat_vec.")
            assoc_center_radius_arr = np.asarray(assoc_center_radius, dtype=np.float64).reshape(-1)
            if assoc_center_radius_arr.shape[0] != self.total_samples:
                raise ValueError("assoc_center_radius length must match number of samples in feat_vec.")
            self.assoc_center_train = assoc_center_arr[self.index_train, :]
            self.assoc_center_validation = assoc_center_arr[self.index_validation, :]
            self.assoc_center_radius_train = assoc_center_radius_arr[self.index_train]
            self.assoc_center_radius_validation = assoc_center_radius_arr[self.index_validation]
            valid_center_train = (
                np.isfinite(self.assoc_center_train).all(axis=1) & np.isfinite(self.assoc_center_radius_train)
            )
            valid_center_validation = (
                np.isfinite(self.assoc_center_validation).all(axis=1) & np.isfinite(self.assoc_center_radius_validation)
            )
            self.assoc_center_valid_idcs_train = np.where(valid_center_train)[0]
            self.assoc_center_valid_idcs_validation = np.where(valid_center_validation)[0]

        self.feat_train = feat_vec[:, self.index_train].T
        self.pos_all = np.asarray(UE_pos, dtype=np.float64)
        self.rgb_all = self._compute_global_rgb_from_positions(self.pos_all)
        self.pos_train = self.pos_all[self.index_train, :]
        self.rgb_train = self.rgb_all[self.index_train]
        self.valid_pos_mask_train = np.isfinite(self.pos_train).all(axis=1)
        self.timestamps_train = timestamps_arr[self.index_train]
        timestamp_index_map = {t: i for i, t in enumerate(self.timestamps_train)}
        self.timestamp_index_map = dict(sorted(timestamp_index_map.items()))

        if nr_of_triplets is None:
            nr_of_triplets = self.train_samples
        self.triplets = self.generate_triplets(nr_of_triplets, Tc=Tc)

        self.number_of_anc_pos = 0
        self.anc_idcs = np.array([], dtype=np.int64)
        self.anc_positions = None
        self.pos_anc_points = None
        use_anc_pos = number_of_anc_pos > 0 and anc_pos_path is not None
        if use_anc_pos:
            self.anc_idcs = self.get_anc_idcs(number_of_anc_pos, anc_pos_path=anc_pos_path, split="train")

        feat_validation = feat_vec[:, self.index_validation].T
        self.val_data = TensorDataset(torch.tensor(feat_validation, dtype=torch.float32))
        self.timestamps_validation = timestamps_arr[self.index_validation]
        self.val_triplets = self.generate_validation_triplets(Tc=Tc)
        self.pos_validation = self.pos_all[self.index_validation, :]
        self.valid_pos_mask_validation = np.isfinite(self.pos_validation).all(axis=1)
        self.anc_idcs_validation = np.array([], dtype=np.int64)
        self.pos_anc_points_validation = None
        if use_anc_pos:
            self.anc_idcs_validation = self.get_anc_idcs(number_of_anc_pos, anc_pos_path=anc_pos_path, split="validation")

        self.test_data_first10 = None
        self.timestamps_test_first10 = None
        self.pos_test_first10 = None
        self.rgb_test_first10 = None
        self.valid_pos_mask_test_first10 = None
        self.test_data_subSamp = None
        self.timestamps_test_subSamp = None
        self.pos_test_subSamp = None
        self.rgb_test_subSamp = None
        self.valid_pos_mask_test_subSamp = None

        if self.eval_mode == "test_first10":
            feat_test_first10 = feat_vec[:, self.index_test_first10].T
            self.test_data_first10 = TensorDataset(torch.tensor(feat_test_first10, dtype=torch.float32))
            self.timestamps_test_first10 = timestamps_arr[self.index_test_first10]
            self.pos_test_first10 = self.pos_all[self.index_test_first10, :]
            self.rgb_test_first10 = self.rgb_all[self.index_test_first10]
            self.valid_pos_mask_test_first10 = np.isfinite(self.pos_test_first10).all(axis=1)
        elif self.n_test_subSamp > 0:
            feat_test_subSamp = feat_vec[:, self.index_test_subSamp].T
            self.test_data_subSamp = TensorDataset(torch.tensor(feat_test_subSamp, dtype=torch.float32))
            self.timestamps_test_subSamp = timestamps_arr[self.index_test_subSamp]
            self.pos_test_subSamp = self.pos_all[self.index_test_subSamp, :]
            self.rgb_test_subSamp = self.rgb_all[self.index_test_subSamp]
            self.valid_pos_mask_test_subSamp = np.isfinite(self.pos_test_subSamp).all(axis=1)


    def _extract_xy_positions_from_json_dict(self, pos_dict):
        """Extract unique (x, y) from proximity-label entries [id, x, y, ...]."""
        positions = []
        seen = set()
        for _, item in pos_dict.items():
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            xy = (float(item[1]), float(item[2]))
            if xy not in seen:
                seen.add(xy)
                positions.append([xy[0], xy[1]])
        if len(positions) == 0:
            return np.empty((0, 2), dtype=np.float64)
        return np.asarray(positions, dtype=np.float64)

    def _ensure_anc_json_loaded(self, anc_pos_path):
        """Load proximity-label JSON once and cache the anchor locations on the dataset."""
        if getattr(self, "_anc_pos_all", None) is not None:
            return
        if anc_pos_path is None or not os.path.isfile(anc_pos_path):
            raise ValueError("anc_pos_path must point to a valid JSON file.")
        with open(anc_pos_path, "r") as f:
            anc_json = json.load(f)
        if not isinstance(anc_json, dict) or "anc-pos" not in anc_json:
            raise ValueError('anc_pos_path JSON must contain an "anc-pos" object.')
        self._anc_pos_all = self._extract_xy_positions_from_json_dict(anc_json.get("anc-pos", {}))

    def get_anc_idcs(self, number_of_anc_pos, anc_pos_path=None, split="train"):
        """
        Select anchor-vicinity sample indices by matching finite split positions to JSON anchor locations.

        JSON format: {"anc-pos": {...}, ...} with entries [id, x, y, ...].
        """
        if split not in {"train", "validation"}:
            raise ValueError("split must be 'train' or 'validation'.")
        self._ensure_anc_json_loaded(anc_pos_path)
        anc_pos_all = self._anc_pos_all

        if split == "train":
            top_k = min(number_of_anc_pos, len(anc_pos_all))
            self.number_of_anc_pos = top_k
            target_positions = self.pos_train
        else:
            top_k = self.number_of_anc_pos
            target_positions = self.pos_validation
        print(f"Selected number of anchor positions for {split} MSE: {top_k}")

        selected_unique_positions = anc_pos_all[:top_k]
        by_position = defaultdict(list)
        for idx, pos in enumerate(target_positions):
            if np.isfinite(pos).all():
                by_position[tuple(pos)].append(idx)
        anc_idcs_list = []
        for pos in selected_unique_positions:
            anc_idcs_list.extend(by_position.get(tuple(pos), []))
        anc_idcs = np.array(sorted(anc_idcs_list), dtype=np.int64)

        if split == "train":
            self.anc_positions = selected_unique_positions
            self.pos_anc_points = np.copy(self.pos_train)
        else:
            self.pos_anc_points_validation = np.copy(self.pos_validation)
        print(f"{split} anchor-vicinity sample indices used for MSE: {len(anc_idcs)} (from {top_k} selected anchor positions)")
        return anc_idcs


    # Generating a set of triplets: part 1
    # For every possible reference sample, find "close" samples: find samples within Tc to a reference sample.
    def generate_close_sample_lookup(self, Tc = 1.5):
        lookup = dict()
        suitable_set = dict()
        candidate_iterator = iter(self.timestamp_index_map.items())
        next_suitable = next(candidate_iterator)

        for ref_timestamp, ref_index in self.timestamp_index_map.items():
            # Add additional later suitable datapoints to suitable_set
            while next_suitable[0] - ref_timestamp < Tc:
                suitable_set.update((next_suitable,))
                try:
                    next_suitable = next(candidate_iterator)
                except StopIteration:
                    break

            # Remove too early suitable datapoints from suitable_set
            outdated = []
            for timestamp in suitable_set.keys():
                if ref_timestamp - timestamp > Tc:
                    outdated.append(timestamp)
                else:
                    for o in outdated:
                        del suitable_set[o]
                    break

            # For every potential reference sample, store lookup table of potential close sample indices
            lookup[ref_index] = set(suitable_set.values())

            # Set of suitable close samples must not contain the reference sample itself
            lookup[ref_index].remove(ref_index)
            lookup[ref_index] = list(lookup[ref_index])

        return lookup

    # Generating a set of triplets: part 2
    def generate_triplets(self, nr_of_triplets = 1000, Tc = 1.5):
        print("Generating lookup table for close samples")
        close_sample_lookup = self.generate_close_sample_lookup(Tc)

        # Generate list of triplet containing *indices* of datapoints in dataset
        triplet_indices = []
        ref_indices = list(close_sample_lookup.keys())

        while len(triplet_indices) < nr_of_triplets:
            ref = ref_indices[np.random.randint(len(ref_indices))]

            # Must ensure that the reference sample is not a loner and actually has some close samples
            if len(close_sample_lookup[ref]) < 1:
                continue

            close = np.random.choice(close_sample_lookup[ref])
            far = ref_indices[np.random.randint(len(ref_indices))]

            triplet_indices.append((ref, close, far))

        print("Prepared triplet index list for on-the-fly loading.")

        # Global indices w.r.t. feat_training for each triplet element
        ref_idx = np.array([t[0] for t in triplet_indices], dtype=np.int64)
        close_idx = np.array([t[1] for t in triplet_indices], dtype=np.int64)
        far_idx = np.array([t[2] for t in triplet_indices], dtype=np.int64)
        # Fixed +p next neighbor in training order for the velocity loss; clip to keep indices in [0, n_last].
        ref_pnext_idx = np.minimum(ref_idx + self.p, self.train_samples - 1)

        return OnTheFlyTripletDataset(
            self.feat_train,
            ref_idx,
            close_idx,
            far_idx,
            ref_pnext_idx,
        )

    def generate_validation_triplets(self, Tc=1.5):
        feat_val = self.val_data.tensors[0].cpu().numpy()
        timestamps_true = np.asarray(self.timestamps_validation, dtype=np.float64).reshape(-1)
        n_samples = feat_val.shape[0]
        if n_samples < 3:
            raise ValueError("Validation set needs at least 3 validation samples to build triplets.")

        triplet_indices = []
        all_idcs = np.arange(n_samples, dtype=np.int64)
        for ref_idx in range(n_samples):
            t_ref = timestamps_true[ref_idx]
            left = np.searchsorted(timestamps_true, t_ref - Tc, side='left')
            right = np.searchsorted(timestamps_true, t_ref + Tc, side='right')
            candidates = all_idcs[left:right]
            candidates = candidates[candidates != ref_idx]
            if candidates.size == 0:
                continue
            close_idx = int(np.random.choice(candidates))
            far_idx = int(np.random.choice(all_idcs))
            triplet_indices.append((ref_idx, close_idx, far_idx))

        if len(triplet_indices) == 0:
            raise ValueError("Could not build validation triplets. Increase Tc or verify validation timestamps.")

        ref_idx = np.array([t[0] for t in triplet_indices], dtype=np.int64)
        close_idx = np.array([t[1] for t in triplet_indices], dtype=np.int64)
        far_idx = np.array([t[2] for t in triplet_indices], dtype=np.int64)
        ref_pnext_idx = np.minimum(ref_idx + self.p, n_samples - 1)
        return TensorDataset(
            torch.tensor(feat_val[ref_idx], dtype=torch.float32),
            torch.tensor(feat_val[close_idx], dtype=torch.float32),
            torch.tensor(feat_val[far_idx], dtype=torch.float32),
            torch.tensor(feat_val[ref_pnext_idx], dtype=torch.float32),
            torch.tensor(ref_idx, dtype=torch.long),
            torch.tensor(ref_pnext_idx, dtype=torch.long),
        )
