"""
Fit affine transform parameters A, b that map channel-chart positions to GT positions.

Solves (D=2):
  {A_hat, b_hat} = argmin_{A, b} sum_{n in S} || A g_theta(f^{(n)}) + b - x_tilde^{(n)} ||^2

where S is the set of labeled (finite GT) samples in the selected test split,
g_theta(f^{(n)}) are rows of the payload cc_pos array, and x_tilde^{(n)} are the
corresponding finite rows of the payload pos array.

Note: the transform is fitted on the anchor-vicinity samples of the TEST split, i.e., it
uses the test-set anchor locations and is evaluated on the same samples. This is only used
to align the (triplet-only) baseline chart to real-world coordinates; it is not CSI-only
inference and gives an optimistic error for this baseline.

Writes the transformed positions back into the same offline_eval_payload.pkl under
cc_pos_test_first10_affine or cc_pos_test_subSamp_affine (A, b are not persisted).

Example:
  python fit_affine_transform.py \\
      --payload results/<run>/offline_eval_payload.pkl

  python cc_to_map_overlay.py \\
      --payload results/<run>/offline_eval_payload.pkl \\
      --positions cc_pos_test_first10_affine \\
      --data-path <data_path>
"""

import argparse
import os
import pickle

import numpy as np

# Payload key for the affine-mapped chart, keyed by eval_mode.
AFFINE_CC_KEY = {
    "test_first10": "cc_pos_test_first10_affine",
    "test_subSamp": "cc_pos_test_subSamp_affine",
}


def _load_payload(payload_path):
    with open(payload_path, "rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict):
        raise ValueError("Offline payload must be a dict.")
    return payload


def _resolve_test_arrays(payload):
    """Return (cc_pos, gt_pos, eval_mode) for the payload's active test holdout."""
    eval_mode = payload.get("eval_mode", "test_first10")
    if eval_mode not in {"test_first10", "test_subSamp"}:
        raise ValueError(f"Unknown eval_mode in payload: {eval_mode!r}")

    cc_pos = payload.get(f"cc_pos_{eval_mode}")
    gt_pos = payload.get(f"pos_{eval_mode}")

    if cc_pos is None:
        raise KeyError(f"Payload missing channel-chart positions for eval_mode={eval_mode!r}.")
    if gt_pos is None:
        raise KeyError(f"Payload missing ground-truth positions for eval_mode={eval_mode!r}.")

    cc_pos = np.asarray(cc_pos, dtype=np.float64)
    gt_pos = np.asarray(gt_pos, dtype=np.float64)
    if cc_pos.ndim != 2 or cc_pos.shape[1] != 2:
        raise ValueError(f"cc_pos must have shape (N, 2), got {cc_pos.shape}.")
    if gt_pos.shape != cc_pos.shape:
        raise ValueError(
            f"gt_pos shape {gt_pos.shape} must match cc_pos shape {cc_pos.shape}."
        )
    return cc_pos, gt_pos, eval_mode


def fit_affine_transform(cc_pos, gt_pos):
    """
    Least-squares affine map from channel-chart coords to ground-truth coords.

    Parameters
    ----------
    cc_pos : (N, 2) array
        Embedding / chart positions g_theta(f^{(n)}).
    gt_pos : (N, 2) array
        Ground-truth positions; NaN rows are unlabeled and excluded from S.

    Returns
    -------
    A : (2, 2) ndarray
    b : (2,) ndarray
    labeled_mask : (N,) bool mask for samples in S
    residual_rmse : float
        RMSE of ||A g + b - x|| over labeled samples.
    """
    cc = np.asarray(cc_pos, dtype=np.float64)
    gt = np.asarray(gt_pos, dtype=np.float64)
    if cc.shape != gt.shape or cc.ndim != 2 or cc.shape[1] != 2:
        raise ValueError("cc_pos and gt_pos must both have shape (N, 2).")

    labeled_mask = np.isfinite(gt).all(axis=1) & np.isfinite(cc).all(axis=1)
    n_labeled = int(np.count_nonzero(labeled_mask))
    if n_labeled < 3:
        raise ValueError(
            f"Need at least 3 finite labeled samples to fit a 2D affine transform; got {n_labeled}."
        )

    g = cc[labeled_mask]  # (S, 2)
    x = gt[labeled_mask]  # (S, 2)

    # Solve [g_x, g_y, 1] @ M = x, with M (3, 2) = [A.T; b.T]
    design = np.column_stack([g, np.ones(n_labeled, dtype=np.float64)])  # (S, 3)
    M, _, rank, _ = np.linalg.lstsq(design, x, rcond=None)
    if rank < 3:
        raise ValueError(
            f"Affine design matrix is rank-deficient (rank={rank} < 3); "
            "labeled points may be collinear."
        )

    A = M[:2, :].T  # (2, 2)
    b = M[2, :]  # (2,)
    pred = (A @ g.T).T + b
    residual_rmse = float(np.sqrt(np.mean(np.sum((pred - x) ** 2, axis=1))))
    return A, b, labeled_mask, residual_rmse


def apply_affine_transform(cc_pos, A, b):
    """Apply x_hat = A @ g + b to every row of cc_pos."""
    cc = np.asarray(cc_pos, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).reshape(2)
    return (A @ cc.T).T + b


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fit affine A, b on the finite GT (anchor-vicinity) samples of the test split "
            "and store transformed cc_pos "
            "in the offline payload (for cc_to_map_overlay.py)"
        )
    )
    parser.add_argument(
        "--payload",
        type=str,
        required=True,
        help="Path to offline_eval_payload.pkl",
    )
    args = parser.parse_args()

    payload_path = os.path.abspath(args.payload)
    payload = _load_payload(payload_path)
    cc_pos, gt_pos, eval_mode = _resolve_test_arrays(payload)

    A, b, labeled_mask, residual_rmse = fit_affine_transform(cc_pos, gt_pos)
    cc_pos_affine = apply_affine_transform(cc_pos, A, b)
    n_total = cc_pos.shape[0]
    n_labeled = int(np.count_nonzero(labeled_mask))
    labeled_frac = n_labeled / n_total if n_total else 0.0

    print(f"eval_mode: {eval_mode}")
    print(f"samples: N={n_total}, |S|={n_labeled} ({100.0 * labeled_frac:.2f}% labeled)")
    print(f"residual RMSE on S: {residual_rmse:.6g} m")
    print("A =")
    print(A)
    print("b =")
    print(b)

    err = np.linalg.norm(cc_pos_affine[labeled_mask] - gt_pos[labeled_mask], axis=1)
    print(
        f"localization after affine on S: "
        f"mean={float(np.mean(err)):.4g} m, "
        f"median={float(np.median(err)):.4g} m, "
        f"p95={float(np.percentile(err, 95)):.4g} m"
    )

    out_key = AFFINE_CC_KEY[eval_mode]
    payload[out_key] = cc_pos_affine
    with open(payload_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Updated payload with {out_key}: {payload_path}")


if __name__ == "__main__":
    main()
