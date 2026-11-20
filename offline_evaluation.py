import argparse
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np

GRAY_SCATTER_ALPHA = 0.35


def _gt_valid_mask(gt_positions, valid_mask=None):
    gt_pos = np.asarray(gt_positions)
    gt_valid = np.isfinite(gt_pos).all(axis=1)
    if valid_mask is not None:
        gt_valid = gt_valid & np.asarray(valid_mask, dtype=bool)
    return gt_valid


def compute_localization_errors(cc_pos, gt_positions, valid_mask=None):
    """Return (mean, median, p95) Euclidean localization errors in meters, or None if undefined."""
    cc = np.asarray(cc_pos, dtype=np.float64)
    gt = np.asarray(gt_positions, dtype=np.float64)
    if cc.shape != gt.shape or cc.ndim != 2:
        return None
    finite = np.isfinite(gt).all(axis=1) & np.isfinite(cc).all(axis=1)
    if valid_mask is not None:
        finite = finite & np.asarray(valid_mask, dtype=bool)
    if not np.any(finite):
        return None
    err = np.linalg.norm(cc[finite] - gt[finite], axis=1)
    return float(np.mean(err)), float(np.median(err)), float(np.percentile(err, 95))


def compute_cc_error_stats_line(cc_pos, gt_positions, valid_mask=None):
    """Format mean/median/p95 errors over all samples with finite GT (anchor-vicinity samples)."""
    stats = compute_localization_errors(cc_pos, gt_positions, valid_mask=valid_mask)
    if stats is None:
        return None
    n = int(np.count_nonzero(_gt_valid_mask(gt_positions, valid_mask) & np.isfinite(np.asarray(cc_pos)).all(axis=1)))
    mean_err, median_err, p95_err = stats
    return (
        f"Mean err={mean_err:.4g} m |  Median err={median_err:.4g} m  "
        f"|  95%ile err={p95_err:.4g} m  (N={n})"
    )


def plot_colorized(
    positions,
    results_path,
    gt_positions,
    title="positions_plot",
    add_text=None,
    anc_positions=None,
    valid_mask=None,
    point_colors=None,
):
    rgb_values = np.asarray(point_colors, dtype=np.float64)
    if rgb_values.shape != (positions.shape[0], 3):
        raise ValueError("point_colors must have shape (N, 3), aligned with positions.")

    gt_valid = _gt_valid_mask(gt_positions, valid_mask)

    fig = plt.figure(figsize=(8, 7))
    if title is not None:
        plt.suptitle(title, fontsize=16)
    if add_text is not None:
        fig.text(0.5, 0.92, add_text, fontsize=11, ha="center", va="top")
    if np.any(~gt_valid):
        plt.scatter(
            positions[~gt_valid, 0],
            positions[~gt_valid, 1],
            c=rgb_values[~gt_valid],
            s=5,
            alpha=GRAY_SCATTER_ALPHA,
            zorder=3,
        )
    if np.any(gt_valid):
        plt.scatter(
            positions[gt_valid, 0],
            positions[gt_valid, 1],
            c=rgb_values[gt_valid],
            s=5,
            zorder=4,
        )
    if anc_positions is not None and len(anc_positions) > 0:
        anc_positions = np.asarray(anc_positions, dtype=np.float64)
        gt_pos = np.asarray(gt_positions)
        color_map = {tuple(gt_pos[i]): rgb_values[i] for i in np.where(gt_valid)[0]}
        grey = np.array([0.6, 0.6, 0.6], dtype=np.float64)
        anc_colors = np.array([color_map.get(tuple(p), grey) for p in anc_positions], dtype=np.float64)
        plt.scatter(
            anc_positions[:, 0],
            anc_positions[:, 1],
            marker="^",
            s=80,
            c=anc_colors,
            edgecolors="black",
            linewidths=0.5,
            label="Anchor positions",
            zorder=5,
        )
        plt.legend(loc="best", fontsize=8)
    # Keep x/y units visually identical so geometry is not distorted.
    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlabel("[m]")
    plt.ylabel("[m]")
    plt.grid()
    plt.savefig(results_path + title + ".png", format="png")
    plt.close(fig)


def _load_payload(payload_path):
    with open(payload_path, "rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict):
        raise ValueError("Offline payload must be a dict.")
    return payload


### ------------- ###
### Main function ###
### ------------- ###
def main():
    parser = argparse.ArgumentParser(description="Offline evaluation and plotting for channel-charting runs")
    parser.add_argument(
        "--payload",
        type=str,
        required=True,
        help="Path to offline_eval_payload.pkl",
    )
    args = parser.parse_args()

    payload_path = os.path.abspath(args.payload)
    payload = _load_payload(payload_path)
    run_results_path = os.path.dirname(payload_path)
    if not run_results_path.endswith(os.sep):
        run_results_path += os.sep

    eval_mode = payload.get("eval_mode", "test_first10")
    if eval_mode == "test_first10":
        test_title = "Test set first 10 minutes"
    elif eval_mode == "test_subSamp":
        test_title = "Test set random subsample holdout"
    else:
        raise ValueError(f"Unknown eval_mode in payload: {eval_mode!r}")
    chart_title = f"channel_chart_{eval_mode}"
    cc_pos_test = payload[f"cc_pos_{eval_mode}"]
    pos_test = payload[f"pos_{eval_mode}"]
    valid_pos_mask_test = payload[f"valid_pos_mask_{eval_mode}"]
    rgb_test = payload[f"rgb_{eval_mode}"]
    anc_positions = payload.get("anc_positions")

    metrics_test_txt = compute_cc_error_stats_line(cc_pos_test, pos_test, valid_pos_mask_test)
    if metrics_test_txt is None:
        metrics_test_txt = f"{eval_mode} run w/o metrics"
    else:
        metrics_test_txt = f"{test_title}\n{metrics_test_txt}"
    print(metrics_test_txt)

    # 1) GT positions overview (train split)
    plot_colorized(
        payload["pos_train"],
        run_results_path,
        gt_positions=payload["pos_train"],
        title="gt_positions",
        valid_mask=payload["valid_pos_mask_train"],
        point_colors=payload["rgb_train"],
    )

    # 2) Channel chart for the active test split
    plot_colorized(
        cc_pos_test,
        run_results_path,
        gt_positions=pos_test,
        title=chart_title,
        add_text=metrics_test_txt,
        anc_positions=anc_positions,
        valid_mask=valid_pos_mask_test,
        point_colors=rgb_test,
    )

    print(f"Offline evaluation finished. Outputs in: {run_results_path}")


if __name__ == "__main__":
    main()
