#!/usr/bin/env python3
"""
Overlay channel-chart positions on an environment map PNG.

Reads offline_eval_payload.pkl from a results folder, maps meter coordinates to map
pixels via a similarity transform (uniform scale, rotation, translation) fitted from
calibration point pairs. Real-world y (up) is negated to match image y (down) before
the transform is computed or applied.

By default two PNGs are written: the original overlay and a copy whose map is rotated
90° counter-clockwise. Meter-scale labels and anchor triangles stay page-upright
(90° clockwise relative to the rotated map). Use --orientation original|rot90ccw|both.

Example:
  python cc_to_map_overlay.py --payload results/<run>/offline_eval_payload.pkl \\
      --positions cc_pos_test_first10 --data-path <data_path>
"""
import argparse
import json
import os
import pickle
import sys

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from helper import get_config_path

# Files in the config directory next to the dataset.
MAP_FILE = "hallway_map_clean.png"
CALIBRATION_FILE = "hallway_map_calibration.json"
ANC_POS_FILE = "caez-wifi-hallway-proximity-labels.json"

AXIS_FONT = "serif"
AXIS_SERIF_FONTS = ["Times New Roman", "STIXGeneral", "Nimbus Roman No9 L", "DejaVu Serif"]
AXIS_TICK_FONTSIZE = 40
AXIS_LABEL_FONTSIZE = 52
AXIS_TICK_STEP_M = 10.0
AXIS_X_TICK_MIN_M = -10.0
AXIS_X_TICK_MAX_M = 65.0
AXIS_Y_TICK_MIN_M = -45.0
AXIS_Y_TICK_MAX_M = 0.0
AXIS_TICK_WIDTH = 3.0
AXIS_TICK_LENGTH = 10.0
GRAY_SCATTER_ALPHA = 0.35


POSITION_SPECS = {
    "cc_pos_test_subSamp": {
        "cc_key": "cc_pos_test_subSamp",
        "rgb_key": "rgb_test_subSamp",
        "gt_key": "pos_test_subSamp",
        "valid_mask_key": "valid_pos_mask_test_subSamp",
        "plot_stem": "channel_chart_test_subSamp",
    },
    "cc_pos_test_subSamp_affine": {
        "cc_key": "cc_pos_test_subSamp_affine",
        "rgb_key": "rgb_test_subSamp",
        "gt_key": "pos_test_subSamp",
        "valid_mask_key": "valid_pos_mask_test_subSamp",
        "plot_stem": "channel_chart_test_subSamp_affine",
    },
    "cc_pos_test_first10": {
        "cc_key": "cc_pos_test_first10",
        "rgb_key": "rgb_test_first10",
        "gt_key": "pos_test_first10",
        "valid_mask_key": "valid_pos_mask_test_first10",
        "plot_stem": "channel_chart_test_first10",
    },
    "cc_pos_test_first10_affine": {
        "cc_key": "cc_pos_test_first10_affine",
        "rgb_key": "rgb_test_first10",
        "gt_key": "pos_test_first10",
        "valid_mask_key": "valid_pos_mask_test_first10",
        "plot_stem": "channel_chart_test_first10_affine",
    },
}


def _load_payload(payload_path):
    with open(payload_path, "rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict):
        raise ValueError("Offline payload must be a dict.")
    return payload


def _load_calibration(calibration_path):
    with open(calibration_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    pts_real = np.asarray(data["pts_real"], dtype=np.float64)
    pts_pixel = np.asarray(data["pts_pixel"], dtype=np.float64)
    if pts_real.shape != pts_pixel.shape or pts_real.ndim != 2 or pts_real.shape[1] != 2:
        raise ValueError("Calibration must define pts_real and pts_pixel as matching Nx2 arrays.")
    if pts_real.shape[0] < 2:
        raise ValueError("Calibration needs at least 2 point pairs for a similarity transform.")
    return pts_real, pts_pixel


def _real_world_to_transform_coords(positions):
    """Flip real-world y (up) to image y (down) before fitting/applying the transform."""
    positions = np.asarray(positions, dtype=np.float64)
    out = positions.copy()
    out[:, 1] *= -1.0
    return out


def _resolve_positions(payload, position_key, payload_path, anc_pos_path=None):
    if position_key not in POSITION_SPECS:
        raise ValueError(
            f"Unknown --positions {position_key!r}; choose from {sorted(POSITION_SPECS)}"
        )
    spec = POSITION_SPECS[position_key]
    cc_pos = payload.get(spec["cc_key"])
    if cc_pos is None:
        if position_key in {"cc_pos_test_first10_affine", "cc_pos_test_subSamp_affine"}:
            print(
                f"Payload does not contain {position_key}. "
                "Run fit_affine_transform.py on this payload first:\n"
                f"  python fit_affine_transform.py --payload {payload_path}",
                file=sys.stderr,
            )
            raise SystemExit(1)
        raise KeyError(f"Payload has no array for position key {position_key!r}.")
    cc_pos = np.asarray(cc_pos, dtype=np.float64)
    if cc_pos.ndim != 2 or cc_pos.shape[1] != 2:
        raise ValueError(f"{position_key} must have shape (N, 2), got {cc_pos.shape}.")

    gt_positions = payload[spec["gt_key"]]
    valid_mask = payload.get(spec["valid_mask_key"])
    rgb = np.asarray(payload[spec["rgb_key"]], dtype=np.float64)
    if rgb.shape != (cc_pos.shape[0], 3):
        raise ValueError(f"RGB colors must have shape ({cc_pos.shape[0]}, 3).")

    scatter_mask = np.isfinite(cc_pos).all(axis=1)
    gray_mask = _gray_gt_mask(gt_positions, valid_mask, cc_pos.shape[0]) & scatter_mask

    anc_positions = _resolve_anc_positions(payload, anc_pos_path=anc_pos_path)
    anc_position_colors = _anc_colors_for_split(
        anc_positions, gt_positions, rgb, valid_mask
    )

    return {
        "cc_pos": cc_pos,
        "rgb": rgb,
        "scatter_mask": scatter_mask,
        "gray_mask": gray_mask,
        "plot_stem": spec["plot_stem"],
        "gt_positions": gt_positions,
        "valid_mask": valid_mask,
        "anc_positions": anc_positions,
        "anc_position_colors": anc_position_colors,
    }


def _extract_xy_from_proximity_json_dict(pos_dict):
    """Unique (x, y) from proximity-label entries [id, x, y, ...]."""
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


def _load_anc_positions_from_json(anc_pos_path):
    with open(anc_pos_path, "r", encoding="utf-8") as f:
        anc_json = json.load(f)
    if not isinstance(anc_json, dict) or "anc-pos" not in anc_json:
        raise ValueError(f'{anc_pos_path!r} must contain an "anc-pos" object.')
    anc_xy = _extract_xy_from_proximity_json_dict(anc_json.get("anc-pos", {}))
    if anc_xy.shape[0] == 0:
        raise ValueError(f"No anchor positions found in {anc_pos_path!r}.")
    return anc_xy


def _resolve_anc_positions(payload, anc_pos_path=None):
    """Prefer payload anc_positions; else load from proximity-label JSON if given."""
    anc_positions = payload.get("anc_positions")
    if anc_positions is not None:
        anc_arr = np.asarray(anc_positions, dtype=np.float64)
        if anc_arr.size > 0:
            return anc_arr
    if anc_pos_path is not None:
        anc_xy = _load_anc_positions_from_json(anc_pos_path)
        print(f"Loaded {anc_xy.shape[0]} anchor positions from {anc_pos_path}")
        return anc_xy
    return None


def _anc_colors_for_split(anc_positions, gt_positions, rgb, valid_mask):
    """Color anchor triangles from GT on this split; gray when no matching sample."""
    if anc_positions is None or len(anc_positions) == 0:
        return None
    anc_positions = np.asarray(anc_positions, dtype=np.float64)
    grey = np.array([0.6, 0.6, 0.6], dtype=np.float64)
    if gt_positions is None:
        return np.tile(grey, (anc_positions.shape[0], 1))
    gt_pos = np.asarray(gt_positions, dtype=np.float64)
    gt_valid = np.isfinite(gt_pos).all(axis=1)
    if valid_mask is not None:
        gt_valid = gt_valid & np.asarray(valid_mask, dtype=bool)
    rgb = np.asarray(rgb, dtype=np.float64)
    color_map = {tuple(gt_pos[i]): rgb[i] for i in np.where(gt_valid)[0]}
    return np.array([color_map.get(tuple(p), grey) for p in anc_positions], dtype=np.float64)


def _gray_gt_mask(gt_positions, valid_mask, n_samples):
    """True for samples without finite ground-truth (plotted in gray)."""
    if gt_positions is None:
        return np.ones(n_samples, dtype=bool)
    gt_pos = np.asarray(gt_positions, dtype=np.float64)
    gray = ~np.isfinite(gt_pos).all(axis=1)
    if valid_mask is not None:
        gray = gray | ~np.asarray(valid_mask, dtype=bool)
    return gray


def get_similarity_transform(src_pts, dst_pts):
    """
    Return least-squares similarity transform mapping src -> dst.

    Allows only uniform scaling, rotation, and translation (no shear or independent
    X/Y scaling). With more than two point pairs, errors are distributed across all
    anchors instead of forcing an exact affine fit.

    Returns:
        matrix: (2, 3) transform [x'; y'] = matrix[:2,:2] @ [x,y] + matrix[:,2]
        scale: uniform scale factor (same for x and y)
        rotation_rad: rotation angle in radians (CCW, mathematical convention)
        translation: (2,) translation vector
    """
    src_pts = np.asarray(src_pts, dtype=np.float64)
    dst_pts = np.asarray(dst_pts, dtype=np.float64)
    if src_pts.shape != dst_pts.shape:
        raise ValueError("src_pts and dst_pts must have the same shape.")
    if src_pts.ndim != 2 or src_pts.shape[1] != 2:
        raise ValueError("src_pts and dst_pts must be (N, 2).")
    if src_pts.shape[0] < 2:
        raise ValueError("Need at least 2 point pairs for a similarity transform.")

    src_mean = src_pts.mean(axis=0)
    dst_mean = dst_pts.mean(axis=0)
    src_c = src_pts - src_mean
    dst_c = dst_pts - dst_mean

    h = src_c.T @ dst_c
    u, _, vt = np.linalg.svd(h)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T

    var_src = float(np.sum(src_c * src_c))
    scale = float(np.trace(rotation @ h) / var_src) if var_src > 0.0 else 1.0
    translation = dst_mean - scale * (rotation @ src_mean)
    rotation_rad = float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:2, :2] = scale * rotation
    matrix[:, 2] = translation
    return matrix, scale, rotation_rad, translation


def print_similarity_transform(matrix, scale, rotation_rad, translation, src_pts, dst_pts):
    rotation_deg = float(np.degrees(rotation_rad))
    pred = real_to_pixel(src_pts, matrix)
    residuals = np.linalg.norm(pred - dst_pts, axis=1)
    print("Similarity transform (real-world meters -> map pixels):")
    print(f"  uniform scale: {scale:.6g} px/m")
    print(f"  rotation: {rotation_deg:.4g} deg")
    print(f"  translation: tx={translation[0]:.6g} px, ty={translation[1]:.6g} px")
    print("  matrix (2x3):")
    for row in matrix:
        print(f"    [{row[0]:.6g}  {row[1]:.6g}  {row[2]:.6g}]")
    print(
        "  calibration residual: "
        f"mean={float(np.mean(residuals)):.4g} px, "
        f"max={float(np.max(residuals)):.4g} px"
    )


def real_to_pixel(positions_real, transformation_matrix):
    positions_real = np.asarray(positions_real, dtype=np.float64)
    ones = np.ones((positions_real.shape[0], 1), dtype=np.float64)
    positions_real_3d = np.hstack([positions_real, ones])
    return transformation_matrix.dot(positions_real_3d.T).T


def _pixel_to_real_world(pixel_xy, transformation_matrix):
    """Invert the similarity transform and undo the real-world y-flip."""
    pixel_xy = np.asarray(pixel_xy, dtype=np.float64)
    linear = transformation_matrix[:2, :2]
    translation = transformation_matrix[:, 2]
    scale = float(np.linalg.norm(linear[:, 0]))
    if scale <= 0.0:
        scale = 1.0
    rotation = linear / scale
    transform_coords = (rotation.T @ (pixel_xy - translation).T).T / scale
    real_world = transform_coords.copy()
    real_world[:, 1] *= -1.0
    return real_world


def _real_world_to_pixel(real_xy, transformation_matrix):
    return real_to_pixel(_real_world_to_transform_coords(real_xy), transformation_matrix)


def _pixel_rot90_ccw_matrix(orig_width):
    """Affine map for a 90° CCW image rotation: (x, y) -> (y, width - x)."""
    return np.array(
        [[0.0, 1.0, 0.0], [-1.0, 0.0, float(orig_width)]],
        dtype=np.float64,
    )


def _compose_pixel_rot90_ccw(transformation_matrix, orig_width):
    """Apply a 90° CCW pixel rotation after the real-world -> pixel similarity."""
    t_orig = np.vstack([np.asarray(transformation_matrix, dtype=np.float64), [0.0, 0.0, 1.0]])
    t_rot = np.vstack([_pixel_rot90_ccw_matrix(orig_width), [0.0, 0.0, 1.0]])
    return (t_rot @ t_orig)[:2, :]


def _rotated_overlay_path(output_path):
    root, ext = os.path.splitext(output_path)
    return f"{root}_rot90ccw{ext or '.png'}"


def _ticks_every_meters(min_val, max_val, step=AXIS_TICK_STEP_M):
    start = step * np.ceil(min_val / step)
    if start > max_val:
        return np.array([], dtype=np.float64)
    return np.arange(start, max_val + 1e-9, step)


def _configure_times_like_font():
    plt.rcParams["font.family"] = AXIS_FONT
    plt.rcParams["font.serif"] = AXIS_SERIF_FONTS
    plt.rcParams["mathtext.fontset"] = "stix"


def _setup_meter_axes(ax, transformation_matrix, fig_w, fig_h, rot90_ccw=False):
    x_ticks_m = _ticks_every_meters(AXIS_X_TICK_MIN_M, AXIS_X_TICK_MAX_M)
    y_ticks_m = _ticks_every_meters(AXIS_Y_TICK_MIN_M, AXIS_Y_TICK_MAX_M)

    bottom_m = _pixel_to_real_world(np.array([[0.0, fig_h], [fig_w, fig_h]], dtype=np.float64), transformation_matrix)
    left_m = _pixel_to_real_world(np.array([[0.0, 0.0], [0.0, fig_h]], dtype=np.float64), transformation_matrix)

    x_tick_pos = []
    x_tick_labels = []
    y_tick_pos = []
    y_tick_labels = []
    if rot90_ccw:
        # After 90° CCW, real-world y varies along the plot x-axis and real-world x
        # along the plot y-axis. Keep tick *numbers* upright (90° CW vs the map).
        x_ref = float(np.mean(bottom_m[:, 0]))
        y_ref = float(np.mean(left_m[:, 1]))
        for y_m in y_ticks_m:
            pixel = _real_world_to_pixel(np.array([[x_ref, y_m]], dtype=np.float64), transformation_matrix)[0]
            x_tick_pos.append(float(pixel[0]))
            x_tick_labels.append(f"{y_m:g}")
        for x_m in x_ticks_m:
            pixel = _real_world_to_pixel(np.array([[x_m, y_ref]], dtype=np.float64), transformation_matrix)[0]
            y_tick_pos.append(float(pixel[1]))
            y_tick_labels.append(f"{x_m:g}")
    else:
        y_ref = float(np.mean(bottom_m[:, 1]))
        x_ref = float(np.mean(left_m[:, 0]))
        for x_m in x_ticks_m:
            pixel = _real_world_to_pixel(np.array([[x_m, y_ref]], dtype=np.float64), transformation_matrix)[0]
            x_tick_pos.append(float(pixel[0]))
            x_tick_labels.append(f"{x_m:g}")
        for y_m in y_ticks_m:
            pixel = _real_world_to_pixel(np.array([[x_ref, y_m]], dtype=np.float64), transformation_matrix)[0]
            y_tick_pos.append(float(pixel[1]))
            y_tick_labels.append(f"{y_m:g}")

    ax.set_xticks(x_tick_pos)
    ax.set_xticklabels(x_tick_labels)
    ax.set_yticks(y_tick_pos)
    ax.set_yticklabels(y_tick_labels)
    if x_tick_pos:
        ax.set_xlim(min(0.0, min(x_tick_pos)), max(fig_w, max(x_tick_pos)))
    if y_tick_pos:
        ax.set_ylim(max(fig_h, max(y_tick_pos)), min(0.0, min(y_tick_pos)))
    ax.set_xlabel("[m]", fontsize=AXIS_LABEL_FONTSIZE, fontfamily=AXIS_FONT)
    ax.set_ylabel("[m]", fontsize=AXIS_LABEL_FONTSIZE, fontfamily=AXIS_FONT)
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=AXIS_TICK_FONTSIZE,
        pad=10,
        width=AXIS_TICK_WIDTH,
        length=AXIS_TICK_LENGTH,
    )
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily(AXIS_FONT)
    for side in ("bottom", "left"):
        ax.spines[side].set_linewidth(1.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def overlay_positions_on_map(
    map_image,
    positions_real,
    colors,
    scatter_mask,
    transformation_matrix,
    point_size=5.0,
    alpha=0.85,
    gray_mask=None,
    anc_positions=None,
    anc_position_colors=None,
    anc_marker_size=800.0,
    rot90_ccw=False,
):
    scatter_mask = np.asarray(scatter_mask, dtype=bool)
    if gray_mask is None:
        gray_mask = np.zeros(positions_real.shape[0], dtype=bool)
    else:
        gray_mask = np.asarray(gray_mask, dtype=bool) & scatter_mask
    colored_mask = scatter_mask & ~gray_mask

    map_image = np.asarray(map_image)
    orig_w = map_image.shape[1]
    if rot90_ccw:
        map_image = np.rot90(map_image, k=1)
        transformation_matrix = _compose_pixel_rot90_ccw(transformation_matrix, orig_w)

    fig_h, fig_w = map_image.shape[0], map_image.shape[1]
    _configure_times_like_font()
    fig, ax = plt.subplots(figsize=(fig_w / 100.0, fig_h / 100.0), dpi=100)
    ax.imshow(map_image, origin="upper")
    if np.any(gray_mask):
        gray_pixel = real_to_pixel(positions_real[gray_mask], transformation_matrix)
        ax.scatter(
            gray_pixel[:, 0],
            gray_pixel[:, 1],
            c=colors[gray_mask],
            s=point_size,
            linewidths=0,
            alpha=GRAY_SCATTER_ALPHA,
            zorder=4,
        )
    if np.any(colored_mask):
        colored_pixel = real_to_pixel(positions_real[colored_mask], transformation_matrix)
        ax.scatter(
            colored_pixel[:, 0],
            colored_pixel[:, 1],
            c=colors[colored_mask],
            s=point_size,
            linewidths=0,
            alpha=alpha,
            zorder=5,
        )
    if anc_positions is not None and len(anc_positions) > 0:
        anc_positions = np.asarray(anc_positions, dtype=np.float64)
        anc_finite = np.isfinite(anc_positions).all(axis=1)
        anc_positions = anc_positions[anc_finite]
        if anc_positions.shape[0] > 0:
            if anc_position_colors is None:
                grey = np.array([0.6, 0.6, 0.6], dtype=np.float64)
                triangle_colors = np.tile(grey, (anc_positions.shape[0], 1))
            else:
                triangle_colors = np.asarray(anc_position_colors, dtype=np.float64)[anc_finite]
            anc_pixel = real_to_pixel(anc_positions, transformation_matrix)
            # "^" points up on the page. If the marker rotated with a 90° CCW map
            # it would point left; a 90° CW compensation keeps it pointing up.
            ax.scatter(
                anc_pixel[:, 0],
                anc_pixel[:, 1],
                marker="^",
                s=anc_marker_size,
                c=triangle_colors,
                edgecolors="black",
                linewidths=0.5,
                zorder=6,
            )
    ax.set_xlim(0, fig_w)
    ax.set_ylim(fig_h, 0)
    _setup_meter_axes(ax, transformation_matrix, fig_w, fig_h, rot90_ccw=rot90_ccw)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description="Overlay channel-chart positions on an environment map")
    parser.add_argument(
        "--payload",
        type=str,
        required=True,
        help="Path to offline_eval_payload.pkl in a results folder",
    )
    parser.add_argument(
        "--positions",
        type=str,
        default="cc_pos_test_subSamp",
        choices=sorted(POSITION_SPECS),
        help="Which CC position array to overlay (default: cc_pos_test_subSamp)",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help=(
            "Directory containing the dataset; the map PNG, its calibration JSON and the "
            "anchor-location JSON are read from its config directory (see helper.get_config_path)"
        ),
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=120.0,
        help="Scatter marker size (default: 100)",
    )
    parser.add_argument(
        "--center-marker-size",
        type=float,
        default=1000.0,
        help="Anchor position triangle marker size (default: 800)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output PNG path (default: <run_dir>/<plot_stem>_map_overlay.png)",
    )
    parser.add_argument(
        "--orientation",
        type=str,
        default="both",
        choices=("original", "rot90ccw", "both"),
        help="Map orientation: original, 90° counter-clockwise (labels and "
        "anchor triangles stay upright), or both output PNGs (default: both)",
    )
    args = parser.parse_args()

    payload_path = os.path.abspath(args.payload)
    payload = _load_payload(payload_path)
    run_results_path = os.path.dirname(payload_path)

    config_path = os.path.abspath(get_config_path(args.data_path))
    # Anchor JSON is only used for triangle markers when the payload has no anc_positions (e.g. unsupervised runs).
    anc_pos_path = os.path.join(config_path, ANC_POS_FILE)
    plot_data = _resolve_positions(
        payload, args.positions, payload_path, anc_pos_path=anc_pos_path
    )

    calibration_path = os.path.join(config_path, CALIBRATION_FILE)
    pts_real, pts_pixel = _load_calibration(calibration_path)
    pts_real_tf = _real_world_to_transform_coords(pts_real)
    transformation_matrix, scale, rotation_rad, translation = get_similarity_transform(
        pts_real_tf, pts_pixel
    )
    print_similarity_transform(
        transformation_matrix, scale, rotation_rad, translation, pts_real_tf, pts_pixel
    )

    map_path = os.path.join(config_path, MAP_FILE)
    map_image = mpimg.imread(map_path)

    anc_positions = plot_data["anc_positions"]
    if anc_positions is not None:
        anc_positions = _real_world_to_transform_coords(anc_positions)

    cc_pos_tf = _real_world_to_transform_coords(plot_data["cc_pos"])
    default_out = os.path.join(run_results_path, f"{plot_data['plot_stem']}_map_overlay.png")
    base_out = args.output or default_out
    orientations = []
    if args.orientation in ("original", "both"):
        orientations.append((False, base_out))
    if args.orientation in ("rot90ccw", "both"):
        if args.orientation == "rot90ccw" and args.output:
            rotated_path = args.output
        else:
            rotated_path = _rotated_overlay_path(base_out)
        orientations.append((True, rotated_path))

    overlay_kwargs = dict(
        map_image=map_image,
        positions_real=cc_pos_tf,
        colors=plot_data["rgb"],
        scatter_mask=plot_data["scatter_mask"],
        transformation_matrix=transformation_matrix,
        point_size=args.point_size,
        gray_mask=plot_data["gray_mask"],
        anc_positions=anc_positions,
        anc_position_colors=plot_data.get("anc_position_colors"),
        anc_marker_size=args.center_marker_size,
    )
    for rot90_ccw, path in orientations:
        fig = overlay_positions_on_map(**overlay_kwargs, rot90_ccw=rot90_ccw)
        fig.savefig(path, format="png", bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print(f"Wrote map scatter overlay: {path}")


if __name__ == "__main__":
    main()
