"""
Build the windowed CSI dataset (.npz) of the paper from the raw measurement files.

Input layout (one measurement folder):
  <measurement_folder>/
      ap1/take1.h5, ap2/take1.h5, ...   uplink CSI per AP (HDF5 group "frames")
      <start>_qr_scans.csv              anchor-visit log of qr_code_anchor_app

Steps:
  1. The CSI frames of all APs are binned into windows of --window-len seconds on a
     common time grid. Each window is one CSI sample n of the paper; per AP it holds
     the frames received within the window (possibly none).
  2. Each window center t is labeled with the anchor location of the QR scan at
     time t_anc if t_anc - T^a <= t <= t_anc (anchor-vicinity set A_m, with
     T^a = --anchor-window). All other windows are labeled NaN.

CSI is read in two passes so a full take never sits in RAM twice:
  1. Read timestamps only, build the shared window grid, and preallocate bins.
  2. Stream each HDF5 take in frame chunks and scatter samples into that grid.

Output NPZ:
  csi_bins[n, b]          complex64 (K, A, W)   CSI frames of AP b in window n
  timestamp_bins[n, b]    float64 (K,)          their timestamps (Unix time, s)
  snr_bins[n, b]          float32 (K, A)        their per-antenna SNR
  samples_per_bin[n, b]   int64                 number of frames K
  timestamps[n]           float64               window center (Unix time, s)
  pos[n]                  float64 (2,)          anchor location (x, y), or NaN
  window_len, grid_start_timestamp, ap_numbers, orig_nof_samples_per_ap,
  gt_source_file, gt_mode                       metadata

Example (reproduces caez-wifi-hallway-proximity-labels.npz):
  python make_wifi_dataset.py <path>/caez-wifi-hallway-proximity-labels
"""

import argparse
import csv
import re
from pathlib import Path

import h5py
import numpy as np


DEFAULT_WINDOW_LEN = 0.05
DEFAULT_ANCHOR_WINDOW = 1.0
DEFAULT_READ_CHUNK_FRAMES = 8192
TIMESTAMP_US_TO_S = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the windowed multi-AP CSI dataset from HDF5 takes and a QR scan log."
    )
    parser.add_argument(
        "measurement_folder",
        type=str,
        help="Folder that contains the ap1, ap2, ... folders and the *_qr_scans.csv log.",
    )
    parser.add_argument(
        "--window-len",
        type=float,
        default=DEFAULT_WINDOW_LEN,
        help=f"Window length in seconds (default: {DEFAULT_WINDOW_LEN}).",
    )
    parser.add_argument(
        "--anchor-window",
        type=float,
        default=DEFAULT_ANCHOR_WINDOW,
        help=(
            "T^a in seconds: windows centered at most T^a before a QR scan are labeled "
            f"with its anchor location (default: {DEFAULT_ANCHOR_WINDOW})."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Optional output .npz path. Default: "
            "<current_working_directory>/<measurement_folder name>.npz"
        ),
    )
    return parser.parse_args()


def read_take_timestamps_and_shape(
    h5_path: Path,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    with h5py.File(h5_path, "r") as f:
        frames = f["frames"]
        # Raw frame timestamps are stored in microseconds.
        timestamps = np.asarray(frames["timestamp"]).astype(np.float64) * TIMESTAMP_US_TO_S
        csi_shape = tuple(int(v) for v in frames["csi_real"].shape)
    if timestamps.shape[0] != csi_shape[0]:
        raise ValueError(
            f"CSI sample count mismatch in {h5_path}: "
            f"csi.shape[0]={csi_shape[0]} != n_samples={timestamps.shape[0]}"
        )
    return timestamps, csi_shape


def iter_take_csi_chunks(h5_path: Path, chunk_frames: int):
    with h5py.File(h5_path, "r") as f:
        frames = f["frames"]
        real_ds, imag_ds, snr_ds = frames["csi_real"], frames["csi_imag"], frames["snr"]
        n_samples = int(real_ds.shape[0])
        for start in range(0, n_samples, chunk_frames):
            stop = min(start + chunk_frames, n_samples)
            yield (
                start,
                stop,
                np.asarray(real_ds[start:stop]),
                np.asarray(imag_ds[start:stop]),
                np.asarray(snr_ds[start:stop]).astype(np.float32),
            )


def count_samples_per_bin(
    timestamps: np.ndarray, t_start: float, window_len: float, n_intervals: int
) -> np.ndarray:
    bin_ids = ((timestamps - t_start) // window_len).astype(np.int64)
    valid = (bin_ids >= 0) & (bin_ids < n_intervals)
    return np.bincount(bin_ids[valid], minlength=n_intervals).astype(np.int64)


def allocate_window_bins(
    samples_per_bin: np.ndarray, n_antennas: int, n_subcarriers: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_intervals, n_aps = samples_per_bin.shape
    csi_bins = np.empty((n_intervals, n_aps), dtype=object)
    timestamp_bins = np.empty((n_intervals, n_aps), dtype=object)
    snr_bins = np.empty((n_intervals, n_aps), dtype=object)

    # One contiguous store per AP; each bin is a view into it.
    for ap_idx in range(n_aps):
        n_ap_samples = int(samples_per_bin[:, ap_idx].sum())
        csi_store = np.empty((n_ap_samples, n_antennas, n_subcarriers), dtype=np.complex64)
        ts_store = np.empty((n_ap_samples,), dtype=np.float64)
        snr_store = np.empty((n_ap_samples, n_antennas), dtype=np.float32)
        offset = 0
        for i in range(n_intervals):
            n_bin = int(samples_per_bin[i, ap_idx])
            csi_bins[i, ap_idx] = csi_store[offset:offset + n_bin]
            timestamp_bins[i, ap_idx] = ts_store[offset:offset + n_bin]
            snr_bins[i, ap_idx] = snr_store[offset:offset + n_bin]
            offset += n_bin

    return csi_bins, timestamp_bins, snr_bins


def scatter_chunk_into_bins(
    timestamps: np.ndarray,
    csi_real: np.ndarray,
    csi_imag: np.ndarray,
    snr: np.ndarray,
    t_start: float,
    window_len: float,
    n_intervals: int,
    ap_idx: int,
    csi_bins: np.ndarray,
    timestamp_bins: np.ndarray,
    snr_bins: np.ndarray,
    fill_idx: np.ndarray,
) -> None:
    bin_ids = ((timestamps - t_start) // window_len).astype(np.int64)
    for b in np.unique(bin_ids):
        b_int = int(b)
        if b_int < 0 or b_int >= n_intervals:
            continue
        mask = bin_ids == b_int
        n = int(np.count_nonzero(mask))
        k0 = int(fill_idx[b_int, ap_idx])
        k1 = k0 + n
        dest_csi = csi_bins[b_int, ap_idx][k0:k1]
        dest_csi.real = csi_real[mask]
        dest_csi.imag = csi_imag[mask]
        timestamp_bins[b_int, ap_idx][k0:k1] = timestamps[mask]
        snr_bins[b_int, ap_idx][k0:k1] = snr[mask]
        fill_idx[b_int, ap_idx] = k1


def sort_bins_by_timestamp(
    csi_bins: np.ndarray, timestamp_bins: np.ndarray, snr_bins: np.ndarray
) -> None:
    n_intervals, n_aps = csi_bins.shape
    for i in range(n_intervals):
        for ap_idx in range(n_aps):
            ts = timestamp_bins[i, ap_idx]
            if ts.shape[0] <= 1:
                continue
            order = np.argsort(ts, kind="mergesort")
            if np.all(order == np.arange(order.shape[0])):
                continue
            csi_bins[i, ap_idx][:] = csi_bins[i, ap_idx][order]
            timestamp_bins[i, ap_idx][:] = ts[order]
            snr_bins[i, ap_idx][:] = snr_bins[i, ap_idx][order]


def read_qr_scan_log(qr_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (scan Unix timestamps, anchor locations (x, y)) sorted by time."""
    with qr_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    qr_timestamps = np.array([float(r["ts_unix"]) for r in rows], dtype=np.float64)
    qr_positions_xy = np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float64)
    order = np.argsort(qr_timestamps)
    return qr_timestamps[order], qr_positions_xy[order]


def label_windows_from_qr_scans(
    window_centers: np.ndarray,
    qr_timestamps: np.ndarray,
    qr_positions_xy: np.ndarray,
    anchor_window: float,
) -> np.ndarray:
    """
    Label window center t with the location of the first scan at time s >= t
    if s - anchor_window <= t; otherwise [nan, nan].
    """
    pos = np.full((window_centers.shape[0], 2), np.nan, dtype=np.float64)
    idx = np.searchsorted(qr_timestamps, window_centers, side="left")
    has_scan = idx < qr_timestamps.shape[0]
    labeled = np.zeros_like(has_scan)
    labeled[has_scan] = (qr_timestamps[idx[has_scan]] - window_centers[has_scan]) <= anchor_window
    pos[labeled] = qr_positions_xy[idx[labeled]]
    return pos


def list_numbered(folder: Path, pattern: str, want_dirs: bool) -> list[tuple[int, Path]]:
    """Return (number, path) of entries matching pattern (one int group), sorted by number."""
    regex = re.compile(pattern, re.IGNORECASE)
    matched = []
    for item in folder.iterdir():
        if item.is_dir() != want_dirs:
            continue
        match = regex.match(item.name)
        if match:
            matched.append((int(match.group(1)), item.name.lower(), item))
    matched.sort(key=lambda x: (x[0], x[1]))
    return [(number, path) for number, _, path in matched]


def main() -> None:
    args = parse_args()
    if args.window_len <= 0:
        raise ValueError("--window-len must be > 0")
    if args.anchor_window < 0:
        raise ValueError("--anchor-window must be >= 0")

    measurement_path = Path(args.measurement_folder).resolve()
    if not measurement_path.is_dir():
        raise FileNotFoundError(f"Measurement folder not found: {measurement_path}")

    qr_logs = sorted(measurement_path.glob("*_qr_scans.csv"))
    if len(qr_logs) != 1:
        raise ValueError(
            f"Expected exactly one '*_qr_scans.csv' in {measurement_path}, "
            f"found {[p.name for p in qr_logs]}"
        )
    qr_log_path = qr_logs[0]

    aps = list_numbered(measurement_path, r"^ap(\d+)$", want_dirs=True)
    if not aps:
        raise ValueError(f"No AP folders found in {measurement_path}. Expected ap1, ap2, ...")
    ap_numbers = [number for number, _ in aps]
    print(f"Found {len(aps)} AP folder(s): {ap_numbers}")

    # Pass 1: timestamps and shapes of all takes.
    take_timestamps: list[tuple[int, Path, np.ndarray]] = []
    orig_nof_samples_per_ap = np.zeros(len(aps), dtype=np.int64)
    csi_dims: tuple[int, int] | None = None
    for ap_idx, (ap_number, ap_path) in enumerate(aps):
        take_files = [p for _, p in list_numbered(ap_path, r"^take(\d+)(?:\.(?:h5|hdf5))?$", want_dirs=False)]
        if not take_files:
            raise ValueError(f"No take files found in {ap_path}. Expected take1.h5, take2.h5, ...")
        print(f"Scanning timestamps for AP {ap_number} from {len(take_files)} take file(s)")
        for take_file in take_files:
            timestamps, csi_shape = read_take_timestamps_and_shape(take_file)
            if csi_dims is None:
                csi_dims = csi_shape[1:]
            elif csi_shape[1:] != csi_dims:
                raise ValueError(
                    f"CSI shape mismatch in {take_file}: got (A, W)={csi_shape[1:]}, expected {csi_dims}"
                )
            take_timestamps.append((ap_idx, take_file, timestamps))
            orig_nof_samples_per_ap[ap_idx] += timestamps.shape[0]
    n_antennas, n_subcarriers = csi_dims

    t_start = float(min(float(ts.min()) for _, _, ts in take_timestamps))
    t_end = float(max(float(ts.max()) for _, _, ts in take_timestamps))
    n_intervals = int(np.floor((t_end - t_start) / args.window_len)) + 1
    n_aps = len(aps)
    print(
        f"Time grid: start={t_start:.6f}, end={t_end:.6f}, "
        f"window_len={args.window_len}, intervals={n_intervals}"
    )

    samples_per_bin = np.zeros((n_intervals, n_aps), dtype=np.int64)
    for ap_idx, _, timestamps in take_timestamps:
        samples_per_bin[:, ap_idx] += count_samples_per_bin(
            timestamps, t_start, args.window_len, n_intervals
        )
    csi_bins, timestamp_bins, snr_bins = allocate_window_bins(
        samples_per_bin, n_antennas, n_subcarriers
    )

    # Pass 2: stream CSI into the bins.
    fill_idx = np.zeros((n_intervals, n_aps), dtype=np.int64)
    for ap_idx, take_file, timestamps in take_timestamps:
        print(f"Filling grid from AP {ap_numbers[ap_idx]}: {take_file.name}")
        for start, stop, csi_real, csi_imag, snr in iter_take_csi_chunks(
            take_file, DEFAULT_READ_CHUNK_FRAMES
        ):
            scatter_chunk_into_bins(
                timestamps=timestamps[start:stop],
                csi_real=csi_real,
                csi_imag=csi_imag,
                snr=snr,
                t_start=t_start,
                window_len=args.window_len,
                n_intervals=n_intervals,
                ap_idx=ap_idx,
                csi_bins=csi_bins,
                timestamp_bins=timestamp_bins,
                snr_bins=snr_bins,
                fill_idx=fill_idx,
            )
    if not np.array_equal(fill_idx, samples_per_bin):
        raise RuntimeError("Bin fill counts do not match precomputed samples_per_bin.")

    print("Sorting samples inside each window by timestamp")
    sort_bins_by_timestamp(csi_bins, timestamp_bins, snr_bins)

    # Anchor-vicinity labels from the QR scan log.
    window_centers = t_start + (np.arange(n_intervals, dtype=np.float64) + 0.5) * args.window_len
    print(f"Labeling windows from QR scan log: {qr_log_path.name}")
    qr_timestamps, qr_positions_xy = read_qr_scan_log(qr_log_path)
    pos = label_windows_from_qr_scans(
        window_centers, qr_timestamps, qr_positions_xy, args.anchor_window
    )
    print(f"Labeled windows: {int(np.isfinite(pos).all(axis=1).sum())}/{n_intervals}")

    output_path = Path(args.output) if args.output else Path.cwd() / f"{measurement_path.name}.npz"
    np.savez_compressed(
        output_path,
        csi_bins=csi_bins,
        timestamp_bins=timestamp_bins,
        snr_bins=snr_bins,
        pos=pos,
        timestamps=window_centers,
        window_len=np.array(args.window_len, dtype=np.float64),
        grid_start_timestamp=np.array(t_start, dtype=np.float64),
        ap_numbers=np.array(ap_numbers, dtype=np.int64),
        orig_nof_samples_per_ap=orig_nof_samples_per_ap,
        samples_per_bin=samples_per_bin,
        gt_source_file=np.array(qr_log_path.name),
        gt_mode=np.array("qr_scan_windowed"),
    )
    print(f"Saved dataset to: {output_path}")


if __name__ == "__main__":
    main()
