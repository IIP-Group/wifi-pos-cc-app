import numpy as np

def feature_extraction_simple(H):
        """
        CSI magnitude features: |H_n| stacked into a vector and normalized by its l2-norm.

        Returns (feature_vectors, keep_mask) with feature_vectors of shape (B*A*W, N_kept);
        keep_mask marks the samples of H that were kept (all-zero samples are dropped).
        """
        print(f"H shape: {H.shape}")
        if H.dtype == object and len(H.shape) == 2:
                # Binned format: H has shape (N, B), each entry H[n, b] contains
                # K CSI samples with shape (A, W). We average |CSI| over K so that
                # each bin/AP contributes an (A, W) feature map.
                N, B = H.shape

                # Infer antenna/subcarrier dimensions from first non-empty bin.
                A = W = None
                for n in range(N):
                        for b in range(B):
                                csi_bin_arr = np.asarray(H[n, b])
                                if csi_bin_arr.size == 0:
                                        continue
                                if csi_bin_arr.ndim < 3:
                                        raise ValueError(f"Unsupported csi_bins entry shape {csi_bin_arr.shape}. Expected (K, A, W).")
                                A, W = csi_bin_arr.shape[-2], csi_bin_arr.shape[-1]
                                break
                        if A is not None:
                                break

                if A is None or W is None:
                        raise ValueError("csi_bins contains no non-empty entries to infer (A, W).")

                kept_feature_vectors = []
                keep_mask = np.zeros((N,), dtype=bool)
                zero_norm_count = 0

                for n in range(N):
                        per_ap_maps = np.zeros((B, A, W), dtype=np.float64)
                        for b in range(B):
                                csi_bin = H[n, b]
                                if csi_bin is None:
                                        continue

                                csi_bin_arr = np.asarray(csi_bin)
                                if csi_bin_arr.size == 0:
                                        continue

                                # Strict format: every non-empty entry must be (K, A, W).
                                if csi_bin_arr.ndim < 3:
                                        raise ValueError(f"Unsupported csi_bins entry shape {csi_bin_arr.shape}. Expected (K, A, W).")
                                csi_mag = np.abs(csi_bin_arr.reshape(-1, A, W))  # (K, A, W)

                                # Average over K samples -> (A, W)
                                mean_mag_map = np.mean(csi_mag, axis=0)
                                if np.isnan(mean_mag_map).any():
                                        raise ValueError("NaN encountered in binned CSI data.")

                                per_ap_maps[b] = mean_mag_map

                        feature_vec_n = per_ap_maps.reshape(B * A * W,)
                        feature_vec_norm = np.linalg.norm(feature_vec_n)
                        if feature_vec_norm == 0:
                                zero_norm_count += 1
                                continue
                        feature_vec_n = feature_vec_n / feature_vec_norm
                        kept_feature_vectors.append(feature_vec_n)
                        keep_mask[n] = True

                print(f"Skipped {zero_norm_count} all-zero feature vectors.")
                if len(kept_feature_vectors) == 0:
                        return np.zeros((B * A * W, 0), dtype=np.float64), keep_mask
                return np.stack(kept_feature_vectors, axis=1), keep_mask

        # Dense format: H has shape (N, B, A, W)
        N,B,A,W = H.shape
        feature_vectors= np.zeros((B*A*W,N))
        for item in range(N):
                if len(np.where(np.isnan(H[item,:,:,:]))[0]) != 0:
                        raise ValueError("NaN encountered in dataset.")
                feature = np.abs(H[item,:,:,:]/np.linalg.norm(H[item,:,:,:].reshape(B,A*W),ord="fro"))
                feature_vectors[:,item] = feature.reshape(B*A*W,)
        keep_mask = np.ones((N,), dtype=bool)
        return feature_vectors, keep_mask
