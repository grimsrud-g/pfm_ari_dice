"""Equal-vertex Dice and ARI; no surface-area weighting or inferred label matches."""
import numpy as np
from sklearn.metrics import adjusted_rand_score


def validate_pair(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 1 or a.shape != b.shape or not a.size:
        raise ValueError("Expected nonempty, equal-length one-dimensional maps")
    return a, b


def dice_matrix(a, b, labels_a, labels_b):
    """All network overlaps on the supplied anatomical domain, with no joint mask."""
    a, b = validate_pair(a, b)
    values = np.full((len(labels_a), len(labels_b)), np.nan)
    for i, label_a in enumerate(labels_a):
        in_a = a == label_a
        for j, label_b in enumerate(labels_b):
            in_b = b == label_b
            denominator = in_a.sum() + in_b.sum()
            if denominator:
                values[i, j] = 2 * np.count_nonzero(in_a & in_b) / denominator
    return values


def network_dice(a, b, labels):
    a, b = validate_pair(a, b)
    scores = []
    for label in labels:
        aa, bb = a == label, b == label
        denominator = aa.sum() + bb.sum()
        scores.append(2 * np.count_nonzero(aa & bb) / denominator if denominator else np.nan)
    scores = np.asarray(scores)
    return scores, float(np.nanmean(scores)) if np.isfinite(scores).any() else np.nan


def paired_ari(a, b, shared_a, shared_b, exclude_a, exclude_b):
    a, b = validate_pair(a, b)
    validate_pair(shared_a, shared_b)
    if np.shape(shared_a) != a.shape:
        raise ValueError("Native and shared arrays differ in length")
    keep = ~np.isin(a, exclude_a) & ~np.isin(b, exclude_b)
    if not keep.any():
        raise ValueError("No jointly eligible cortical vertices for ARI")
    native = adjusted_rand_score(a[keep], b[keep])
    merged = adjusted_rand_score(shared_a[keep], shared_b[keep])
    return dict(ari_native=float(native), ari_shared=float(merged),
                delta_shared_minus_native=float(merged - native),
                n_kept=int(keep.sum()), pct_kept=100 * float(keep.mean()),
                n_clusters_a_native=len(np.unique(a[keep])),
                n_clusters_b_native=len(np.unique(b[keep])),
                n_clusters_a_shared=len(np.unique(shared_a[keep])),
                n_clusters_b_shared=len(np.unique(shared_b[keep])))
