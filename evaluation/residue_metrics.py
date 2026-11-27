"""Residue-level and region-level metrics for Aggregation-Prone Region (APR) identification.

Computes:
- Residue-level Precision, Recall, F1, MCC
- Segment Overlap Score (SOV)
- Region-level Precision, Recall, F1 (segment-level matching with IoU >= 0.5)
- Boundary error (mean absolute distance between true and predicted segment boundaries)
"""

from typing import Dict, List, Tuple, Any
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef


def find_segments(binary_array: np.ndarray) -> List[Tuple[int, int]]:
    """Identifies continuous (start_idx, end_idx) contiguous 1-segments."""
    segments = []
    in_seg = False
    start = 0
    for idx, val in enumerate(binary_array):
        if val == 1 and not in_seg:
            in_seg = True
            start = idx
        elif val == 0 and in_seg:
            in_seg = False
            segments.append((start, idx))
    if in_seg:
        segments.append((start, len(binary_array)))
    return segments


def compute_segment_iou(seg1: Tuple[int, int], seg2: Tuple[int, int]) -> float:
    """Computes Intersection-over-Union (IoU) between two segment intervals."""
    inter_start = max(seg1[0], seg2[0])
    inter_end = min(seg1[1], seg2[1])
    inter = max(0, inter_end - inter_start)
    if inter == 0:
        return 0.0
    union = max(seg1[1], seg2[1]) - min(seg1[0], seg2[0])
    return float(inter) / float(union) if union > 0 else 0.0


def compute_region_level_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    iou_threshold: float = 0.5,
) -> Tuple[float, float, float, float]:
    """Computes Region-level Precision, Recall, F1, and Boundary Error.

    A predicted segment is counted as a True Positive (TP) if it achieves
    IoU >= iou_threshold with an experimental ground truth segment.
    """
    true_segs = find_segments(y_true)
    pred_segs = find_segments(y_pred)

    if not true_segs and not pred_segs:
        return 1.0, 1.0, 1.0, 0.0
    if not true_segs:
        return 0.0, 1.0, 0.0, float(np.mean([p[1] - p[0] for p in pred_segs]))
    if not pred_segs:
        return 1.0, 0.0, 0.0, float(np.mean([t[1] - t[0] for t in true_segs]))

    tp = 0
    boundary_errors = []
    matched_true = set()

    for p_idx, p_seg in enumerate(pred_segs):
        best_iou = 0.0
        best_t_idx = -1
        for t_idx, t_seg in enumerate(true_segs):
            iou = compute_segment_iou(p_seg, t_seg)
            if iou > best_iou:
                best_iou = iou
                best_t_idx = t_idx

        if best_iou >= iou_threshold and best_t_idx not in matched_true:
            tp += 1
            matched_true.add(best_t_idx)
            # Boundary error is mean absolute difference in start and end positions
            t_seg = true_segs[best_t_idx]
            b_err = (abs(p_seg[0] - t_seg[0]) + abs(p_seg[1] - t_seg[1])) / 2.0
            boundary_errors.append(b_err)
        else:
            # Unmatched prediction boundary penalty
            boundary_errors.append(float(p_seg[1] - p_seg[0]))

    fp = len(pred_segs) - tp
    fn = len(true_segs) - len(matched_true)

    reg_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    reg_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    reg_f1 = float(2 * reg_prec * reg_rec / (reg_prec + reg_rec)) if (reg_prec + reg_rec) > 0 else 0.0
    avg_b_err = float(np.mean(boundary_errors)) if boundary_errors else 0.0

    return reg_prec, reg_rec, reg_f1, avg_b_err


def compute_sov_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes Segment Overlap Score (SOV) according to Zemla et al. (1999).

    Standard computational biology metric for secondary structure and continuous feature evaluation.
    SOV measures continuous segment overlap rather than isolated per-residue points.
    """
    true_segs = find_segments(y_true)
    pred_segs = find_segments(y_pred)

    if not true_segs and not pred_segs:
        return 1.0
    if not true_segs or not pred_segs:
        return 0.0

    sum_sov = 0.0
    total_len = len(y_true)

    for s_obs in true_segs:
        len_obs = s_obs[1] - s_obs[0]
        for s_prd in pred_segs:
            len_prd = s_prd[1] - s_prd[0]
            inter_start = max(s_obs[0], s_prd[0])
            inter_end = min(s_obs[1], s_prd[1])
            overlap = max(0, inter_end - inter_start)

            if overlap > 0:
                union_start = min(s_obs[0], s_prd[0])
                union_end = max(s_obs[1], s_prd[1])
                max_ov = union_end - union_start

                delta = min(
                    max_ov - overlap,
                    overlap,
                    int(len_obs / 2),
                    int(len_prd / 2),
                )
                ratio = (overlap + delta) / float(max_ov)
                sum_sov += ratio * len_obs
                break

    return float(np.clip(sum_sov / total_len, 0.0, 1.0))


def compute_residue_metrics(
    targets_list: List[np.ndarray],
    probs_list: List[np.ndarray],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Computes comprehensive residue-level and region-level metrics across proteins."""
    all_true = []
    all_pred = []
    sov_scores = []
    reg_precs = []
    reg_recs = []
    reg_f1s = []
    b_errs = []

    for y_t, y_p in zip(targets_list, probs_list):
        y_t_bin = (y_t > 0.5).astype(np.int32)
        y_p_bin = (y_p >= threshold).astype(np.int32)

        all_true.extend(y_t_bin.tolist())
        all_pred.extend(y_p_bin.tolist())
        sov_scores.append(compute_sov_score(y_t_bin, y_p_bin))

        r_prec, r_rec, r_f1, b_err = compute_region_level_metrics(y_t_bin, y_p_bin)
        reg_precs.append(r_prec)
        reg_recs.append(r_rec)
        reg_f1s.append(r_f1)
        b_errs.append(b_err)

    all_true_arr = np.array(all_true)
    all_pred_arr = np.array(all_pred)

    res_prec = float(precision_score(all_true_arr, all_pred_arr, zero_division=0))
    res_rec = float(recall_score(all_true_arr, all_pred_arr, zero_division=0))
    res_f1 = float(f1_score(all_true_arr, all_pred_arr, zero_division=0))
    res_mcc = float(matthews_corrcoef(all_true_arr, all_pred_arr))

    return {
        "residue_precision": res_prec,
        "residue_recall": res_rec,
        "residue_f1": res_f1,
        "residue_mcc": res_mcc,
        "sov": float(np.mean(sov_scores)) if sov_scores else 0.0,
        "region_precision": float(np.mean(reg_precs)) if reg_precs else 0.0,
        "region_recall": float(np.mean(reg_recs)) if reg_recs else 0.0,
        "region_f1": float(np.mean(reg_f1s)) if reg_f1s else 0.0,
        "boundary_error": float(np.mean(b_errs)) if b_errs else 0.0,
    }
