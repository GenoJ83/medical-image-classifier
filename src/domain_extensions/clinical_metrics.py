from typing import Dict, Sequence


def dice_coefficient(mask_true: Sequence[int], mask_pred: Sequence[int]) -> float:
    inter = sum(1 for a, b in zip(mask_true, mask_pred) if a == 1 and b == 1)
    denom = sum(1 for a in mask_true if a == 1) + sum(1 for b in mask_pred if b == 1)
    return 1.0 if denom == 0 else round(2.0 * inter / denom, 6)


def iou_score(mask_true: Sequence[int], mask_pred: Sequence[int]) -> float:
    inter = sum(1 for a, b in zip(mask_true, mask_pred) if a == 1 and b == 1)
    union = sum(1 for a, b in zip(mask_true, mask_pred) if a == 1 or b == 1)
    return 1.0 if union == 0 else round(inter / union, 6)


def sensitivity_at_specificity(
    y_true: Sequence[int],
    probs: Sequence[float],
    min_specificity: float = 0.90,
) -> Dict[str, float]:
    thresholds = sorted(set(probs), reverse=True) + [1.01]
    best = {"threshold": 1.01, "sensitivity": 0.0, "specificity": 1.0}
    pos_total = sum(1 for y in y_true if y == 1)
    neg_total = sum(1 for y in y_true if y == 0)
    for th in thresholds:
        tp = sum(1 for y, p in zip(y_true, probs) if y == 1 and p >= th)
        tn = sum(1 for y, p in zip(y_true, probs) if y == 0 and p < th)
        sens = tp / max(1, pos_total)
        spec = tn / max(1, neg_total)
        if spec >= min_specificity and sens >= best["sensitivity"]:
            best = {"threshold": round(th, 4), "sensitivity": round(sens, 4), "specificity": round(spec, 4)}
    return best
