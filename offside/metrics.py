"""Event matching and scores for kick detection.

A prediction matches a ground-truth kick in the same clip if |pred - gt| <= tol frames (tol = +-delta
frames, not SoccerNet's total-window seconds). Matching is one-to-one, greedy by descending score,
each prediction taking the nearest unmatched kick.
"""
import numpy as np

TOLS = (0, 1, 2, 5, 15)


def match(preds, scores, gts, tol):
    """preds, scores: lists for one clip; gts: list of frames. Returns list of (pred, gt or None) in score order."""
    used = set()
    out = []
    for i in np.argsort(-np.asarray(scores, dtype=float)) if len(preds) else []:
        p = preds[i]
        cand = [g for g in gts if abs(g - p) <= tol and g not in used]
        g = min(cand, key=lambda g: abs(g - p)) if cand else None
        if g is not None:
            used.add(g)
        out.append((p, g, scores[i]))
    return out


def prf(pred_by_clip, gt_by_clip, tol):
    """pred_by_clip: {clip: (frames, scores)}; gt_by_clip: {clip: frames}."""
    tp = fp = fn = 0
    errs = []
    for c, gts in gt_by_clip.items():
        preds, scores = pred_by_clip.get(c, ([], []))
        m = match(list(preds), list(scores), list(gts), tol)
        hits = [(p, g) for p, g, _ in m if g is not None]
        tp += len(hits); fp += len(m) - len(hits); fn += len(gts) - len(hits)
        errs += [p - g for p, g in hits]
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    F = 2 * P * R / max(1e-9, P + R)
    return dict(P=P, R=R, F1=F, tp=tp, fp=fp, fn=fn, errs=errs)


def average_precision(pred_by_clip, gt_by_clip, tol):
    """AP over all clips: rank every prediction by score, match greedily, area under the P-R curve."""
    rows = []
    for c, gts in gt_by_clip.items():
        preds, scores = pred_by_clip.get(c, ([], []))
        rows += [(s, g is not None) for _, g, s in match(list(preds), list(scores), list(gts), tol)]
    n_gt = sum(len(g) for g in gt_by_clip.values())
    if not rows or n_gt == 0:
        return 0.0
    rows.sort(key=lambda r: -r[0])
    hit = np.array([r[1] for r in rows], dtype=float)
    tp = np.cumsum(hit); prec = tp / np.arange(1, len(hit) + 1); rec = tp / n_gt
    # all-point interpolation
    mprec = np.concatenate([[0], prec, [0]]); mrec = np.concatenate([[0], rec, [rec[-1]]])
    for i in range(len(mprec) - 2, -1, -1):
        mprec[i] = max(mprec[i], mprec[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mprec[idx + 1]))


def report(pred_by_clip, gt_by_clip, name=""):
    rows = {}
    for t in TOLS:
        rows[t] = prf(pred_by_clip, gt_by_clip, t)
    ap = {t: average_precision(pred_by_clip, gt_by_clip, t) for t in (1, 2)}
    e = rows[5]["errs"]
    med = float(np.median(np.abs(e))) if e else float("nan")
    line = " ".join(f"F1@{t}={rows[t]['F1']:.3f}" for t in TOLS)
    print(f"{name:28s} {line}  P@2={rows[2]['P']:.3f} R@2={rows[2]['R']:.3f}  "
          f"mAP@1={ap[1]:.3f} mAP@2={ap[2]:.3f}  |err|med(@5)={med:.1f}")
    return rows, ap, med
