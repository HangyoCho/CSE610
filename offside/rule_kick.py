"""Rule-based kick detection baselines.

K0: untuned (local maxima of ball acceleration >= 6 px/frame^2, 15-frame NMS) - the earlier probe.
K1: tuned on train only - smoothed acceleration peak >= a_min, nearest player within d_max px,
    NMS half-window g, constant frame shift c (Bischofberger / ELASTIC family).
"""
import itertools
import json
import os

import numpy as np

from .data import load_clips
from .features import ball_signals, clip_arrays, _smooth, _fill_nan
from .metrics import prf, report


def precompute(clips):
    out = {}
    for c in clips:
        ball, seen, players, teams = clip_arrays(c)
        players = _fill_nan(players)
        d1 = np.min(np.linalg.norm(players - ball[:, None], axis=2), axis=1)
        _, _, acc = ball_signals(ball)
        out[c.name] = dict(acc={1: acc, 3: _smooth(acc, 3)}, d1=d1, T=len(acc))
    return out


def detect(pc, s, a_min, d_max, g, c):
    acc, d1, T = pc["acc"][s], pc["d1"], pc["T"]
    frames, scores = [], []
    for k in range(1, T - 1):
        a = acc[k]
        if a < a_min or a < acc[max(0, k - g):k + g + 1].max():
            continue
        if d1[max(0, k - 2):k + 3].min() > d_max:
            continue
        f = min(T - 1, max(0, k + c))
        frames.append(f); scores.append(float(a))
    return frames, scores


GRID = dict(s=(1, 3), a_min=(3, 4, 5, 6, 8, 10), d_max=(40, 60, 90, 130, 1e9), g=(3, 5, 7, 10), c=(-3, -2, -1, 0, 1, 2))


def tune(pcs, gts):
    best = None
    for s, a, d, g, c in itertools.product(*GRID.values()):
        pred = {n: detect(pcs[n], s, a, d, g, c) for n in gts}
        f = prf(pred, gts, 2)["F1"]
        if best is None or f > best[0]:
            best = (f, dict(s=s, a_min=a, d_max=d, g=g, c=c))
    return best


def main():
    clips = load_clips()
    pcs = precompute(clips)
    gts = {s: {c.name: c.kicks for c in clips if c.split == s} for s in ("train", "val", "test")}
    for s in ("train", "val"):
        pred = {n: detect(pcs[n], 1, 6.0, 1e9, 7, 0) for n in gts[s]}
        report(pred, gts[s], f"K0 untuned [{s}]")
    f, prm = tune(pcs, gts["train"])
    print("K1 params (tuned on train, F1@2):", prm, f"train F1@2={f:.3f}")
    res = {}
    for s in ("train", "val"):
        pred = {n: detect(pcs[n], **prm) for n in gts[s]}
        res[s] = report(pred, gts[s], f"K1 tuned [{s}]")
    out = os.path.join(os.path.dirname(__file__), "..", "runs")
    os.makedirs(out, exist_ok=True)
    json.dump(prm, open(os.path.join(out, "k1_params.json"), "w"))


if __name__ == "__main__":
    main()
