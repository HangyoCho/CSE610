"""How much does kick detection rely on the clean, keyframe-interpolated ground-truth ball track?
Evaluate saved models (and the tuned rule K1) on val with a degraded ball: per-frame Gaussian jitter and
missing stretches that are re-interpolated, as a detector + tracker would give.

  python -m offside.robust_eval runs/abl_tcn_r2 runs/gru_r1_pw5_L6
"""
import json
import os
import sys

import numpy as np
import torch

from .data import ROOT, load_clips
from .features import clip_arrays, frame_features
from .metrics import prf
from .rule_kick import GRID, detect  # noqa: F401
from .tcn import decode, model_from_ckpt, split_out

LEVELS = [("깨끗한 정답 공", 0, 0.0), ("지터 2px", 2, 0.0), ("지터 4px", 4, 0.0), ("지터 8px", 8, 0.0),
          ("누락 20% + 보간", 0, 0.2), ("지터 4px + 누락 20%", 4, 0.2)]


def degrade_ball(ball, seen, rng, jitter, p_miss, burst=8):
    ball, seen = ball.copy(), seen.copy()
    T = len(ball)
    if p_miss > 0:
        starts = rng.random(T) < p_miss / burst
        m = np.zeros(T, bool)
        for s in range(burst):
            m[s:] |= starts[:T - s]
        seen &= ~m
    if jitter > 0:
        ball = ball + rng.normal(0, jitter, ball.shape)
    t = np.arange(T)
    if (~seen).any() and seen.any():
        for d in range(2):
            ball[:, d] = np.interp(t, t[seen], ball[seen, d])
    return ball, seen


def rule_preds(clips_raw, prm):
    from .features import ball_signals, _smooth, _fill_nan
    out = {}
    for n, (ball, seen, players, teams) in clips_raw.items():
        p = _fill_nan(players)
        d1 = np.min(np.linalg.norm(p - ball[:, None], axis=2), axis=1)
        _, _, acc = ball_signals(ball)
        pc = dict(acc={1: acc, 3: _smooth(acc, 3)}, d1=d1, T=len(acc))
        out[n] = detect(pc, **prm)
    return out


def main():
    run_dirs = sys.argv[1:]
    clips = [c for c in load_clips() if c.split == "val"]
    gts = {c.name: c.kicks for c in clips}
    base = {c.name: clip_arrays(c) for c in clips}
    prm = json.load(open(os.path.join(ROOT, "runs", "k1_params.json")))
    models = []
    for rd in run_dirs:
        for f in sorted(os.listdir(rd)):
            if f.startswith("model_seed"):
                ck = torch.load(os.path.join(rd, f), weights_only=False)
                m = model_from_ckpt(ck)
                models.append((os.path.basename(rd), m, ck))
    rows = {}
    for label, jit, miss in LEVELS:
        res = {}
        for rep in range(3):
            rng = np.random.default_rng(100 + rep)
            raw = {}
            for n, (ball, seen, players, teams) in base.items():
                b, s = degrade_ball(ball, seen, rng, jit, miss)
                raw[n] = (b, s, players, teams)
            res.setdefault("규칙 K1", []).append(prf(rule_preds(raw, prm), gts, 2)["F1"])
            for name, m, ck in models:
                cols = slice(0, 11) if ck["args"].get("feat") == "ball" else slice(None)
                preds = {}
                with torch.no_grad():
                    for n, a in raw.items():
                        f = ((frame_features(*a)[:, cols] - ck["mu"]) / ck["sd"]).astype(np.float32)
                        lg, of = split_out(m(torch.from_numpy(f)[None]))
                        p = torch.sigmoid(lg)[0].numpy()
                        preds[n] = decode(p, ck["thr"], off=None if of is None else of[0].numpy())
                res.setdefault(name, []).append(prf(preds, gts, 2)["F1"])
        rows[label] = {k: float(np.mean(v)) for k, v in res.items()}
        print(label, {k: round(v, 3) for k, v in rows[label].items()})
    json.dump(rows, open(os.path.join(ROOT, "runs", "robust_eval.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
