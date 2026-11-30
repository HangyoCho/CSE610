"""Offside F1 at predicted kick frames under the 5-fold blocked cross-validation (GT tracks, pitch-coordinate rule).

  python -m offside.cv_offside --models cv_tcn cv_tcn_off cv_gru_off cv_mamba_off cv_trf_off [--boot 2000]
val alone has 16 labelled offside players, too few to rank kick detectors; pooling the held-out fold of every split
uses all 51 train+val clips (82 offside players). Each model directory runs/<model>_fold<k> holds probs_seed0.npz and
model_seed0.pt from offside.tcn --fold k. Clip-level bootstrap gives 95% intervals and paired differences to the first model.
"""
import argparse
import os

import numpy as np
import torch

from .data import load_clips
from .metrics import prf
from .pitch import PitchMap
from .rule_offside import eval_pred_kicks
from .tcn import RUNS, decode, fold_roles


def f1(tp, fp, fn):
    return 2 * tp / max(1, 2 * tp + fp + fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    clips = load_clips(("train", "val"))
    by = {c.name: c for c in clips}
    pm = PitchMap()
    per_clip, kick = {}, {}
    for m in a.models:
        per_clip[m] = {}
        preds_all, gts = {}, {}
        for k in range(5):
            comps = m.split("+")                                    # "A+B": mean probability and mean threshold
            dirs = [os.path.join(RUNS, f"{x}_fold{k}") for x in comps]
            probs = [np.load(os.path.join(d, "probs_seed0.npz")) for d in dirs]
            thr = float(np.mean([torch.load(os.path.join(d, "model_seed0.pt"), weights_only=False, map_location="cpu")["thr"] for d in dirs]))
            roles = fold_roles(clips, k)
            for n, r in roles.items():
                if r == "foldtest":
                    preds_all[n] = decode(np.mean([p[n] for p in probs], 0), thr)
                    gts[n] = by[n].kicks
        for n in preds_all:
            c = eval_pred_kicks([by[n]], {n: preds_all[n]}, 2, Hs=pm).scores()["counts"]
            per_clip[m][n] = (c["tp"], c["fp"], c["fn"])
        kick[m] = {t: prf(preds_all, gts, t)["F1"] for t in (0, 1, 2)}
    names = sorted(per_clip[a.models[0]])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(names), size=(a.boot, len(names)))
    arr = {m: np.array([per_clip[m][n] for n in names]) for m in a.models}       # (clips, 3)
    base = a.models[0]
    for m in a.models:
        tot = arr[m].sum(0)
        bs = np.array([f1(*arr[m][i].sum(0)) for i in idx])
        line = (f"{m:14s} kick F1@0/1/2 {kick[m][0]:.3f}/{kick[m][1]:.3f}/{kick[m][2]:.3f} | offside player F1 {f1(*tot):.3f} "
                f"[95% {np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]  (TP {tot[0]}, FP {tot[1]}, FN {tot[2]})")
        if m != base:
            diff = bs - np.array([f1(*arr[base][i].sum(0)) for i in idx])
            line += f"  vs {base}: {f1(*tot) - f1(*arr[base].sum(0)):+.3f} [95% {np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]"
        print(line, flush=True)


if __name__ == "__main__":
    main()
