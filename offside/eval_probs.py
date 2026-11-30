"""Score saved kick probabilities on val learned tracks: kick F1 at +-0/1/2 and the video-only offside cell (cell 4).

  python -m offside.eval_probs --tracks <val learned tracks> --runs runs/A runs/B [--sigma 0 1 2] [--dist 5 3 8]
Each run dir holds probs_seed*.npz (written by offside.tcn) and model_seed*.pt (its threshold). The first
(sigma, dist) pair with the checkpoint threshold reproduces offside.eval_learned; other post-processing settings
(Gaussian smoothing of the probability, minimum peak spacing; E2E-Spot / SoccerNet-BAS style) re-tune the threshold
on val kick F1@2, the same way the checkpoint threshold was chosen. Seeds and the seed ensemble (mean probability).
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from .data import load_clips
from .eval_learned import assign, load_pred, pred_ball
from .metrics import match, prf
from .pitch import PitchMap
from .rule_offside import Counter, rule_at_pitch
from .tcn import decode


def cell4(clips, preds_all, pm, kp, tol=2):
    c4 = Counter()
    for clip in clips:
        pb, pents, pball = preds_all[clip.name]
        fr, sc = kp[clip.name]
        used = set()
        for p, g, _ in match(list(fr), list(sc), clip.kicks, tol):
            off = rule_at_pitch(pb, pents, pball, p, "0", pm.H(clip.name, p))[0]
            amap, _, _ = assign(clip.boxes, clip.ents, pb, pents, p)
            named = {amap.get(e, ("?", e[1])) for e in off}
            if g is None:
                c4.add(named, set())
            else:
                used.add(g); c4.add(named, clip.offside[g])
        for g in clip.kicks:
            if g not in used:
                c4.add(set(), clip.offside[g])
    return c4.scores()["player"][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sigma", type=float, nargs="+", default=[0.0])
    ap.add_argument("--dist", type=int, nargs="+", default=[5])
    ap.add_argument("--out", default=None)
    ap.add_argument("--retune", action="store_true", help="re-tune every threshold on val kick F1@2 (needed for ensembles of differently calibrated models)")
    ap.add_argument("--use_offsets", action="store_true", help="refine each peak by the offset head (T-DEED style) when offsets_seed*.npz exist")
    a = ap.parse_args()
    clips = load_clips(("val",))
    pm = PitchMap()
    preds_all = {}
    for c in clips:
        pb, pents, bconf = load_pred(os.path.join(a.tracks, c.name + ".npz"))
        preds_all[c.name] = (pb, pents, pred_ball(pb, bconf)[0])
    gts = {c.name: c.kicks for c in clips}
    rows = []
    for run in a.runs:
        seeds = sorted(f for d in run.split("+") for f in glob.glob(os.path.join(d, "probs_seed*.npz")))   # "A+B": pool seeds
        P = [{c.name: np.load(f)[c.name] for c in clips} for f in seeds]
        offf = [f.replace("probs_", "offsets_") for f in seeds]
        O = [{c.name: np.load(f)[c.name] for c in clips} for f in offf] if a.use_offsets and all(os.path.exists(f) for f in offf) else None
        T = [torch.load(f.replace("probs_", "model_").replace(".npz", ".pt"), weights_only=False, map_location="cpu")["thr"] for f in seeds]
        for sigma in a.sigma:
            for dist in a.dist:
                default = sigma == a.sigma[0] and dist == a.dist[0] and not a.retune
                res = []
                members = [(f"seed{i}", P[i], T[i], O[i] if O else None) for i in range(len(P))]
                members.append(("ensemble", {n: np.mean([p[n] for p in P], 0) for n in P[0]}, float(np.mean(T)),
                                {n: np.mean([o[n] for o in O], 0) for n in O[0]} if O else None))
                for tag, probs, thr, offs in members:
                    pr = {n: gaussian_filter1d(v, sigma) if sigma > 0 else v for n, v in probs.items()}
                    if not default:                         # re-tune the threshold on val kick F1@2
                        thr = max(np.arange(0.1, 0.95, 0.025), key=lambda t: prf({n: decode(v, t, dist, off=offs[n] if offs else None)
                                                                                     for n, v in pr.items()}, gts, 2)["F1"])
                    kp = {n: decode(v, thr, dist, off=offs[n] if offs else None) for n, v in pr.items()}
                    r = dict(run="+".join(os.path.basename(d.rstrip("/")) for d in run.split("+")), member=tag, sigma=sigma, dist=dist, thr=round(float(thr), 3),
                             f1_0=prf(kp, gts, 0)["F1"], f1_1=prf(kp, gts, 1)["F1"], f1_2=prf(kp, gts, 2)["F1"],
                             offside_f1=cell4(clips, preds_all, pm, kp))
                    res.append(r); rows.append(r)
                sm = [r for r in res if r["member"] != "ensemble"]; en = res[-1]
                print(f"{rows[-1]['run'] + (' +off' if O else ''):32s} sigma {sigma:3.1f} dist {dist}: kick F1@0/1/2 seed-mean "
                      f"{np.mean([r['f1_0'] for r in sm]):.3f}/{np.mean([r['f1_1'] for r in sm]):.3f}/{np.mean([r['f1_2'] for r in sm]):.3f}"
                      f"  ens {en['f1_0']:.3f}/{en['f1_1']:.3f}/{en['f1_2']:.3f} | offside F1 seed-mean {np.mean([r['offside_f1'] for r in sm]):.3f}"
                      f" (seeds {', '.join(f'{r['offside_f1']:.3f}' for r in sm)})  ens {en['offside_f1']:.3f}", flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
