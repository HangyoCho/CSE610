"""Rule baseline K1 under the same blocked 5-fold CV as offside.tcn --fold (tuned on the fold's train clips only)."""
import json
import os

import numpy as np

from .data import load_clips
from .metrics import prf
from .rule_kick import detect, precompute, tune
from .tcn import RUNS, fold_roles

clips = load_clips()
pcs = precompute(clips)
out = {}
for k in range(5):
    roles = fold_roles(clips, k)
    gtr = {c.name: c.kicks for c in clips if roles.get(c.name) == "train"}
    gte = {c.name: c.kicks for c in clips if roles.get(c.name) == "foldtest"}
    f, prm = tune(pcs, gtr)
    pred = {n: detect(pcs[n], **prm) for n in gte}
    out[k] = {t: prf(pred, gte, t)["F1"] for t in (0, 1, 2, 5, 15)}
    print("fold", k, prm, {t: round(v, 3) for t, v in out[k].items()}, flush=True)
f2 = [out[k][2] for k in out]
print(f"rule K1 [foldtest] F1@2 {np.mean(f2):.3f}±{np.std(f2):.3f}")
json.dump(out, open(os.path.join(RUNS, "cv_rule_k1.json"), "w"), indent=1)
