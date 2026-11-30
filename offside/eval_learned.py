"""Cells 3 and 4 of the 2x2 table: the same geometric rule (and the same kick detector) on learned tracks.

  python -m offside.eval_learned <pred_dir> <split> [--kick_runs runs/ckpt_tcn_r2_noisy]
pred_dir holds <clip>.npz from offside.track_pipeline. Predicted players are matched to ground-truth players
at each evaluated frame (Hungarian on box centres, <= 30 px) only to name them for scoring.
"""
import argparse
import glob
import os

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .data import ball_track, load_clips
from .features import frame_features
from .metrics import match, prf
from .rule_offside import Counter, rule_at, rule_at_pitch
from .tcn import decode, model_from_ckpt, split_out

MATCH_PX = 30.0


TEAM_REF = None  # set by --team_ref: {"0": Lab, "1": Lab}


def load_pred(path):
    d = np.load(path)
    boxes = d["boxes"]
    teams = d["teams"].copy()
    if TEAM_REF is not None and "colour" in d.files:
        r0, r1 = np.array(TEAM_REF["0"]), np.array(TEAM_REF["1"])
        for k, col in enumerate(d["colour"]):
            if not np.isnan(col[0]):
                teams[k] = 0 if np.linalg.norm(col - r0) <= np.linalg.norm(col - r1) else 1
    ents = [(str(int(t)), f"t{int(i)}") for t, i in zip(teams, d["ids"])] + [("BALL", "BALL")]
    return boxes, ents, d["ball_conf"]


def pred_ball(boxes, ball_conf):
    c = boxes[:, -1, :2] + boxes[:, -1, 2:] / 2
    seen = ~np.isnan(c[:, 0])
    t = np.arange(len(c))
    out = np.zeros_like(c)
    for k in range(2):
        out[:, k] = np.interp(t, t[seen], c[seen, k]) if seen.any() else 1920.0
    return out, seen


def assign(gt_boxes, gt_ents, pb, pents, f):
    """map predicted entity -> GT entity at frame f (players only)."""
    g = [(i, gt_boxes[f, i]) for i in range(len(gt_ents) - 1) if not np.isnan(gt_boxes[f, i, 0])]
    p = [(j, pb[f, j]) for j in range(len(pents) - 1) if not np.isnan(pb[f, j, 0])]
    if not g or not p:
        return {}, len(g), len(p)
    gc = np.array([b[:2] + b[2:] / 2 for _, b in g]); pc = np.array([b[:2] + b[2:] / 2 for _, b in p])
    D = np.linalg.norm(gc[:, None] - pc[None], axis=2)
    r, c = linear_sum_assignment(D)
    m = {pents[p[cj][0]]: gt_ents[g[ri][0]] for ri, cj in zip(r, c) if D[ri, cj] <= MATCH_PX}
    return m, len(g), len(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir")
    ap.add_argument("split")
    ap.add_argument("--kick_runs", nargs="*", default=[])
    ap.add_argument("--team_ref", default=None, help="json from offside.team_ref")
    ap.add_argument("--pitch", action="store_true", help="offside rule in pitch coordinates (per-frame homography)")
    a = ap.parse_args()
    pm = None
    if a.pitch:
        from .pitch import PitchMap
        pm = PitchMap()

    def rule(pb, pents, pball, t, name):
        if pm is not None:
            return rule_at_pitch(pb, pents, pball, t, "0", pm.H(name, t))[0]
        return rule_at(pb, pents, pball, t, "0")[0]
    global TEAM_REF
    if a.team_ref:
        import json
        TEAM_REF = json.load(open(a.team_ref))["ref"]
    clips = load_clips((a.split,))
    det_g = det_p = det_m = team_ok = team_n = 0
    ball_hit = ball_n = 0; ball_err = []
    c3 = Counter()
    preds_all = {}
    for clip in clips:
        f = os.path.join(a.pred_dir, clip.name + ".npz")
        if not os.path.exists(f):
            print("missing", clip.name); continue
        pb, pents, bconf = load_pred(f)
        T = min(len(pb), 900)
        gball, _ = ball_track(clip)
        pball, pseen = pred_ball(pb, bconf)
        preds_all[clip.name] = (pb, pents, pball, pseen)
        # detection / team quality every 10th frame
        for fr in range(0, T, 10):
            m, ng, npd = assign(clip.boxes, clip.ents, pb, pents, fr)
            det_g += ng; det_p += npd; det_m += len(m)
            team_n += len(m); team_ok += sum(pe[0] == ge[0] for pe, ge in m.items())
            gb = clip.boxes[fr, -1]
            if not np.isnan(gb[0]):
                ball_n += 1
                if pseen[fr]:
                    e = np.hypot(*(pball[fr] - (gb[:2] + gb[2:] / 2)))
                    ball_err.append(e); ball_hit += int(e <= 20)
        # cell 3: GT kick frames, learned tracks
        for k in clip.kicks:
            off = rule(pb, pents, pball, k, clip.name)
            m, _, _ = assign(clip.boxes, clip.ents, pb, pents, k)
            named = {m.get(e, ("?", e[1])) for e in off}
            c3.add(named, clip.offside[k])
    print(f"[{a.split}] player detection (every 10th frame): recall {det_m / max(1, det_g):.3f}, precision {det_m / max(1, det_p):.3f}; "
          f"team accuracy of matched players {team_ok / max(1, team_n):.3f}")
    print(f"[{a.split}] ball within 20 px: {ball_hit / max(1, ball_n):.3f} of GT-ball frames; median error {np.median(ball_err) if ball_err else float('nan'):.1f} px")
    print(c3.line(f"cell3 [{a.split}] GT kicks + learned tracks" + (" (pitch)" if pm else "")))
    # cell 4: kick detector on learned tracks, then the rule
    def probs_of(ck):
        model = model_from_ckpt(ck)
        cols = slice(0, 11) if ck["args"].get("feat") == "ball" else slice(None)
        out = {}
        for name, (pb, pents, pball, pseen) in preds_all.items():
            T = min(len(pb), 900)
            ctr = pb[:T, :-1, :2] + pb[:T, :-1, 2:] / 2
            teams = np.array([int(e[0]) for e in pents[:-1]])
            feat = frame_features(pball[:T], pseen[:T], ctr, teams, fill=False)[:, cols]
            x = torch.from_numpy(((feat - ck["mu"]) / ck["sd"]).astype(np.float32))[None]
            with torch.no_grad():
                lg, of = split_out(model(x))
            out[name] = (torch.sigmoid(lg)[0].numpy(), None if of is None else of[0].numpy())
        return out

    for rd in a.kick_runs:
        cks = [(p, torch.load(p, weights_only=False, map_location="cpu")) for p in sorted(glob.glob(os.path.join(rd, "model_seed*.pt")))]
        runs = [(os.path.basename(p), probs_of(ck), ck["thr"]) for p, ck in cks]
        if len(runs) > 1:                        # seed ensemble: mean probability, mean threshold, no offsets
            ens = {n: (np.mean([r[1][n][0] for r in runs], 0), None) for n in runs[0][1]}
            runs.append(("ensemble", ens, float(np.mean([r[2] for r in runs]))))
        for ck_name, probs, thr in runs:
            kp, c4 = {}, Counter()
            for clip in clips:
                if clip.name not in preds_all:
                    continue
                pb, pents, pball, pseen = preds_all[clip.name]
                prob, off = probs[clip.name]
                kp[clip.name] = decode(prob, thr, off=off)
                fr, sc = kp[clip.name]
                mm = match(list(fr), list(sc), clip.kicks, 2)
                used = set()
                for p, g, _ in mm:
                    off = rule(pb, pents, pball, p, clip.name)
                    amap, _, _ = assign(clip.boxes, clip.ents, pb, pents, p)
                    named = {amap.get(e, ("?", e[1])) for e in off}
                    if g is None:
                        c4.add(named, set())
                    else:
                        used.add(g); c4.add(named, clip.offside[g])
                for g in clip.kicks:
                    if g not in used:
                        c4.add(set(), clip.offside[g])
            gts = {c.name: c.kicks for c in clips if c.name in kp}
            r2, r5 = prf(kp, gts, 2), prf(kp, gts, 5)
            tag = f"{os.path.basename(rd)}/{ck_name}"
            print(f"kick detection on learned tracks [{a.split}] {tag}: F1@2 {r2['F1']:.3f} (P {r2['P']:.3f} R {r2['R']:.3f}), F1@5 {r5['F1']:.3f}")
            print(c4.line(f"cell4 [{a.split}] {tag}"))


if __name__ == "__main__":
    main()
