"""Module B: geometric offside-line rule, and the 2x2 evaluation (GT / predicted kick frame x GT / degraded tracks).

Rule at kick frame t (same definition as the team's labels):
  kicking team = team of the player nearest the ball; kicker = that player (excluded);
  attack direction from which team defends the left goal; goal-side box edge per player;
  offside line = goal-side edge of the defending team's second-last player;
  offside players = kicking-team players whose goal-side edge is beyond the line by > margin px.

  python -m offside.rule_offside                       # cell 1 + kick-offset sensitivity + degradation proxy
  python -m offside.rule_offside --kicks runs/tcn_r1_pw5_L6 --split val   # cell 2 with predicted kicks
"""
import argparse
import glob
import json
import os

import numpy as np

from .data import ball_track, defends_left, load_clips
from .metrics import match
from .tcn import decode


def rule_at(boxes, ents, ball, t, left_team, margin=0.0):
    """boxes (T,23,4) left/top/w/h, ball (T,2). Returns (offside set, line_x, kicking team) or (set(), nan, None)."""
    b = boxes[t]
    pl = [k for k in range(len(ents) - 1) if not np.isnan(b[k, 0])]
    if len(pl) < 3:
        return set(), np.nan, None
    ctr = b[:, :2] + b[:, 2:] / 2
    d = {k: np.hypot(*(ctr[k] - ball[t])) for k in pl}
    kicker = min(d, key=d.get)
    team = ents[kicker][0]
    sgn = 1 if team == left_team else -1          # kicking team defends left -> attacks right (+x)
    fwd = lambda k: (b[k, 0] + b[k, 2]) if sgn > 0 else b[k, 0]
    opp = sorted((k for k in pl if ents[k][0] != team), key=lambda k: -sgn * fwd(k))
    if len(opp) < 2:
        return set(), np.nan, team
    line = fwd(opp[1])
    off = {ents[k] for k in pl if ents[k][0] == team and k != kicker and sgn * (fwd(k) - line) > margin}
    return off, line, team


def load_homographies(path=None):
    """{clip name: 3x3 image->pitch homography} from offside.pitch (105 x 68 m model)."""
    import json as _j
    path = path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "pitch_H.json")
    return {k: np.array(v["H"]) for k, v in _j.load(open(path)).items()}


def rule_at_pitch(boxes, ents, ball, t, left_team, Hm, margin_m=0.0):
    """Same rule in pitch coordinates (metres along the pitch length, x = 0 at the left goal line).
    Each player's goal-side extreme is taken over the four box corners mapped to the pitch, so the offside line is
    parallel to the goal line on the pitch. Returns (offside set, line_x_m, kicking team, line end points in the image)."""
    import cv2 as _cv2
    b = boxes[t]
    pl = [k for k in range(len(ents) - 1) if not np.isnan(b[k, 0])]
    if len(pl) < 3:
        return set(), np.nan, None, None
    l, tp, w, h = b[pl, 0], b[pl, 1], b[pl, 2], b[pl, 3]
    corners = np.stack([np.c_[l, tp], np.c_[l + w, tp], np.c_[l + w, tp + h], np.c_[l, tp + h]], 1)   # (P,4,2)
    pc = _cv2.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float64), Hm).reshape(len(pl), 4, 2)
    ctr = pc.mean(1)
    bp = _cv2.perspectiveTransform(np.array([[ball[t]]], np.float64), Hm)[0, 0]
    d = np.linalg.norm(ctr - bp, axis=1)
    ki = int(np.argmin(d)); kicker = pl[ki]
    team = ents[kicker][0]
    sgn = 1 if team == left_team else -1
    ext = pc[:, :, 0].max(1) if sgn > 0 else pc[:, :, 0].min(1)     # goal-side extreme of every player
    opp = sorted((i for i, k in enumerate(pl) if ents[k][0] != team), key=lambda i: -sgn * ext[i])
    if len(opp) < 2:
        return set(), np.nan, team, None
    line = ext[opp[1]]
    off = {ents[k] for i, k in enumerate(pl) if ents[k][0] == team and k != kicker and sgn * (ext[i] - line) > margin_m}
    ends = _cv2.perspectiveTransform(np.array([[[line, 0.0]], [[line, 68.0]]], np.float64), np.linalg.inv(Hm)).reshape(2, 2)
    return off, float(line), team, ends


class Counter:
    def __init__(self):
        self.tp = self.fp = self.fn = 0          # player level
        self.etp = self.efp = self.efn = self.etn = 0  # event level (any offside player?)

    def add(self, pred, gt):
        self.tp += len(pred & gt); self.fp += len(pred - gt); self.fn += len(gt - pred)
        if pred and gt: self.etp += 1
        elif pred: self.efp += 1
        elif gt: self.efn += 1
        else: self.etn += 1

    def scores(self):
        f = lambda tp, fp, fn: (tp / max(1, tp + fp), tp / max(1, tp + fn),
                                2 * tp / max(1, 2 * tp + fp + fn))
        return dict(player=f(self.tp, self.fp, self.fn), event=f(self.etp, self.efp, self.efn),
                    counts=dict(tp=self.tp, fp=self.fp, fn=self.fn, etp=self.etp, efp=self.efp,
                                efn=self.efn, etn=self.etn))

    def line(self, name):
        s = self.scores()
        p, e = s["player"], s["event"]
        return (f"{name:44s} player P={p[0]:.3f} R={p[1]:.3f} F1={p[2]:.3f} | "
                f"event P={e[0]:.3f} R={e[1]:.3f} F1={e[2]:.3f}  ({s['counts']})")


def eval_gt_kicks(clips, boxes_of=None, shift=0, margin=0.0, Hs=None):
    """Hs: {clip: homography} -> the rule in pitch coordinates (margin then in metres)."""
    c = Counter()
    for clip in clips:
        boxes = boxes_of(clip) if boxes_of else clip.boxes
        ball, _ = ball_track(clip)
        lt = defends_left(clip)
        for k in clip.kicks:
            t = min(max(0, k + shift), len(ball) - 1)
            if Hs is not None:
                Hm = Hs.H(clip.name, t) if hasattr(Hs, "H") else Hs[clip.name]
                off = rule_at_pitch(boxes, clip.ents, ball, t, lt, Hm, margin)[0]
            else:
                off, _, _ = rule_at(boxes, clip.ents, ball, t, lt, margin)
            c.add(off, clip.offside[k])
    return c


def eval_pred_kicks(clips, preds, tol, boxes_of=None, margin=0.0, Hs=None):
    """preds: {clip: (frames, scores)}. Unmatched GT kicks count their offside players as FN,
    unmatched predictions count their flagged players as FP."""
    c = Counter()
    for clip in clips:
        boxes = boxes_of(clip) if boxes_of else clip.boxes
        ball, _ = ball_track(clip)
        lt = defends_left(clip)
        fr, sc = preds.get(clip.name, ([], []))
        m = match(list(fr), list(sc), clip.kicks, tol)
        matched = set()
        for p, g, _ in m:
            if Hs is not None:
                off = rule_at_pitch(boxes, clip.ents, ball, p, lt, Hs.H(clip.name, p), margin)[0]
            else:
                off, _, _ = rule_at(boxes, clip.ents, ball, p, lt, margin)
            if g is None:
                c.add(off, set())
            else:
                matched.add(g); c.add(off, clip.offside[g])
        for g in clip.kicks:
            if g not in matched:
                c.add(set(), clip.offside[g])
    return c


def degrade(clip, rng, p_drop=0.0, jitter=0.0, p_team=0.0, fill=False, burst=1):
    """Proxy for learned tracks: drop boxes (in bursts of `burst` frames), jitter them, flip a player's team for
    the whole clip. fill=True interpolates each player's missing boxes over time, as a tracker with gap filling would."""
    b = clip.boxes.copy()
    T, N, _ = b.shape
    if p_drop > 0:
        pl = b[:, :-1]                                  # players only (view); ball keeps the tracks' interpolation
        starts = rng.random((T, N - 1)) < p_drop / burst
        mask = np.zeros_like(starts)
        for s in range(burst):
            mask[s:] |= starts[:T - s]
        pl[mask] = np.nan
        if fill:
            t = np.arange(T)
            for k in range(N - 1):
                ok = ~np.isnan(pl[:, k, 0])
                if ok.any() and not ok.all():
                    for d in range(4):
                        pl[:, k, d] = np.interp(t, t[ok], pl[ok, k, d])
    if jitter > 0:
        b[:, :-1, :2] += rng.normal(0, jitter, (T, N - 1, 2))
    if p_team > 0:
        flip = rng.random(N - 1) < p_team
        if flip.any():
            # swapping team membership == moving the box to an entity of the other team
            ents = clip.ents
            for k in np.where(flip)[0]:
                others = [j for j in range(N - 1) if ents[j][0] != ents[k][0] and not flip[j]]
                if others:
                    j = rng.choice(others)
                    b[:, [k, j]] = b[:, [j, k]]; flip[j] = True
    return b


def load_preds(run_dir, split_clips, seed=0):
    summ = json.load(open(os.path.join(run_dir, "summary.json")))
    thr = [s for s in summ["seeds"] if s["seed"] == seed][0]["thr"]
    probs = np.load(os.path.join(run_dir, f"probs_seed{seed}.npz"))
    return {c.name: decode(probs[c.name], thr) for c in split_clips}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kicks", default=None, help="run dir with probs_seed*.npz (cell 2)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--pitch", action="store_true", help="compare pixel rule and pitch-coordinate rule against the labels")
    ap.add_argument("--pitch_rule", action="store_true", help="with --kicks: use the pitch-coordinate rule")
    ap.add_argument("--test", action="store_true", help="also evaluate the sealed test clips (do this once, at the end)")
    args = ap.parse_args()
    if args.pitch:
        from .pitch import PitchMap
        clips = load_clips(("train", "val"))       # the rule choice is made here, so the test clips stay sealed
        Hs = PitchMap(os.environ.get("PITCH_KEYS"))
        by = {s: [c for c in clips if c.split == s] for s in ("train", "val")}
        for s in ("train", "val"):
            print(eval_gt_kicks(by[s]).line(f"pixel rule  [{s}]"))
            print(eval_gt_kicks(by[s], Hs=Hs).line(f"pitch rule  [{s}]"))
        print(eval_gt_kicks(clips).line("pixel rule  [train+val]"))
        print(eval_gt_kicks(clips, Hs=Hs).line("pitch rule  [train+val]"))
        for lo, hi in ((0, 450), (450, 900), (900, 1350), (1350, 1800)):
            cs = [c for c in clips if lo <= int(c.name[-9:-5]) < hi]
            print(eval_gt_kicks(cs, Hs=Hs).line(f"pitch rule  block {lo:04d}-{hi:04d}"))
        # where pixel and pitch rules disagree, and distances in metres for the pitch rule
        diff, fp_m, fn_m = 0, [], []
        for c in clips:
            ball, _ = ball_track(c); lt = defends_left(c)
            for k in c.kicks:
                a = rule_at(c.boxes, c.ents, ball, k, lt)[0]
                p_off, line, team, _ = rule_at_pitch(c.boxes, c.ents, ball, k, lt, Hs.H(c.name, k))
                diff += len(a ^ p_off)
        print(f"players on which pixel and pitch rules disagree: {diff}")
        best = max(((eval_gt_kicks(by["train"], margin=m, Hs=Hs).scores()["player"][2], m) for m in np.arange(0, 1.01, 0.1)))
        print(f"pitch margin tuned on train: {best[1]:.1f} m (train player F1 {best[0]:.3f})")
        print(eval_gt_kicks(by["val"], margin=best[1], Hs=Hs).line(f"pitch rule margin {best[1]:.1f}m [val]"))
        for k in range(-5, 6):
            print(eval_gt_kicks(clips, shift=k, Hs=Hs).line(f"pitch rule shift {k:+d}"))
        return
    splits = ("train", "val", "test") if args.test else ("train", "val")
    clips = load_clips(splits)
    by = {s: [c for c in clips if c.split == s] for s in splits}
    if args.kicks == "k1":
        from .rule_kick import detect, precompute
        cs = by[args.split]
        prm = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "k1_params.json")))
        pcs = precompute(cs)
        preds = {c.name: detect(pcs[c.name], **prm) for c in cs}
        for tol in (2, 5):
            print(eval_pred_kicks(cs, preds, tol).line(f"cell2 [{args.split}] K1 rule kicks tol{tol}"))
        return
    if args.kicks:
        cs = by[args.split]
        Hs = None
        if args.pitch_rule:
            from .pitch import PitchMap
            Hs = PitchMap()
        for seed in args.seeds:
            preds = load_preds(args.kicks, cs, seed)
            for tol in (2, 5):
                print(eval_pred_kicks(cs, preds, tol, Hs=Hs).line(f"cell2 [{args.split}] seed{seed} pred kicks tol{tol}" + (" pitch" if Hs else "")))
        return
    print("== cell 1: GT kick frames + GT tracks (rule vs labels)")
    for s in splits:
        print(eval_gt_kicks(by[s]).line(f"cell1 [{s}]"))
    allc = clips
    print(eval_gt_kicks(allc).line(f"cell1 [all {len(allc)} clips]"))
    print("== where rule and labels disagree: signed distance beyond the line (px) of each mismatched player")
    fp_d, fn_d = [], []
    for clip in allc:
        ball, _ = ball_track(clip); lt = defends_left(clip)
        for k in clip.kicks:
            off, line, team = rule_at(clip.boxes, clip.ents, ball, k, lt, -1e9)  # every kicking-team player
            b = clip.boxes[k]; sgn = 1 if team == lt else -1
            for e in clip.ents[:-1]:
                if e[0] != team:
                    continue
                i = clip.ents.index(e)
                if np.isnan(b[i, 0]) or np.isnan(line):
                    continue
                dist = sgn * (((b[i, 0] + b[i, 2]) if sgn > 0 else b[i, 0]) - line)
                if dist > 0 and e not in clip.offside[k] and e in off:
                    fp_d.append(round(float(dist), 1))
                if e in clip.offside[k] and dist <= 0:
                    fn_d.append(round(float(dist), 1))
    print("  rule-only (FP) distances:", sorted(fp_d))
    print("  label-only (FN) distances:", sorted(fn_d))
    best = max(((eval_gt_kicks(by["train"], margin=m).scores()["player"][2], m) for m in range(0, 41, 2)))
    print(f"  margin tuned on train (player F1): m={best[1]} px, train F1={best[0]:.3f}")
    for s in splits[1:]:
        print(eval_gt_kicks(by[s], margin=best[1]).line(f"cell1 [{s}] margin {best[1]}px"))
    print("== per labeller block (450 s each)")
    for lo, hi in ((0, 450), (450, 900), (900, 1350), (1350, 1800)):
        cs = [c for c in allc if lo <= int(c.name[-9:-5]) < hi]
        print(eval_gt_kicks(cs).line(f"cell1 block {lo:04d}-{hi:04d}"))
    print("== kick-frame offset sensitivity (GT tracks, all clips)")
    for k in range(-5, 6):
        print(eval_gt_kicks(allc, shift=k).line(f"shift {k:+d} frames"))
    print("== degradation proxy for learned tracks (GT kicks, all clips, 3 seeds averaged in counts)")
    levels = [("drop 5%", dict(p_drop=0.05)), ("drop 15%", dict(p_drop=0.15)), ("drop 30%", dict(p_drop=0.30)),
              ("jitter 3px", dict(jitter=3)), ("jitter 8px", dict(jitter=8)), ("jitter 15px", dict(jitter=15)),
              ("team flip 5%", dict(p_team=0.05)), ("team flip 10%", dict(p_team=0.10)),
              ("drop15+jit8+flip5", dict(p_drop=0.15, jitter=8, p_team=0.05)),
              ("drop 15% bursts10 + gap fill", dict(p_drop=0.15, burst=10, fill=True)),
              ("drop 30% bursts10 + gap fill", dict(p_drop=0.30, burst=10, fill=True)),
              ("drop15 b10 fill + jit8", dict(p_drop=0.15, burst=10, fill=True, jitter=8)),
              ("drop15 b10 fill + jit8 + flip5", dict(p_drop=0.15, burst=10, fill=True, jitter=8, p_team=0.05))]
    for name, kw in levels:
        tot = Counter()
        for seed in range(3):
            rng = np.random.default_rng(seed)
            cache = {c.name: degrade(c, rng, **kw) for c in allc}
            c = eval_gt_kicks(allc, boxes_of=lambda cl: cache[cl.name])
            for a in ("tp", "fp", "fn", "etp", "efp", "efn", "etn"):
                setattr(tot, a, getattr(tot, a) + getattr(c, a))
        print(tot.line(f"proxy {name}"))


if __name__ == "__main__":
    main()
