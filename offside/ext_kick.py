"""Kick detector with external pretraining: DFL (IDSSE) tracking + events, in pitch units.

Pitch units = metres x S, S = 3840 / 105 px per metre, so the drone-pixel feature code (offside.features) applies
unchanged: ball x / W = x_m / 105, SCALE 100 = 2.73 m, the 50 / 100 px counts = 1.37 / 2.73 m. TeamTrack clips are
mapped with the per-frame white-line homography (offside.pitch.PitchMap); DFL positions are resampled from 25 Hz to
29.97 Hz. DFL kick labels: every ball event (Play, set-piece Play, ShotAtGoal, OtherBallAction; throw-ins excluded)
moved onto the tracking: within +-2.5 s of the event time, the strongest ball-speed rise (> 3 m/s over 3 frames) with the
event's player nearest the ball (<= 2.5 m). Events the tracking cannot place are dropped.

  python -m offside.ext_kick prep --dfl <IDSSE raw dir>                  # -> runs/dfl_seq/*.npz, runs/tt_metric/*.npz
  python -m offside.ext_kick pretrain --name dfl_pre                     # train on 6 matches, select on the 7th
  python -m offside.ext_kick cv --fold k --name cv_m                     # TeamTrack blocked CV, pitch units, from scratch
  python -m offside.ext_kick cv --fold k --name cv_m_pre --init dfl_pre  # ... fine-tuned from the DFL model
  python -m offside.ext_kick cv --fold k --name cv_m_zs --init dfl_pre --zeroshot   # DFL model only, threshold on fold val
Outputs of cv follow offside.tcn --fold (probs_seed0.npz, model_seed0.pt with thr), so offside.cv_offside compares them.
"""
import argparse
import glob
import json
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import ball_track, load_clips
from .features import frame_features
from .metrics import prf, report
from .tcn import RUNS, best_threshold, build_model, decode, fold_roles, predict, split_out, targets

S = 3840.0 / 105.0
PL, PW = 105.0 * S, 68.0 * S
FPS = 29.97
DFL_HZ = 25.0
KICK_KINDS = {"Play", "FreeKick", "CornerKick", "GoalKick", "KickOff", "Penalty", "ShotAtGoal", "OtherBallAction"}
SEQ_DIR = os.path.join(RUNS, "dfl_seq")
TT_DIR = os.path.join(RUNS, "tt_metric")


# ---------------------------------------------------------------- DFL
FS = re.compile(r'<FrameSet GameSection="(\w+)" MatchId="[^"]*" TeamId="([^"]*)" PersonId="([^"]*)"')
FR = re.compile(r'<Frame N="(\d+)" T="([^"]*)" X="([-\d.]+)" Y="([-\d.]+)"')


def _ts(s):
    return datetime.fromisoformat(s).timestamp()


def dfl_positions(path):
    raw, buf = {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("<Frame "):
                m = FR.match(line)
                if m:
                    buf.append(m.groups())
            elif line.startswith("<FrameSet"):
                sec, team, pid = FS.search(line).groups()
                buf = []
                raw.setdefault(sec, {})[pid] = (team, buf)
    halves = {}
    for sec, persons in raw.items():
        ball = [v for v in persons.values() if v[0] == "BALL"][0][1]
        n0, n1 = int(ball[0][0]), int(ball[-1][0])
        n = n1 - n0 + 1
        T = np.full(n, np.nan)
        for r in ball:
            T[int(r[0]) - n0] = _ts(r[1])
        ok = ~np.isnan(T)
        T = np.interp(np.arange(n), np.flatnonzero(ok), T[ok])
        P, team = {}, {}
        for pid, (tm, rows) in persons.items():
            if tm == "referee":
                continue
            xy = np.full((n, 2), np.nan)
            idx = np.array([int(r[0]) for r in rows]) - n0
            good = (idx >= 0) & (idx < n)
            xy[idx[good]] = np.array([[float(r[2]), float(r[3])] for r in rows])[good]
            P[pid], team[pid] = xy, tm
        halves[sec] = dict(T=T, P=P, team=team)
    return halves


def dfl_events(path):
    evs = []
    for e in ET.parse(path).getroot().iter("Event"):
        if not len(e):
            continue
        c = e[0]
        play = c if c.tag == "Play" else c.find("Play")
        d = dict(t=_ts(e.get("EventTime")), kind=c.tag, team=c.get("Team"), player=c.get("Player"))
        if play is not None:
            d.update(team=play.get("Team") or d["team"], player=play.get("Player") or d["player"])
        evs.append(d)
    return sorted(evs, key=lambda d: d["t"])


def place_kick(h, k, team, actor, half_window=62, min_rise=3.0, max_dist=2.5):
    """Frame (25 Hz) of the event's kick, or None: strongest ball-speed rise with the actor nearest the ball."""
    bp = [p for p, tm in h["team"].items() if tm == "BALL"][0]
    ball = h["P"][bp]
    n = len(h["T"])
    if actor not in h["P"]:
        return None
    sp = np.r_[0, np.linalg.norm(np.diff(ball, axis=0), axis=1) * DFL_HZ]
    pids = [p for p, tm in h["team"].items() if tm != "BALL"]
    lo, hi = max(3, k - half_window), min(n - 5, k + half_window)
    if hi <= lo:
        return None
    seg = np.stack([h["P"][p][lo:hi] for p in pids], 0)
    d = np.linalg.norm(seg - ball[None, lo:hi], axis=2)
    d = np.where(np.isnan(d), np.inf, d)
    best, bs = None, -np.inf
    for i, f in enumerate(range(lo, hi)):
        rise = np.nanmean(sp[f + 1:f + 4]) - np.nanmean(sp[f - 2:f + 1])
        if not rise > min_rise:
            continue
        j = int(np.argmin(d[:, i]))
        if d[j, i] > max_dist or pids[j] != actor:
            continue
        if rise > bs:
            best, bs = f, rise
    return best


def resample(xy25, n_new):
    """(n, 2) at 25 Hz with NaN gaps -> (n_new, 2) at 29.97 Hz; NaN where the nearest 25 Hz frame is NaN."""
    n = len(xy25)
    t25 = np.arange(n) / DFL_HZ
    tn = np.arange(n_new) / FPS
    out = np.full((n_new, 2), np.nan)
    ok = ~np.isnan(xy25[:, 0])
    if ok.sum() < 2:
        return out
    for d in range(2):
        out[:, d] = np.interp(tn, t25[ok], xy25[ok, d])
    near = np.clip(np.round(tn * DFL_HZ).astype(int), 0, n - 1)
    out[~ok[near]] = np.nan
    return out


def prep_dfl(raw_dir):
    os.makedirs(SEQ_DIR, exist_ok=True)
    stats = {}
    for ev in sorted(glob.glob(os.path.join(raw_dir, "DFL_03_02_events_raw_*.xml"))):
        mid = ev.split("_")[-1][:-4]
        halves = dfl_positions(glob.glob(os.path.join(raw_dir, f"DFL_04_03_positions_raw_observed_*{mid}.xml"))[0])
        evs = dfl_events(ev)
        clubs = sorted({tm for h in halves.values() for tm in h["team"].values() if tm != "BALL"})
        for sec, h in halves.items():
            T = h["T"]
            kicks25, kinds = [], {}
            for e in evs:
                if e["kind"] not in KICK_KINDS or not (T[0] <= e["t"] <= T[-1]):
                    continue
                k = int(np.argmin(np.abs(T - e["t"])))
                f = place_kick(h, k, e["team"], e["player"])
                kinds[e["kind"]] = kinds.get(e["kind"], [0, 0])
                kinds[e["kind"]][0] += 1
                if f is not None:
                    kicks25.append(f)
                    kinds[e["kind"]][1] += 1
            kicks25 = sorted(kicks25)
            dedup = [k for i, k in enumerate(kicks25) if i == 0 or k - kicks25[i - 1] > 4]
            n25 = len(T)
            n_new = int((n25 - 1) / DFL_HZ * FPS) + 1
            pids = [p for p, tm in h["team"].items() if tm != "BALL"]
            bp = [p for p, tm in h["team"].items() if tm == "BALL"][0]
            to_u = lambda xy: np.c_[(xy[:, 0] + 52.5) * S, (xy[:, 1] + 34.0) * S]
            ball = to_u(resample(h["P"][bp], n_new))
            seen = ~np.isnan(ball[:, 0])
            ok = np.flatnonzero(seen)
            for d in range(2):
                ball[:, d] = np.interp(np.arange(n_new), ok, ball[ok, d])
            players = np.stack([to_u(resample(h["P"][p], n_new)) for p in pids], 1)
            teams = np.array([clubs.index(h["team"][p]) for p in pids])
            kicks = sorted({int(round(k / DFL_HZ * FPS)) for k in dedup if int(round(k / DFL_HZ * FPS)) < n_new})
            name = f"{mid}_{sec}"
            np.savez_compressed(os.path.join(SEQ_DIR, name + ".npz"), ball=ball.astype(np.float32), seen=seen,
                                players=players.astype(np.float32), teams=teams, kicks=np.array(kicks))
            stats[name] = dict(frames=n_new, kicks=len(kicks), placed_by_kind=kinds)
            print(name, n_new, "frames", len(kicks), "kicks", {k: f"{v[1]}/{v[0]}" for k, v in kinds.items()}, flush=True)
    json.dump(stats, open(os.path.join(SEQ_DIR, "stats.json"), "w"), indent=1)


def prep_teamtrack():
    import cv2
    from .pitch import PitchMap
    os.makedirs(TT_DIR, exist_ok=True)
    pm = PitchMap()
    for c in load_clips(("train", "val")):
        T = min(c.T, 900)
        ball, seen = ball_track(c)
        players = c.centers()[:T, :-1].copy()
        ball = ball[:T].copy()
        for f in range(T):
            Hm = pm.H(c.name, f)
            ball[f] = cv2.perspectiveTransform(ball[f][None, None].astype(np.float64), Hm)[0, 0]
            ok = ~np.isnan(players[f, :, 0])
            if ok.any():
                players[f, ok] = cv2.perspectiveTransform(players[f, ok][:, None].astype(np.float64), Hm)[:, 0]
        np.savez_compressed(os.path.join(TT_DIR, c.name + ".npz"), ball=(ball * S).astype(np.float32), seen=seen[:T],
                            players=(players * S).astype(np.float32), teams=np.array([int(e[0]) for e in c.ents[:-1]]))
    print("teamtrack clips in pitch units:", len(glob.glob(os.path.join(TT_DIR, "*.npz"))))


# ---------------------------------------------------------------- features, augmentation
def augment_m(ball, seen, players, rng, jitter=2.0, drop_ball=0.1, ball_jitter=1.0):
    """offside.features.augment with mirrors about the pitch (PL x PW) instead of the 4K frame."""
    ball, players, seen = ball.copy(), players.copy(), seen.copy()
    if rng.random() < 0.5:
        ball[:, 0] = PL - ball[:, 0]; players[..., 0] = PL - players[..., 0]
    if rng.random() < 0.5:
        ball[:, 1] = PW - ball[:, 1]; players[..., 1] = PW - players[..., 1]
    players += rng.normal(0, jitter, players.shape)
    ball += rng.normal(0, rng.uniform(0, ball_jitter) if ball_jitter > 1.0 else ball_jitter, ball.shape)
    if rng.random() < drop_ball:
        T = len(seen); L = rng.integers(5, 30); s = rng.integers(0, T - L)
        seen[s:s + L] = False
        t = np.arange(T)
        for d in range(2):
            ball[:, d] = np.interp(t, t[seen], ball[seen, d])
    return ball, seen, players


def load_seq(path):
    z = np.load(path)
    return z["ball"].astype(np.float64), z["seen"], z["players"].astype(np.float64), z["teams"], list(z["kicks"])


def flips(ball, players):
    out = []
    for fx in (0, 1):
        for fy in (0, 1):
            b, p = ball.copy(), players.copy()
            if fx:
                b[:, 0] = PL - b[:, 0]; p[..., 0] = PL - p[..., 0]
            if fy:
                b[:, 1] = PW - b[:, 1]; p[..., 1] = PW - p[..., 1]
            out.append((b, p))
    return out


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def window_loss(model, xs, ys, os_, ms, bce, off_w, dev):
    x = torch.from_numpy(np.stack(xs)).to(dev)
    y = torch.from_numpy(np.stack(ys)).to(dev)
    lg, off = split_out(model(x))
    loss = bce(lg, y)
    if off is not None:
        o = torch.from_numpy(np.stack(os_)).to(dev)
        m = torch.from_numpy(np.stack(ms)).to(dev)
        loss = loss + off_w * (F.smooth_l1_loss(off, o, reduction="none") * m).sum() / m.sum().clamp(min=1)
    return loss


# ---------------------------------------------------------------- pretraining on DFL
def pretrain(a):
    dev = device()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    paths = sorted(glob.glob(os.path.join(SEQ_DIR, "*.npz")))
    mids = sorted({os.path.basename(p).split("_")[0] for p in paths})
    val_mid = mids[-1]
    seqs = {os.path.basename(p)[:-4]: load_seq(p) for p in paths}
    tr = [n for n in seqs if not n.startswith(val_mid)]
    va = [n for n in seqs if n.startswith(val_mid)]
    print(f"DFL halves: train {len(tr)}, val {len(va)} ({val_mid}); kicks train "
          f"{sum(len(seqs[n][4]) for n in tr)}, val {sum(len(seqs[n][4]) for n in va)}", flush=True)
    feats = {}
    for n in tr:
        b, s, p, t, k = seqs[n]
        feats[n] = [frame_features(bb, s, pp, t, fill=False) for bb, pp in flips(b, p)]
    allf = np.concatenate([feats[n][0] for n in tr])
    mu, sd = allf.mean(0), allf.std(0) + 1e-6
    norm = lambda f: ((f - mu) / sd).astype(np.float32)
    feats = {n: [norm(f) for f in v] for n, v in feats.items()}
    vfeats = {n: norm(frame_features(seqs[n][0], seqs[n][1], seqs[n][2], seqs[n][3], fill=False)) for n in va}
    tg = {n: targets(len(feats[n][0]), seqs[n][4], a.r) for n in tr}
    gts_val = {n: seqs[n][4] for n in va}
    nin = allf.shape[1]
    model = build_model("tcn", nin, 64, 6, 2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0, device=dev))
    lens = np.array([len(feats[n][0]) for n in tr], float)
    best = (-1, None, None, -1)
    L = 256
    for ep in range(a.epochs):
        model.train()
        order = rng.choice(len(tr), size=a.windows, p=lens / lens.sum())
        for i in range(0, a.windows, 32):
            xs, ys, os_, ms = [], [], [], []
            for j in order[i:i + 32]:
                n = tr[j]
                f = feats[n][rng.integers(4)]
                y, off, m = tg[n]
                st = rng.integers(0, len(f) - L)
                sh = rng.choice([-1, 1]) if rng.random() < 0.4 else 0
                xs.append(f[st:st + L]); ys.append(np.roll(y, sh)[st:st + L])
                os_.append(np.roll(off, sh)[st:st + L]); ms.append(np.roll(m, sh)[st:st + L])
            loss = window_loss(model, xs, ys, os_, ms, bce, 0.5, dev)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if (ep + 1) % 2 == 0:
            preds = predict(model, vfeats, dev)
            f1v, thr = best_threshold(preds, gts_val)
            print(f"  ep {ep + 1}: DFL val kick F1@2 {f1v:.3f} (thr {thr:.3f})", flush=True)
            if f1v > best[0]:
                best = (f1v, thr, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep + 1)
    model.load_state_dict(best[2])
    preds = predict(model, vfeats, dev)
    rows, apv, med = report({n: decode(p, best[1], off=o) for n, (p, o) in preds.items()}, gts_val, f"  {a.name} [DFL val]")
    out = os.path.join(RUNS, a.name); os.makedirs(out, exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in best[2].items()}, "mu": mu, "sd": sd, "nin": nin, "thr": best[1],
                "args": dict(arch="tcn", ch=64, layers=6, offset=True, r=a.r), "epoch": best[3], "val_f1": best[0]},
               os.path.join(out, "model_seed0.pt"))
    json.dump({"val_match": val_mid, "epoch": best[3], "thr": best[1], "F1": {str(t): rows[t]["F1"] for t in rows},
               "mAP": apv, "med_err": med}, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"{a.name}: best DFL val F1@2 {best[0]:.3f} at epoch {best[3]}", flush=True)


# ---------------------------------------------------------------- TeamTrack CV in pitch units
def cv(a):
    dev = device()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    clips = load_clips(("train", "val"))
    roles = fold_roles(clips, a.fold)
    kicks = {c.name: c.kicks for c in clips}
    raw = {}
    for c in clips:
        z = np.load(os.path.join(TT_DIR, c.name + ".npz"))
        raw[c.name] = (z["ball"].astype(np.float64), z["seen"], z["players"].astype(np.float64), z["teams"])
    feats = {n: frame_features(*raw[n], fill=True) for n in raw}
    tr = [n for n in raw if roles[n] == "train"]
    allf = np.concatenate([feats[n] for n in tr])
    mu, sd = allf.mean(0), allf.std(0) + 1e-6
    norm = lambda f: ((f - mu) / sd).astype(np.float32)
    eval_feats = {n: norm(f) for n, f in feats.items()}
    nin = allf.shape[1]
    model = build_model("tcn", nin, 64, 6, 2).to(dev)
    if a.init:
        ck = torch.load(os.path.join(RUNS, a.init, "model_seed0.pt"), weights_only=False, map_location="cpu")
        model.load_state_dict(ck["state"])
    gts_val = {n: kicks[n] for n in raw if roles[n] == "val"}
    if a.zeroshot:
        preds = predict(model, {n: eval_feats[n] for n in gts_val}, dev)
        best = (*best_threshold(preds, gts_val), {k: v.detach().clone() for k, v in model.state_dict().items()}, 0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0, device=dev))
        best = (-1, None, None, -1)
        L = 256
        for ep in range(a.epochs):
            model.train()
            xs, ys, os_, ms = [], [], [], []
            for n in tr:
                b, s, p = augment_m(raw[n][0], raw[n][1], raw[n][2], rng, ball_jitter=6.0, drop_ball=0.5)
                f = norm(frame_features(b, s, p, raw[n][3], fill=True))
                y, off, m = targets(len(f), kicks[n], 2)
                if rng.random() < 0.4:
                    sh = rng.choice([-1, 1])
                    y, off, m = np.roll(y, sh), np.roll(off, sh), np.roll(m, sh)
                for _ in range(8):
                    st = rng.integers(0, len(f) - L)
                    xs.append(f[st:st + L]); ys.append(y[st:st + L]); os_.append(off[st:st + L]); ms.append(m[st:st + L])
            idx = rng.permutation(len(xs))
            for i in range(0, len(idx), 32):
                bi = idx[i:i + 32]
                loss = window_loss(model, [xs[j] for j in bi], [ys[j] for j in bi], [os_[j] for j in bi],
                                   [ms[j] for j in bi], bce, 0.5, dev)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            if (ep + 1) % 3 == 0:
                preds = predict(model, {n: eval_feats[n] for n in gts_val}, dev)
                f1v, thr = best_threshold(preds, gts_val)
                if f1v > best[0]:
                    best = (f1v, thr, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep + 1)
        model.load_state_dict(best[2])
    preds = predict(model, eval_feats, dev)
    name = f"{a.name}_fold{a.fold}"
    out = os.path.join(RUNS, name); os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "probs_seed0.npz"), **{n: p for n, (p, o) in preds.items()})
    np.savez_compressed(os.path.join(out, "offsets_seed0.npz"), **{n: o for n, (p, o) in preds.items()})
    torch.save({"state": {k: v.cpu() for k, v in best[2].items()}, "mu": mu, "sd": sd, "nin": nin, "thr": best[1],
                "args": dict(arch="tcn", ch=64, layers=6, offset=True, r=2, init=a.init, zeroshot=a.zeroshot)},
               os.path.join(out, "model_seed0.pt"))
    gts_t = {n: kicks[n] for n in raw if roles[n] == "foldtest"}
    rows, apv, med = report({n: decode(p, best[1], off=o) for n, (p, o) in preds.items() if n in gts_t}, gts_t,
                            f"  {name} [foldtest]")
    json.dump({"fold": a.fold, "init": a.init, "zeroshot": a.zeroshot, "epoch": best[3], "thr": best[1],
               "val_f1": best[0], "F1": {str(t): rows[t]["F1"] for t in rows}, "mAP": apv},
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"{name}: val F1@2 {best[0]:.3f} (epoch {best[3]}, thr {best[1]:.3f}); foldtest F1@2 {rows[2]['F1']:.3f}", flush=True)


TTL_DIR = os.path.join(RUNS, "tt_metric_learned")


def learned_pitch_arrays(clips, dirs):
    """Learned tracks (offside.track_pipeline, as in offside.tcn --tracks) mapped to pitch units; cached per clip."""
    import cv2
    from .pitch import PitchMap
    from .tcn import learned_arrays
    os.makedirs(TTL_DIR, exist_ok=True)
    pm, lt, out = PitchMap(), None, {}
    for c in clips:
        f = os.path.join(TTL_DIR, c.name + ".npz")
        if not os.path.exists(f):
            if lt is None:
                lt = learned_arrays(clips, dirs)
            b, s, p, t, _ = lt[c.name]
            b, p = b.copy(), p.copy()
            for i in range(len(b)):
                Hm = pm.H(c.name, i)
                b[i] = cv2.perspectiveTransform(b[i][None, None].astype(np.float64), Hm)[0, 0]
                ok = ~np.isnan(p[i, :, 0])
                if ok.any():
                    p[i, ok] = cv2.perspectiveTransform(p[i, ok][:, None].astype(np.float64), Hm)[:, 0]
            np.savez_compressed(f, ball=(b * S).astype(np.float32), seen=s, players=(p * S).astype(np.float32), teams=t)
        z = np.load(f)
        out[c.name] = (z["ball"].astype(np.float64), z["seen"], z["players"].astype(np.float64), z["teams"])
    return out


def learned(a):
    """v2 setting (train on train-clip learned tracks, select on val learned tracks) in pitch units, optional DFL init.
    Writes runs/<name>/probs_seed<s>.npz, offsets_seed<s>.npz, model_seed<s>.pt (thr) for offside.eval_probs."""
    dev = device()
    clips = load_clips(("train", "val"))
    if a.gt:                                              # ground-truth tracks in pitch units (prep), fill=True as in tcn
        raw = {}
        for c in clips:
            z = np.load(os.path.join(TT_DIR, c.name + ".npz"))
            raw[c.name] = (z["ball"].astype(np.float64), z["seen"], z["players"].astype(np.float64), z["teams"])
    else:
        raw = learned_pitch_arrays(clips, a.tracks)
    if a.prep_only:
        print("learned tracks in pitch units:", len(raw)); return
    fill = bool(a.gt)
    roles = {c.name: c.split for c in clips}
    kicks = {c.name: c.kicks for c in clips}
    feats = {n: frame_features(*raw[n], fill=fill) for n in raw}
    tr = [n for n in raw if roles[n] == "train"]
    allf = np.concatenate([feats[n] for n in tr])
    mu, sd = allf.mean(0), allf.std(0) + 1e-6
    norm = lambda f: ((f - mu) / sd).astype(np.float32)
    eval_feats = {n: norm(f) for n, f in feats.items()}
    gts_val = {n: kicks[n] for n in raw if roles[n] == "val"}
    nin = allf.shape[1]
    out = os.path.join(RUNS, a.name); os.makedirs(out, exist_ok=True)
    for seed in a.seeds:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = build_model("tcn", nin, 64, 6, 2).to(dev)
        if a.init:
            model.load_state_dict(torch.load(os.path.join(RUNS, a.init, "model_seed0.pt"), weights_only=False, map_location="cpu")["state"])
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0, device=dev))
        best, L = (-1, None, None, -1), 256
        for ep in range(a.epochs):
            model.train()
            xs, ys, os_, ms = [], [], [], []
            for n in tr:
                b, s, p = augment_m(raw[n][0], raw[n][1], raw[n][2], rng, ball_jitter=6.0, drop_ball=0.5)
                f = norm(frame_features(b, s, p, raw[n][3], fill=fill))
                y, off, m = targets(len(f), kicks[n], 2)
                if rng.random() < 0.4:
                    sh = rng.choice([-1, 1])
                    y, off, m = np.roll(y, sh), np.roll(off, sh), np.roll(m, sh)
                for _ in range(8):
                    st = rng.integers(0, len(f) - L)
                    xs.append(f[st:st + L]); ys.append(y[st:st + L]); os_.append(off[st:st + L]); ms.append(m[st:st + L])
            idx = rng.permutation(len(xs))
            for i in range(0, len(idx), 32):
                bi = idx[i:i + 32]
                loss = window_loss(model, [xs[j] for j in bi], [ys[j] for j in bi], [os_[j] for j in bi],
                                   [ms[j] for j in bi], bce, 0.5, dev)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            if (ep + 1) % 3 == 0:
                preds = predict(model, {n: eval_feats[n] for n in gts_val}, dev)
                f1v, thr = best_threshold(preds, gts_val)
                if f1v > best[0]:
                    best = (f1v, thr, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep + 1)
        model.load_state_dict(best[2])
        preds = predict(model, eval_feats, dev)
        np.savez_compressed(os.path.join(out, f"probs_seed{seed}.npz"), **{n: p for n, (p, o) in preds.items()})
        np.savez_compressed(os.path.join(out, f"offsets_seed{seed}.npz"), **{n: o for n, (p, o) in preds.items()})
        torch.save({"state": {k: v.cpu() for k, v in best[2].items()}, "mu": mu, "sd": sd, "nin": nin, "thr": best[1],
                    "args": dict(arch="tcn", ch=64, layers=6, offset=True, r=2, init=a.init, lr=a.lr, units="pitch")},
                   os.path.join(out, f"model_seed{seed}.pt"))
        print(f"{a.name} seed {seed}: val kick F1@2 {best[0]:.3f} at epoch {best[3]}, thr {best[1]:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "pretrain", "cv", "learned"))
    ap.add_argument("--tracks", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--prep_only", action="store_true")
    ap.add_argument("--dfl", default=None)
    ap.add_argument("--name", default="dfl_pre")
    ap.add_argument("--init", default=None)
    ap.add_argument("--zeroshot", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--windows", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--r", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "prep":
        if a.dfl:
            prep_dfl(a.dfl)
        prep_teamtrack()
    elif a.cmd == "pretrain":
        a.epochs = a.epochs or 30
        pretrain(a)
    elif a.cmd == "learned":
        a.epochs = a.epochs or 60
        learned(a)
    else:
        a.epochs = a.epochs or 60
        cv(a)


if __name__ == "__main__":
    main()
