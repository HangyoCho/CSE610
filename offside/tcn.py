"""Module A: dense per-frame kick detection from tracks.

Temporal heads: dilated TCN, 1-layer BiGRU, Transformer encoder, bidirectional Mamba (pure PyTorch selective scan).
Each frame gets a kick logit (targets: kick frame +-r, BCE with pos_weight) and, with --offset, a displacement to
the nearest kick (T-DEED style, SmoothL1 on frames within +-4) used to refine each detected peak.
Decoding = find_peaks on the probability with a threshold tuned on the validation clips.

  python -m offside.tcn --arch tcn --r 2 --seeds 0 1 2                 # train on train, select on val
  python -m offside.tcn --arch mamba --r 2 --offset --fold 0           # 5-fold blocked CV over train+val (fold 0..4)
  python -m offside.tcn ... --test                                      # final: also report the sealed test split
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import find_peaks

from .data import load_clips
from .features import augment, clip_arrays, frame_features
from .metrics import prf, report

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
OFF_R = 4  # offset supervised within +-4 frames of a kick


# ---------------------------------------------------------------- models (all map (B, T, F) -> (B, T, nout))
class Block(nn.Module):
    def __init__(self, ch, dil, p):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 3, padding=dil, dilation=dil)
        self.out = nn.Conv1d(ch, ch, 1)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        return x + self.out(self.drop(torch.relu(self.conv(x))))


class TCN(nn.Module):
    def __init__(self, nin, ch=64, layers=6, p=0.2, nout=1):
        super().__init__()
        self.nout = nout
        self.inp = nn.Conv1d(nin, ch, 1)
        self.blocks = nn.Sequential(*[Block(ch, 2 ** i, p) for i in range(layers)])
        self.head = nn.Conv1d(ch, nout, 1)

    def forward(self, x):
        h = self.head(self.blocks(self.inp(x.transpose(1, 2)))).transpose(1, 2)
        return h.squeeze(-1) if self.nout == 1 else h


class BiGRU(nn.Module):
    def __init__(self, nin, hid=64, p=0.2, nout=1):
        super().__init__()
        self.nout = nout
        self.inp = nn.Linear(nin, hid)
        self.gru = nn.GRU(hid, hid, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(p)
        self.head = nn.Linear(2 * hid, nout)

    def forward(self, x):
        h, _ = self.gru(torch.relu(self.inp(x)))
        h = self.head(self.drop(h))
        return h.squeeze(-1) if self.nout == 1 else h


class TransformerHead(nn.Module):
    def __init__(self, nin, d=64, layers=2, heads=4, p=0.1, nout=1):
        super().__init__()
        self.nout, self.d = nout, d
        self.inp = nn.Linear(nin, d)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, p, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, nout)

    def pos(self, T, dev):
        t = torch.arange(T, device=dev).float()[:, None]
        i = torch.arange(0, self.d, 2, device=dev).float()
        ang = t / (10000 ** (i / self.d))
        pe = torch.zeros(T, self.d, device=dev)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
        return pe

    def forward(self, x):
        h = self.inp(x) + self.pos(x.shape[1], x.device)
        h = self.head(self.enc(h))
        return h.squeeze(-1) if self.nout == 1 else h


def selective_scan(u, delta, A, B, C, D, chunk=4):
    """Mamba S6 scan without custom kernels. u, delta (b,l,d); A (d,n); B, C (b,l,n); D (d,).
    h_t = exp(delta_t A) h_{t-1} + delta_t B_t u_t ; y_t = C_t h_t + D u_t.
    Short chunks with a log-space cumsum inside; per-step log-decay clamped at -20 (exp(-20) ~ 2e-9, i.e. a reset),
    so exp(-cum) stays below exp(80) and float32 never overflows."""
    b, l, d = u.shape
    n = A.shape[1]
    dA = (delta.unsqueeze(-1) * A).clamp(min=-20.0)   # (b,l,d,n), in [-20, 0]
    dBu = (delta * u).unsqueeze(-1) * B.unsqueeze(2)  # (b,l,d,n)
    h = u.new_zeros(b, d, n)
    ys = []
    for s in range(0, l, chunk):
        a = dA[:, s:s + chunk]                        # (b,c,d,n)
        cum = torch.cumsum(a, dim=1)                  # log of prod a_1..a_t within chunk, >= -20*chunk
        # h_t = exp(cum_t) * (h0 + sum_{j<=t} exp(-cum_j) dBu_j)
        w = torch.exp(-cum)
        acc = torch.cumsum(w * dBu[:, s:s + chunk], dim=1)
        hs = torch.exp(cum) * (h.unsqueeze(1) + acc)  # (b,c,d,n)
        ys.append((hs * C[:, s:s + chunk].unsqueeze(2)).sum(-1))
        h = hs[:, -1]
    return torch.cat(ys, dim=1) + u * D


class MambaBlock(nn.Module):
    def __init__(self, d, d_state=16, expand=2, d_conv=4):
        super().__init__()
        di = expand * d
        self.norm = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * di)
        self.conv = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)
        self.dt_rank = math.ceil(d / 16)
        self.x_proj = nn.Linear(di, self.dt_rank + 2 * d_state)
        self.dt_proj = nn.Linear(self.dt_rank, di)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(di, 1))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, d)
        self.d_state = d_state

    def forward(self, x):
        l = x.shape[1]
        xz = self.in_proj(self.norm(x))
        xi, z = xz.chunk(2, dim=-1)
        xi = F.silu(self.conv(xi.transpose(1, 2))[..., :l].transpose(1, 2))
        dbc = self.x_proj(xi)
        dt, Bm, Cm = torch.split(dbc, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))
        y = selective_scan(xi, delta, -torch.exp(self.A_log), Bm, Cm, self.D)
        return x + self.out_proj(y * F.silu(z))


class BiMamba(nn.Module):
    """Forward and time-reversed Mamba stacks, concatenated (acausal, like the TCN and BiGRU)."""

    def __init__(self, nin, d=64, layers=2, p=0.1, nout=1):
        super().__init__()
        self.nout = nout
        self.inp = nn.Linear(nin, d)
        self.fw = nn.ModuleList([MambaBlock(d) for _ in range(layers)])
        self.bw = nn.ModuleList([MambaBlock(d) for _ in range(layers)])
        self.drop = nn.Dropout(p)
        self.head = nn.Linear(2 * d, nout)

    def forward(self, x):
        h = self.inp(x)
        f, b = h, h.flip(1)
        for blk in self.fw:
            f = blk(f)
        for blk in self.bw:
            b = blk(b)
        h = self.head(self.drop(torch.cat([f, b.flip(1)], -1)))
        return h.squeeze(-1) if self.nout == 1 else h


def build_model(arch, nin, ch=64, layers=6, nout=1):
    if arch == "tcn":
        return TCN(nin, ch, layers, nout=nout)
    if arch == "gru":
        return BiGRU(nin, ch, nout=nout)
    if arch == "transformer":
        return TransformerHead(nin, ch, nout=nout)
    if arch == "mamba":
        return BiMamba(nin, ch, nout=nout)
    raise ValueError(arch)


def model_from_ckpt(ck):
    a = ck["args"]
    nout = 2 if a.get("offset") else 1
    m = build_model(a["arch"], ck["nin"], a["ch"], a["layers"], nout)
    m.load_state_dict(ck["state"]); m.eval()
    return m


def split_out(out):
    """model output -> (logit, offset or None)"""
    return (out, None) if out.dim() == 2 else (out[..., 0], out[..., 1])


# ---------------------------------------------------------------- targets, decoding
def targets(T, kicks, r):
    y = np.zeros(T, np.float32)
    off = np.zeros(T, np.float32); m = np.zeros(T, np.float32)
    for k in kicks:
        y[max(0, k - r):k + r + 1] = 1
    if kicks:
        t = np.arange(T)
        ks = np.array(kicks)
        d = ks[None, :] - t[:, None]                     # (T, K) signed distance to every kick
        j = np.abs(d).argmin(1)
        near = d[np.arange(T), j]
        m = (np.abs(near) <= OFF_R).astype(np.float32)
        off = (near * m).astype(np.float32)
    return y, off, m


def decode(prob, thr, dist=5, off=None):
    peaks, _ = find_peaks(prob, height=thr, distance=dist)
    fr = [int(np.clip(round(p + off[p]), 0, len(prob) - 1)) if off is not None else int(p) for p in peaks]
    return fr, [float(prob[p]) for p in peaks]


def predict(model, feats, dev):
    model.eval()
    out = {}
    with torch.no_grad():
        for name, f in feats.items():
            lg, off = split_out(model(torch.from_numpy(f)[None].to(dev)))
            out[name] = (torch.sigmoid(lg)[0].cpu().numpy(), None if off is None else off[0].cpu().numpy())
    return out


def best_threshold(preds, gts, tol=2):
    best = (-1, 0.5)
    for thr in np.arange(0.1, 0.95, 0.025):
        f = prf({n: decode(p, thr, off=o) for n, (p, o) in preds.items()}, gts, tol)["F1"]
        if f > best[0]:
            best = (f, float(thr))
    return best


def fold_roles(clips, k, n_folds=5):
    """Blocked CV over train+val in time order: block k = outer test, block k+1 = inner val, rest = train."""
    names = sorted(c.name for c in clips if c.split in ("train", "val"))
    blocks = np.array_split(np.array(names), n_folds)
    roles = {n: "train" for n in names}
    for n in blocks[k]:
        roles[n] = "foldtest"
    for n in blocks[(k + 1) % n_folds]:
        roles[n] = "val"
    return roles


# ---------------------------------------------------------------- training
def learned_arrays(clips, dirs):
    """{clip: (ball, seen, players, teams, fill=False)} from offside.track_pipeline outputs (same as eval_learned)."""
    from .eval_learned import load_pred, pred_ball
    out = {}
    for c in clips:
        for d in dirs:
            f = os.path.join(d, c.name + ".npz")
            if os.path.exists(f):
                pb, pents, bconf = load_pred(f)
                T = min(len(pb), 900)
                pball, pseen = pred_ball(pb, bconf)
                ctr = pb[:T, :-1, :2] + pb[:T, :-1, 2:] / 2
                out[c.name] = (pball[:T], pseen[:T], ctr, np.array([int(e[0]) for e in pents[:-1]]), False)
                break
    return out


def video_features(args, raw, roles):
    """{clip: (T, k)} ResNet18 crop features (offside.video_feats) reduced by a PCA fitted on the train clips' frames"""
    full = {}
    for n in raw:
        base = n.split("#")[0]
        if base not in full:
            full[base] = np.load(os.path.join(args.video, base + ".npy")).astype(np.float32)
    tr = np.concatenate([full[n.split("#")[0]] for n in raw if roles.get(n) == "train" and "#" not in n])
    mean = tr.mean(0)
    _, _, Vt = np.linalg.svd(tr[::4] - mean, full_matrices=False)
    comp = Vt[:args.video_dim]
    return {n: (v - mean) @ comp.T for n, v in full.items()}


def run(args, seed, clips, dev, roles):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    clips = [c for c in clips if c.name in roles]
    raw = {c.name: (*clip_arrays(c), True) for c in clips}       # (ball, seen, players, teams, fill)
    kicks = {c.name: c.kicks for c in clips}
    if args.tracks:                                               # learned tracks replace (or join) the GT tracks
        lt = learned_arrays(clips, args.tracks)
        if args.tracks_mode == "both":
            for n in list(raw):
                if n in lt and roles[n] == "train":
                    raw[n + "#gt"] = raw[n]; kicks[n + "#gt"] = kicks[n]; roles = {**roles, n + "#gt": "train"}
        miss = [n for n in raw if "#" not in n and n not in lt]
        if miss:
            raise SystemExit(f"no learned tracks for {len(miss)} clips, e.g. {miss[:3]}")
        raw.update({n: a for n, a in lt.items() if n in raw})
    cols = slice(0, 11) if args.feat == "ball" else slice(None)
    V = video_features(args, raw, roles) if getattr(args, "video", None) else None

    def ff(b, s, p, t, fill, name=None):
        f = frame_features(b, s, p, t, fill=fill)[:, cols]
        if V is not None:                                          # appearance of the ball crop, PCA-reduced
            v = V[name.split("#")[0]][:len(f)]
            f = np.c_[f, np.pad(v, ((0, len(f) - len(v)), (0, 0)))]
        return f
    feats = {n: ff(*a, name=n) for n, a in raw.items()}
    tr = [n for n in feats if roles[n] == "train"]
    allf = np.concatenate([feats[n] for n in tr])
    mu, sd = allf.mean(0), allf.std(0) + 1e-6
    norm = lambda f: ((f - mu) / sd).astype(np.float32)
    eval_feats = {n: norm(f) for n, f in feats.items()}
    nin = allf.shape[1]
    model = build_model(args.arch, nin, args.ch, args.layers, 2 if args.offset else 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(args.pos_weight, device=dev))
    gts_val = {n: kicks[n] for n in feats if roles[n] == "val"}
    best = (-1, None, None, -1)
    L = args.win
    for ep in range(args.epochs):
        model.train()
        xs, ys, os_, ms = [], [], [], []
        for n in tr:
            b, s, p, t, fill = raw[n]
            if args.aug:
                b, s, p = augment(b, s, p, rng, ball_jitter=args.ball_jitter, drop_ball=args.drop_ball)
            f = norm(ff(b, s, p, t, fill, name=n))
            y, off, m = targets(len(f), kicks[n], args.r)
            if args.label_jitter and rng.random() < 0.4:
                sh = rng.choice([-1, 1])
                y, off, m = np.roll(y, sh), np.roll(off, sh), np.roll(m, sh)
            for _ in range(args.win_per_clip):
                st = rng.integers(0, len(f) - L)
                xs.append(f[st:st + L]); ys.append(y[st:st + L]); os_.append(off[st:st + L]); ms.append(m[st:st + L])
        idx = rng.permutation(len(xs))
        for i in range(0, len(idx), args.bs):
            bi = idx[i:i + args.bs]
            x = torch.from_numpy(np.stack([xs[j] for j in bi])).to(dev)
            y = torch.from_numpy(np.stack([ys[j] for j in bi])).to(dev)
            lg, off = split_out(model(x))
            loss = bce(lg, y)
            if off is not None:
                o = torch.from_numpy(np.stack([os_[j] for j in bi])).to(dev)
                m = torch.from_numpy(np.stack([ms[j] for j in bi])).to(dev)
                loss = loss + args.off_w * (F.smooth_l1_loss(off, o, reduction="none") * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if (ep + 1) % args.eval_every == 0:
            preds = predict(model, {n: eval_feats[n] for n in gts_val}, dev)
            f, thr = best_threshold(preds, gts_val)
            if f > best[0]:
                best = (f, thr, {k: v.clone() for k, v in model.state_dict().items()}, ep + 1)
    model.load_state_dict(best[2])
    preds = predict(model, {n: f for n, f in eval_feats.items() if "#" not in n}, dev)
    return dict(val_f1=best[0], thr=best[1], epoch=best[3], preds=preds,
                params=sum(p.numel() for p in model.parameters()),
                ckpt={"state": {k: v.cpu() for k, v in best[2].items()}, "mu": mu, "sd": sd, "nin": nin})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="tcn", choices=("tcn", "gru", "transformer", "mamba"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--eval_every", type=int, default=3)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--win", type=int, default=256)
    ap.add_argument("--win_per_clip", type=int, default=8)
    ap.add_argument("--r", type=int, default=1)
    ap.add_argument("--pos_weight", type=float, default=5.0)
    ap.add_argument("--offset", action="store_true", help="add the displacement head (T-DEED style)")
    ap.add_argument("--off_w", type=float, default=0.5)
    ap.add_argument("--aug", type=int, default=1)
    ap.add_argument("--label_jitter", type=int, default=1)
    ap.add_argument("--ball_jitter", type=float, default=1.0, help=">1: per-clip ball noise sigma ~ U(0, value) px")
    ap.add_argument("--drop_ball", type=float, default=0.1)
    ap.add_argument("--feat", default="all", choices=("all", "ball"), help="ball = ball-state columns only")
    ap.add_argument("--fold", type=int, default=None, help="blocked 5-fold CV over train+val (0..4); test stays sealed")
    ap.add_argument("--name", default=None)
    ap.add_argument("--test", action="store_true", help="also report test (do this once, at the end)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--tracks", nargs="*", default=None, help="dirs of learned tracks (offside.track_pipeline) to train/evaluate on")
    ap.add_argument("--tracks_mode", default="learned", choices=("learned", "both"), help="both: train clips also keep their GT-track copy")
    ap.add_argument("--video", default=None, help="dir of per-clip ResNet18 crop features (offside.video_feats)")
    ap.add_argument("--video_dim", type=int, default=32, help="PCA dimensions kept from the 512-d crop features")
    args = ap.parse_args()
    if args.cpu:
        dev = torch.device("cpu")
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    else:
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    name = args.name or f"{args.arch}_r{args.r}_pw{args.pos_weight:g}_L{args.layers}"
    if args.fold is not None:
        name += f"_fold{args.fold}"
    out = os.path.join(RUNS, name); os.makedirs(out, exist_ok=True)
    clips = load_clips()
    if args.fold is not None:
        roles = fold_roles(clips, args.fold)
        report_splits = ("val", "foldtest")
    else:
        roles = {c.name: c.split for c in clips}
        report_splits = ("train", "val", "test") if args.test else ("train", "val")
    if args.tracks and not args.test:                             # no learned tracks are made for the sealed test clips
        roles = {n: s for n, s in roles.items() if s != "test"}
    gts = {s: {c.name: c.kicks for c in clips if roles.get(c.name) == s} for s in ("train", "val", "test", "foldtest")}
    summary = []
    for seed in args.seeds:
        t0 = time.time()
        r = run(args, seed, clips, dev, roles)
        print(f"[{name} seed {seed}] params {r['params']}, best val F1@2 {r['val_f1']:.3f} at epoch {r['epoch']}, "
              f"thr {r['thr']:.3f}, {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(os.path.join(out, f"probs_seed{seed}.npz"), **{n: p for n, (p, o) in r["preds"].items()})
        if args.offset:
            np.savez_compressed(os.path.join(out, f"offsets_seed{seed}.npz"), **{n: o for n, (p, o) in r["preds"].items()})
        torch.save({**r["ckpt"], "args": vars(args), "thr": r["thr"]}, os.path.join(out, f"model_seed{seed}.pt"))
        row = {"seed": seed, "thr": r["thr"], "epoch": r["epoch"], "params": r["params"]}
        for s in report_splits:
            pred = {n: decode(p, r["thr"], off=o) for n, (p, o) in r["preds"].items() if n in gts[s]}
            rows, apv, med = report(pred, gts[s], f"  {name} s{seed} [{s}]")
            row[s] = {"F1": {t: rows[t]["F1"] for t in rows}, "P2": rows[2]["P"], "R2": rows[2]["R"],
                      "mAP": apv, "med_err": med}
        summary.append(row)
    json.dump({"args": vars(args), "seeds": summary}, open(os.path.join(out, "summary.json"), "w"), indent=1)
    for s in report_splits[1:] if args.fold is None else ("foldtest",):
        f2 = [r[s]["F1"][2] for r in summary]; f5 = [r[s]["F1"][5] for r in summary]
        m2 = [r[s]["mAP"][2] for r in summary]
        print(f"{name} [{s}] F1@2 {np.mean(f2):.3f}±{np.std(f2):.3f}  F1@5 {np.mean(f5):.3f}±{np.std(f5):.3f}  "
              f"mAP@2 {np.mean(m2):.3f}±{np.std(m2):.3f}  (n={len(summary)} seeds)", flush=True)


if __name__ == "__main__":
    main()
