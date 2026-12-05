"""Pixel-input end-to-end offside model: 1280x720 video frames -> kick frames AND offside players, one network.

At inference the only input is the video. There is no detector, tracker, homography or rule: one network trained with
one combined loss maps pixels to (a) a per-frame kick probability and (b) a per-frame heatmap of offside-position
players, read out at the kick frames.

  per frame : ImageNet ResNet18 (fine-tuned, frozen BN) -> C5 tokens + 2-layer Transformer (global context: which team
              kicks, where the second-last defender is) -> FPN to stride 4 -> heatmap head
              [team0 players, team1 players, ball, offside players] at 320x180
  per clip  : frame vector = [mean context token, ball-attended stride-4 feature, soft-argmax ball x/y, ball peak]
              -> dilated temporal convs -> kick logit per frame
Training targets (train clips only):
  kick     : labelled kick frames, +-2 frames positive (as the TCN)
  offside  : human labels at labelled kick frames +-1; on every other frame the geometric rule computed on the
             dataset's ground-truth boxes (a teacher; the network never sees boxes or the rule at inference)
  players / ball : centres of the dataset's ground-truth boxes (auxiliary, as the YOLO training data)
Evaluation (val): kick F1@0/1/2; offside player F1 at labelled kick frames (cell 3) and at its own kick frames (cell 4).
Heatmap peaks are named by Hungarian matching to ground-truth box centres within 30 px, as for the learned tracks.

--geo (pitch-frame variant): the network also finds the 6 pitch landmarks (4 corners, both ends of the halfway line)
with a soft-argmax head on stride-8 features, solves the image->pitch homography from them by a differentiable DLT,
and gives every context token and every stride-4 head cell its pitch coordinates (Fourier features) instead of an
image-grid position. The offside decision is then made in pitch coordinates, as the rule is. Landmarks are supervised
with the white-line homography points (offside.pitch) as an auxiliary target; at inference the network uses its own.

  python -m offside.e2e_pixel prep                      # -> runs/pixel_targets.pkl
  python -m offside.e2e_pixel train --name pix_s0 --seed 0
  python -m offside.e2e_pixel train --smoke             # a few steps, memory and speed
"""
import argparse
import json
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint

from .data import ball_track, defends_left, load_clips
from .metrics import match, prf
from .rule_offside import Counter, rule_at_pitch
from .tcn import decode, targets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
FRAMES = os.path.join(RUNS, "frames720")
TGT = os.path.join(RUNS, "pixel_targets.pkl")
DOWN = 12.0                      # 4K px per heatmap cell (3840 / 1280 * stride 4)
HM = (180, 320)
VIDEO_T = 900                    # frames per clip video
SIG = (1.5, 1.5, 1.0, 1.5)       # gaussian sigma per channel, heatmap cells
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
# pitch landmarks of offside.pitch.PITCH_PTS in normalised pitch coordinates (x / 52.5 - 1, y / 34 - 1)
PITCH_N = torch.tensor([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [0, 1]], dtype=torch.float32)
FLIP_KP = [3, 2, 1, 0, 5, 4]     # landmark order after a top/bottom image mirror


# ---------------------------------------------------------------- targets
def prep(args):
    from .pitch import PitchMap
    pm = PitchMap()
    out = []
    for c in load_clips(("train",)):
        T = min(c.T, VIDEO_T)                               # 6 CSVs run 3-6 rows past the 900 video frames
        ball, seen = ball_track(c)
        lt = defends_left(c)
        ctr = c.centers()
        human = {}
        for k in c.kicks:
            for t in (k - 1, k, k + 1):
                if 0 <= t < T:
                    human[t] = c.offside[k]
        idx = {e: j for j, e in enumerate(c.ents)}
        cen = [[], [], [], []]
        n_teacher = 0
        for t in range(T):
            for ch, team in ((0, "0"), (1, "1")):
                js = [j for j, e in enumerate(c.ents[:-1]) if e[0] == team and not np.isnan(ctr[t, j, 0])]
                cen[ch].append(ctr[t, js] / DOWN if js else np.zeros((0, 2)))
            cen[2].append(ctr[t, c.ball_idx] / DOWN if seen[t] else None)
            if t in human:
                off = human[t]
            else:
                off = rule_at_pitch(c.boxes, c.ents, ball, t, lt, pm.H(c.name, t))[0]
                n_teacher += len(off)
            js = [idx[e] for e in off if e in idx and not np.isnan(ctr[t, idx[e], 0])]
            cen[3].append(ctr[t, js] / DOWN if js else np.zeros((0, 2)))
        y, _, _ = targets(T, c.kicks, 2)
        keys, pts = pm.k[c.name]                            # white-line landmarks (4K px), interpolated per frame
        kp = np.stack([np.stack([np.interp(np.arange(T), keys, pts[:, j, dd]) for dd in range(2)], -1)
                       for j in range(6)], 1)
        kp = np.stack([kp[..., 0] / 1920.0 - 1.0, kp[..., 1] / 1080.0 - 1.0], -1).astype(np.float32)
        out.append(dict(name=c.name, T=T, kicks=c.kicks, y=np.asarray(y, np.float32), cen=cen, kp=kp))
        print(f"{c.name}: kicks {len(c.kicks)}, teacher offside player-frames {n_teacher}", flush=True)
    pickle.dump(out, open(TGT, "wb"))
    print("saved", TGT, len(out), "clips")


def draw(h, pts, sig):
    """CenterNet target: gaussian peaked at 1 on the integer cell of each centre."""
    r = int(3 * sig) + 1
    H, W = h.shape
    for x, y in pts:
        xi, yi = int(round(float(x))), int(round(float(y)))
        x0, x1, y0, y1 = max(0, xi - r), min(W, xi + r + 1), max(0, yi - r), min(H, yi + r + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        xs = np.arange(x0, x1) - xi
        ys = np.arange(y0, y1) - yi
        g = np.exp(-(ys[:, None] ** 2 + xs[None, :] ** 2) / (2 * sig * sig))
        h[y0:y1, x0:x1] = np.maximum(h[y0:y1, x0:x1], g)


def read_frames(name, ts, pool=None):
    f = lambda t: cv2.imread(os.path.join(FRAMES, name, f"{t:04d}.jpg"))[..., ::-1]
    ims = list(pool.map(f, ts)) if pool else [f(t) for t in ts]
    return np.stack(ims)


class Windows(torch.utils.data.Dataset):
    def __init__(self, data, items, W):
        self.data, self.items, self.W = data, items, W

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ci, st, flip = self.items[i]
        d = self.data[ci]
        ts = range(st, st + self.W)
        imgs = read_frames(d["name"], ts)
        hm = np.zeros((self.W, 4, *HM), np.float16)
        bmask = np.ones(self.W, np.float32)
        for j, t in enumerate(ts):
            for ch in (0, 1, 3):
                draw(hm[j, ch], d["cen"][ch][t], SIG[ch])
            if d["cen"][2][t] is None:
                bmask[j] = 0.0
            else:
                draw(hm[j, 2], [d["cen"][2][t]], SIG[2])
        kp = d["kp"][st:st + self.W].copy() if "kp" in d else np.zeros((self.W, 6, 2), np.float32)
        if flip:                                            # top/bottom mirror keeps attack directions
            imgs = imgs[:, ::-1]
            hm = hm[:, :, ::-1]
            kp = kp[:, FLIP_KP]
            kp[..., 1] *= -1
        return (torch.from_numpy(np.ascontiguousarray(imgs)), torch.from_numpy(np.ascontiguousarray(hm)),
                torch.from_numpy(bmask), torch.from_numpy(d["y"][st:st + self.W].copy()), torch.from_numpy(kp),
                torch.tensor(1.0))                                  # kick-loss weight (0 for synthetic DFL windows)


def worker_init(_):
    cv2.setNumThreads(1)            # shared server: one thread per loader worker
    torch.set_num_threads(1)


def sample_items(data, rng, per_clip, W):
    items = []
    for ci, d in enumerate(data):
        for _ in range(per_clip):
            if d["kicks"] and rng.random() < 0.5:           # half of the windows contain a labelled kick
                k = d["kicks"][rng.integers(len(d["kicks"]))]
                st = int(np.clip(k - rng.integers(4, W - 4), 0, d["T"] - W))
            else:
                st = int(rng.integers(0, d["T"] - W))
            items.append((ci, st, bool(rng.random() < 0.5)))
    rng.shuffle(items)
    return items


# ---------------------------------------------------------------- model
class TBlock(nn.Module):
    def __init__(self, ch, dil, p):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, 3, padding=dil, dilation=dil)
        self.c2 = nn.Conv1d(ch, ch, 1)
        self.n = nn.GroupNorm(8, ch)
        self.d = nn.Dropout(p)

    def forward(self, x):
        return x + self.c2(self.d(F.gelu(self.n(self.c1(x)))))


def conv3(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(inplace=True))


class PixelE2E(nn.Module):
    def __init__(self, d=256, td=128, t_layers=4, ctx_layers=2):
        super().__init__()
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
                                        norm_layer=torchvision.ops.FrozenBatchNorm2d)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)        # stride 4, 64
        self.l2, self.l3, self.l4 = r.layer2, r.layer3, r.layer4                      # 8/128, 16/256, 32/512
        self.c5 = nn.Conv2d(512, d, 1)
        self.pos = nn.Parameter(torch.randn(1, d, 23, 40) * 0.02)
        lay = nn.TransformerEncoderLayer(d, 8, 2 * d, 0.1, batch_first=True, norm_first=True)
        self.ctx = nn.TransformerEncoder(lay, ctx_layers, enable_nested_tensor=False)
        self.top5 = nn.Conv2d(d, 128, 1)
        self.lat4 = nn.Conv2d(256, 128, 1)
        self.lat3 = nn.Conv2d(128, 128, 1)
        self.sm3 = conv3(128, 128)
        self.p3to2 = nn.Conv2d(128, 64, 1)
        self.lat2 = nn.Conv2d(64, 64, 1)
        self.sm2 = conv3(64, 64)
        self.head = nn.Sequential(conv3(64, 64), nn.Conv2d(64, 4, 1))
        nn.init.constant_(self.head[-1].bias, -2.19)
        self.fproj = nn.Linear(d + 64 + 3, td)
        self.tcn = nn.Sequential(*[TBlock(td, 2 ** i, 0.1) for i in range(t_layers)])
        self.kick = nn.Conv1d(td, 1, 1)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, HM[0]), torch.linspace(-1, 1, HM[1]), indexing="ij")
        self.register_buffer("gx", xs.reshape(-1), persistent=False)
        self.register_buffer("gy", ys.reshape(-1), persistent=False)

    def backbone(self, x):
        """ResNet stages; with self.fine_ckpt (temporal-shift training on whole windows) each stage is checkpointed
        on its own, so a 32-frame window fits in the GPU budget."""
        if self.training and getattr(self, "fine_ckpt", False):
            run = lambda m, v: checkpoint(m, v, use_reentrant=False)
        else:
            run = lambda m, v: m(v)
        c2 = run(self.stem, x)
        c3 = run(self.l2, c2)
        c4 = run(self.l3, c3)
        return c2, c3, c4, run(self.l4, c4)

    def ctx_input(self, x, kp_in=None):
        """backbone; context-token input (n, L, d) with its position encoding; grid; landmarks; homography."""
        c2, c3, c4, c5 = self.backbone(x)
        z = self.c5(c5)
        n, d, h, w = z.shape
        pos = self.pos if self.pos.shape[2:] == (h, w) else F.interpolate(self.pos, size=(h, w), mode="bilinear")
        return c2, c3, c4, (z + pos).flatten(2).transpose(1, 2), (h, w), None, None

    def head_input(self, p2, Hn):
        return p2

    def frames(self, x, kp_in=None):
        """x (N,3,720,1280) normalised -> heatmap logits (N,4,180,320), frame vectors (N, d+67), landmarks (N,6,2)
        (empty for the image-grid model)."""
        c2, c3, c4, tin, (h, w), kp, Hn = self.ctx_input(x, kp_in)
        n = x.shape[0]
        tok = self.ctx(tin)
        z = tok.transpose(1, 2).reshape(n, -1, h, w)
        p4 = self.lat4(c4) + F.interpolate(self.top5(z), size=c4.shape[2:])
        p3 = self.sm3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:]))
        p2 = self.sm2(self.lat2(c2) + F.interpolate(self.p3to2(p3), size=c2.shape[2:]))
        hm = self.head(self.head_input(p2, Hn))
        bl = hm[:, 2].flatten(1).float()
        a = torch.softmax(bl, 1)
        bf = torch.einsum("nk,nck->nc", a, p2.flatten(2).float())
        bxy = torch.stack([(a * self.gx).sum(1), (a * self.gy).sum(1)], 1)
        f = torch.cat([tok.mean(1).float(), bf, bxy, bl.max(1, keepdim=True).values], 1)
        lines = getattr(self, "_lines", None)
        self._lines = None
        return (hm, f, (kp if kp is not None else hm.new_zeros(0)),
                (lines if lines is not None and lines.numel() else hm.new_zeros(0)))

    def temporal(self, f):
        """f (b,T,F) -> kick logits (b,T)."""
        return self.kick(self.tcn(self.fproj(f).transpose(1, 2)))[:, 0]


def dlt(src, dst):
    """Differentiable homography from 6 correspondences: src (n,6,2) normalised image, dst (6,2) normalised pitch
    -> H (n,3,3) with H[2,2] = 1, least squares on the 12 DLT equations (float32)."""
    n = src.shape[0]
    u, v = src[..., 0], src[..., 1]
    X, Y = dst[:, 0].expand(n, -1), dst[:, 1].expand(n, -1)
    z, o = torch.zeros_like(u), torch.ones_like(u)
    A = torch.cat([torch.stack([u, v, o, z, z, z, -u * X, -v * X], -1),
                   torch.stack([z, z, z, u, v, o, -u * Y, -v * Y], -1)], 1)
    b = torch.cat([X, Y], 1)[..., None]
    At = A.transpose(1, 2)
    h = torch.linalg.solve(At @ A + 1e-6 * torch.eye(8, device=A.device), At @ b)[..., 0]
    return torch.cat([h, torch.ones(n, 1, device=h.device)], 1).view(n, 3, 3)


def warp(Hn, pts):
    """pts (L,2) normalised image -> (n,L,2) normalised pitch."""
    ph = torch.cat([pts, torch.ones_like(pts[:, :1])], 1)[None] @ Hn.transpose(1, 2)
    w = ph[..., 2:]
    w = torch.where(w.abs() < 1e-3, torch.full_like(w, 1e-3), w)
    return (ph[..., :2] / w).clamp(-3, 3)


def fourier(p, nf):
    """(..., 2) -> (..., 2 + 4 nf): the coordinates and sin/cos at nf octaves."""
    a = p[..., None] * (2.0 ** torch.arange(nf, device=p.device) * np.pi)
    return torch.cat([p, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], -1)


class PixelE2EGeo(PixelE2E):
    """Pitch-frame variant: own landmark head + DLT homography -> pitch-coordinate position encodings."""

    def __init__(self, d=256, td=128, t_layers=4, ctx_layers=2, nf=6, lines=False):
        super().__init__(d, td, t_layers, ctx_layers)
        self.nf = nf
        self.lines = lines
        if lines:   # line maps at stride 4 (c2 + upsampled c3) -> weighted least-squares lines -> 6 intersections
            self.lh_c3 = nn.Conv2d(128, 64, 1)
            self.lh = nn.Sequential(conv3(128, 64), conv3(64, 64), nn.Conv2d(64, 5, 1))
            nn.init.constant_(self.lh[-1].bias, -3.0)
            ys, xs = torch.meshgrid((torch.arange(HM[0]) + 0.5) * 4, (torch.arange(HM[1]) + 0.5) * 4, indexing="ij")
            self.register_buffer("pix_grid", torch.stack([xs, ys], -1).reshape(-1, 2), persistent=False)
        pe = 2 + 4 * nf
        self.kp = nn.Sequential(conv3(128, 64), conv3(64, 64), nn.Conv2d(64, 6, 1))     # on stride-8 features
        self.tpe = nn.Sequential(nn.Linear(pe, d), nn.GELU(), nn.Linear(d, d))
        self.head = nn.Sequential(conv3(64 + pe, 64), nn.Conv2d(64, 4, 1))
        nn.init.constant_(self.head[-1].bias, -2.19)
        self.register_buffer("pitch_n", PITCH_N.clone(), persistent=False)
        ys, xs = torch.meshgrid((torch.arange(HM[0]) + 0.5) * 4 / 360 - 1, (torch.arange(HM[1]) + 0.5) * 4 / 640 - 1,
                                indexing="ij")
        self.register_buffer("map_grid", torch.stack([xs, ys], -1).reshape(-1, 2), persistent=False)

    def landmarks(self, c3):
        lg = self.kp(c3).float()
        n, k, h, w = lg.shape
        a = torch.softmax(lg.flatten(2), -1).view(n, k, h, w)
        xs = (torch.arange(w, device=lg.device) + 0.5) / w * 2 - 1
        ys = (torch.arange(h, device=lg.device) + 0.5) / h * 2 - 1
        return torch.stack([(a.sum(2) * xs).sum(-1), (a.sum(3) * ys).sum(-1)], -1)

    def landmarks_all(self, c2, c3):
        """(landmarks (n,6,2) normalised image coordinates, line logits (n,5,180,320) or empty)."""
        if not self.lines:
            return self.landmarks(c3), c3.new_zeros(0)
        up = F.interpolate(self.lh_c3(c3), size=c2.shape[2:], mode="bilinear", align_corners=False)
        lg = self.lh(torch.cat([c2, up], 1)).float()
        return lines_to_landmarks(lg, self.pix_grid), lg

    def landmarks_x(self, x):
        c2 = self.stem(x)
        return self.landmarks_all(c2, self.l2(c2))[0]

    def ctx_input(self, x, kp_in=None):
        c2, c3, c4, c5 = self.backbone(x)
        z = self.c5(c5)
        n, d, h, w = z.shape
        kp, self._lines = self.landmarks_all(c2, c3)
        with torch.autocast("cuda", enabled=False):
            # stop-gradient: the landmarks learn only from their own target. With gradients from the offside / kick
            # losses flowing through the DLT, the landmarks drifted away (landmark L1 0.04 -> 0.22 in 2 epochs).
            Hn = dlt((kp.detach() if kp_in is None else kp_in).float(), self.pitch_n)
            ys, xs = torch.meshgrid((torch.arange(h, device=x.device) + 0.5) * 32 / 360 - 1,
                                    (torch.arange(w, device=x.device) + 0.5) * 32 / 640 - 1, indexing="ij")
            tp = warp(Hn, torch.stack([xs, ys], -1).reshape(-1, 2))            # (n, L, 2) pitch coordinates
            pe = fourier(tp, self.nf)
        tin = z.flatten(2).transpose(1, 2) + self.tpe(pe.to(z.dtype))
        return c2, c3, c4, tin, (h, w), kp, Hn

    def head_input(self, p2, Hn):
        with torch.autocast("cuda", enabled=False):
            mp = fourier(warp(Hn, self.map_grid), self.nf)                      # (n, 180*320, pe)
        mp = mp.transpose(1, 2).reshape(p2.shape[0], -1, *HM).to(p2.dtype)
        return torch.cat([p2, mp], 1)


LINES = ((0, 1), (3, 2), (0, 3), (1, 2), (4, 5))   # top / bottom touchline, left / right goal line, halfway (landmarks)


def lines_to_landmarks(lg, grid):
    """Differentiable version of the white-line method: each of the 5 line maps -> weighted total-least-squares line
    (pixels of the 1280x720 frame), then the 6 landmarks as line intersections, returned in normalised coordinates."""
    # only cells the map calls "line" (p > 0.5) get weight: with soft weights everywhere, 57,600 background cells at
    # p ~ 0.05 outweighed the few hundred line cells and pulled every fit to the image centre (948 px landmark error)
    w = (torch.sigmoid(lg.flatten(2)) - 0.5).clamp(min=0) * 2               # (n, 5, HW)
    sw = w.sum(-1).clamp(min=1e-6)
    mu = torch.einsum("nlk,kd->nld", w, grid) / sw[..., None]             # (n, 5, 2)
    gx, gy = grid[:, 0], grid[:, 1]
    dx, dy = gx[None, None] - mu[..., :1], gy[None, None] - mu[..., 1:]
    cxx, cyy, cxy = ((w * dx * dx).sum(-1) / sw, (w * dy * dy).sum(-1) / sw, (w * dx * dy).sum(-1) / sw)
    th = 0.5 * torch.atan2(2 * cxy, cxx - cyy)                              # principal direction
    nrm = torch.stack([-torch.sin(th), torch.cos(th)], -1)                  # line normal
    c = (nrm * mu).sum(-1)

    def ix(i, j):
        A = torch.stack([nrm[:, i], nrm[:, j]], 1)
        b = torch.stack([c[:, i], c[:, j]], 1)[..., None]
        det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
        det = torch.where(det.abs() < 1e-6, torch.full_like(det, 1e-6), det)
        x = (b[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * b[:, 1, 0]) / det
        y = (A[:, 0, 0] * b[:, 1, 0] - b[:, 0, 0] * A[:, 1, 0]) / det
        return torch.stack([x / 640.0 - 1, y / 360.0 - 1], -1)
    T, B, Lf, Rt, Hw = range(5)
    return torch.stack([ix(T, Lf), ix(T, Rt), ix(B, Rt), ix(B, Lf), ix(Hw, T), ix(Hw, B)], 1)


def line_targets(kp, grid, sig_cells=1.0):
    """Soft line masks (n,5,180,320) from landmarks (n,6,2): distance of every stride-4 cell to each line segment."""
    P = torch.stack([(kp[..., 0] + 1) * 640.0, (kp[..., 1] + 1) * 360.0], -1)  # pixels
    out = []
    for a, b in LINES:
        A, Bp = P[:, a][:, None], P[:, b][:, None]                             # (n,1,2)
        ab = Bp - A
        t = (((grid[None] - A) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-6)).clamp(-0.02, 1.02)
        d = (grid[None] - (A + t[..., None] * ab)).norm(dim=-1) / 4.0          # in cells
        out.append(torch.exp(-0.5 * (d / sig_cells) ** 2))
    return torch.stack(out, 1).view(kp.shape[0], 5, *HM)


class TemporalShift(nn.Module):
    """TSM (Lin et al., ICCV 2019), residual form: before a block's first conv, 1/8 of the channels take the previous
    frame's values and 1/8 the next frame's. The batch is one run of consecutive frames (a training window, or a
    sequential inference batch); the ends are zero-padded."""

    def __init__(self, conv, div=8):
        super().__init__()
        self.conv, self.div = conv, div

    def forward(self, x):
        f = x.shape[1] // self.div
        out = torch.zeros_like(x)
        out[1:, :f] = x[:-1, :f]
        out[:-1, f:2 * f] = x[1:, f:2 * f]
        out[:, 2 * f:] = x[:, 2 * f:]
        return self.conv(out)


def add_tsm(model):
    for layer in (model.stem[4], model.l2, model.l3, model.l4):
        for blk in layer:
            blk.conv1 = TemporalShift(blk.conv1)
    model.tsm = True
    return model


def build_model(a):
    """a: dict of training args (summary.json "args" or vars(argparse))."""
    kw = dict(td=a.get("td", 128), t_layers=a.get("t_layers", 4), ctx_layers=a.get("ctx_layers", 2))
    if a.get("geo") or a.get("calib"):
        m = PixelE2EGeo(nf=a.get("nf", 6), lines=bool(a.get("lines")), **kw)
        m.calib = bool(a.get("calib"))          # homography from the white lines (camera calibration input)
    else:
        m = PixelE2E(**kw)
    if a.get("tsm"):
        add_tsm(m)
        m.fine_ckpt = True
    return m


def focal(logits, gt, bmask):
    """CenterNet focal loss per channel, each normalised by max(its number of peaks, number of frames) so that windows
    without offside players (most of them) do not blow up the offside term; ball masked where unannotated."""
    x = logits.float()
    gt = gt.float()
    pos = gt.eq(1).float()
    lp, ln = F.logsigmoid(x), F.logsigmoid(-x)
    p = x.sigmoid()
    l = -(lp * (1 - p) ** 2 * pos + ln * p ** 2 * (1 - gt) ** 4 * (1 - pos))
    m = torch.ones_like(l[:, :1, :1, :1]).repeat(1, 4, 1, 1)
    m[:, 2, 0, 0] = bmask
    l = l * m
    out = []
    for ch in range(4):
        out.append(l[:, ch].sum() / pos[:, ch].sum().clamp(min=float(l.shape[0])))
    return out


def norm_img(u8, dev, jitter=None):
    x = u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if jitter is not None:
        c, b = jitter
        x = (x * c + b).clamp(0, 1)
    return (x - MEAN.to(dev)) / STD.to(dev)


# ---------------------------------------------------------------- inference and scoring
@torch.no_grad()
def clip_landmarks(model, name, T, dev, bs=32):
    """The --geo model's own landmarks for every frame of a clip, (T, 6, 2) normalised image coordinates."""
    model.eval()
    out = []
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, T, bs):
            x = norm_img(torch.from_numpy(read_frames(name, list(range(i, min(T, i + bs))), pool)), dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(model.landmarks_x(x).float().cpu().numpy())
    return np.concatenate(out)


_PM = None


def whiteline_landmarks(name, T):
    """The 6 landmarks of the white-line homography (offside.pitch, keyframes every 10 frames, interpolated), as
    normalised image coordinates (T, 6, 2): the camera calibration input of the --calib variant."""
    global _PM
    if _PM is None:
        from .pitch import PitchMap
        _PM = PitchMap()
    keys, pts = _PM.k[name]
    kp = np.stack([np.stack([np.interp(np.arange(T), keys, pts[:, j, dd]) for dd in range(2)], -1) for j in range(6)], 1)
    return np.stack([kp[..., 0] / 1920.0 - 1.0, kp[..., 1] / 1080.0 - 1.0], -1).astype(np.float32)


def landmarks_for(model, name, T, dev, smooth=0):
    """Landmarks the --geo model uses at inference: white-line calibration (--calib), or its own (optionally smoothed)."""
    if getattr(model, "calib", False):
        return whiteline_landmarks(name, T)
    if smooth:
        return smooth_landmarks(clip_landmarks(model, name, T, dev), smooth)
    return None


def smooth_landmarks(kp, k):
    """Temporal median over +-k frames of the network's own landmarks (the drone moves slowly); k = 0: unchanged."""
    if k <= 0:
        return kp
    from scipy.ndimage import median_filter
    return median_filter(kp, size=(2 * k + 1, 1, 1), mode="nearest")


@torch.no_grad()
def run_clip(model, name, T, dev, bs=16, topk=12, frames_only=None, kp_out=None, kp_in=None):
    """Kick probabilities (T,) and offside peaks per frame [(score, x4k, y4k)...] (and team peaks for diagnostics);
    kp_out (dict) receives the predicted landmarks per frame for the --geo model; kp_in (T,6,2) replaces them in the
    homography (temporally smoothed landmarks)."""
    model.eval()
    if getattr(model, "tsm", False):
        bs = 32                                   # longer runs of consecutive frames for the temporal shift
    ts_all = list(range(T)) if frames_only is None else list(frames_only)
    feats, off_pk, ply_pk, ball_pk = [], {}, {}, {}
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(ts_all), bs):
            ts = ts_all[i:i + bs]
            x = norm_img(torch.from_numpy(read_frames(name, ts, pool)), dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kin = None if kp_in is None else torch.from_numpy(kp_in[ts]).to(dev)
                hm, f, kpp = model.frames(x, kin)[:3]
            feats.append(f.float())
            if kp_out is not None and kpp.numel():                 # the network's own landmarks (diagnostics)
                for j, t in enumerate(ts):
                    kp_out[t] = kpp[j].float().cpu().numpy()
            p = hm.float().sigmoid()
            nms = (p == F.max_pool2d(p, 3, 1, 1)).float() * p
            for ch, store in ((3, off_pk), (0, ply_pk), (2, ball_pk)):
                src = nms[:, ch] if ch != 0 else torch.maximum(nms[:, 0], nms[:, 1])
                v, ix = src.flatten(1).topk(topk if ch != 0 else 30, 1)
                v, ix = v.cpu().numpy(), ix.cpu().numpy()
                for j, t in enumerate(ts):
                    yy, xx = np.divmod(ix[j], HM[1])
                    store[t] = np.c_[v[j], (xx + 0.5) * DOWN, (yy + 0.5) * DOWN]
    kp = None
    if frames_only is None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kp = torch.sigmoid(model.temporal(torch.cat(feats)[None]).float())[0].cpu().numpy()
    return kp, off_pk, ply_pk, ball_pk


def track_ball(pk, conf=0.3, alpha=0.05, max_jump=400.0):
    """Like v2's ball track: frames whose best ball peak is below conf count as unseen (the misses sit on players'
    heads and feet, at low confidence); the Viterbi path runs over the confident frames and the rest is linearly
    interpolated. Returns (T, 2) positions and the confident-frame mask."""
    T = len(pk)
    ok = np.array([p[0, 0] >= conf for p in pk])
    if ok.sum() < 2:
        return viterbi_ball(pk, alpha, max_jump), ok
    idx = np.flatnonzero(ok)
    path = viterbi_ball([pk[t] for t in idx], alpha, max_jump)
    out = np.stack([np.interp(np.arange(T), idx, path[:, d]) for d in range(2)], -1)
    return out, ok


def viterbi_ball(pk, alpha=0.05, max_jump=400.0):
    """Ball path through the per-frame ball-heatmap peaks: pk = [(k,3) array of (score, x4k, y4k)] per frame.
    Cost = -log(score) + alpha * jump (4K px); jumps above max_jump px are forbidden unless every option is. Returns
    (T, 2) positions. A post-processing of the network's own outputs (no external information), like v2's ball gate."""
    T = len(pk)
    cost = -np.log(np.clip(pk[0][:, 0], 1e-4, 1))
    back = []
    for t in range(1, T):
        d = np.linalg.norm(pk[t][:, None, 1:] - pk[t - 1][None, :, 1:], axis=-1)       # (k_t, k_{t-1})
        trans = alpha * d + np.where(d > max_jump, 1e3, 0.0)
        tot = cost[None, :] + trans
        arg = tot.argmin(1)
        back.append(arg)
        cost = tot[np.arange(len(arg)), arg] - np.log(np.clip(pk[t][:, 0], 1e-4, 1))
    j = int(cost.argmin())
    path = [j]
    for t in range(T - 1, 0, -1):
        j = int(back[t - 1][j])
        path.append(j)
    path = path[::-1]
    return np.stack([pk[t][path[t], 1:] for t in range(T)])


def name_points(clip, t, pts, rad=30.0):
    """Hungarian matching of predicted points (4K px) to ground-truth player centres at frame t."""
    if len(pts) == 0:
        return set()
    ctr = clip.centers()[t, :-1]
    ok = np.where(~np.isnan(ctr[:, 0]))[0]
    names = {("?", f"p{i}") for i in range(len(pts))}
    if len(ok):
        D = np.linalg.norm(pts[:, None] - ctr[ok][None], axis=2)
        r, c = linear_sum_assignment(D)
        for i, j in zip(r, c):
            if D[i, j] <= rad:
                names.discard(("?", f"p{i}"))
                names.add(clip.ents[ok[j]])
    return names


def offside_cells(clips, kps, offs, thr_k, thr_o, tol=2):
    c3, c4 = Counter(), Counter()
    flag = lambda c, t: name_points(c, t, offs[c.name][t][offs[c.name][t][:, 0] > thr_o, 1:])
    for c in clips:
        for k in c.kicks:
            c3.add(flag(c, k), c.offside[k])
        fr, sc = decode(kps[c.name], thr_k)
        used = set()
        for p, g, _ in match(list(fr), list(sc), c.kicks, tol):
            if g is None:
                c4.add(flag(c, p), set())
            else:
                used.add(g)
                c4.add(flag(c, p), c.offside[g])
        for g in c.kicks:
            if g not in used:
                c4.add(set(), c.offside[g])
    return c3, c4


def detection_diag(clips, ply, ball, thr=0.3):
    """Players and ball found by the heatmaps at labelled kick frames (30 px / 20 px)."""
    tp = fp = fn = 0
    bh = bn = 0
    for c in clips:
        bt, seen = ball_track(c)
        for k in c.kicks:
            pk = ply[c.name][k]
            pts = pk[pk[:, 0] > thr, 1:]
            ctr = c.centers()[k, :-1]
            g = ctr[~np.isnan(ctr[:, 0])]
            if len(pts) and len(g):
                D = np.linalg.norm(pts[:, None] - g[None], axis=2)
                r, cc = linear_sum_assignment(D)
                m = int((D[r, cc] <= 30).sum())
            else:
                m = 0
            tp += m; fp += len(pts) - m; fn += len(g) - m
            if seen[k]:
                bn += 1
                bh += int(np.linalg.norm(ball[c.name][k][0, 1:] - bt[k]) <= 20)
    return dict(player_recall=tp / max(1, tp + fn), player_precision=tp / max(1, tp + fp), ball_hit20=bh / max(1, bn))


def pitch_diag(clips, kpd):
    """Landmark error (4K px) and the pitch-x error (m) of ground-truth player centres under the network's own
    homography vs the white-line homography, at labelled kick frames."""
    from .pitch import PITCH_PTS, PitchMap
    pm = PitchMap()
    e_px, e_x = [], []
    for c in clips:
        keys, pts = pm.k[c.name]
        for k in c.kicks:
            gt = np.stack([[np.interp(k, keys, pts[:, j, dd]) for dd in range(2)] for j in range(6)])
            pr = np.stack([(kpd[c.name][k][:, 0] + 1) * 1920.0, (kpd[c.name][k][:, 1] + 1) * 1080.0], -1)
            e_px += list(np.linalg.norm(pr - gt, axis=1))
            Hp, _ = cv2.findHomography(pr, PITCH_PTS, 0)
            Hg = pm.H(c.name, k)
            ctr = c.centers()[k, :-1]
            ctr = ctr[~np.isnan(ctr[:, 0])].reshape(-1, 1, 2)
            if Hp is not None and len(ctr):
                a = cv2.perspectiveTransform(ctr, Hp)[:, 0, 0]
                b = cv2.perspectiveTransform(ctr, Hg)[:, 0, 0]
                e_x += list(np.abs(a - b))
    if not e_x:                              # degenerate landmarks (e.g. a few steps into training)
        return dict(landmark_px_median=float(np.median(e_px)) if e_px else None, pitch_x_err_m_mean=None,
                    pitch_x_err_m_p90=None)
    return dict(landmark_px_median=float(np.median(e_px)), pitch_x_err_m_mean=float(np.mean(e_x)),
                pitch_x_err_m_p90=float(np.percentile(e_x, 90)))


def jitter_diag(clips, raw, smooth):
    """Mean frame-to-frame landmark motion (4K px): the network's raw landmarks, after the temporal median, and the
    white-line reference (keyframes every 10 frames, linearly interpolated)."""
    from .pitch import PitchMap
    pm = PitchMap()
    to4k = lambda k: np.stack([(k[..., 0] + 1) * 1920.0, (k[..., 1] + 1) * 1080.0], -1)
    r, s_, g = [], [], []
    for c in clips:
        keys, pts = pm.k[c.name]
        T = len(raw[c.name])
        ref = np.stack([np.stack([np.interp(np.arange(T), keys, pts[:, j, dd]) for dd in range(2)], -1)
                        for j in range(6)], 1)
        for arr, lst in ((to4k(raw[c.name]), r), (to4k(smooth[c.name]), s_), (ref, g)):
            lst.append(np.linalg.norm(np.diff(arr, axis=0), axis=-1).mean())
    return dict(raw_px_per_frame=float(np.mean(r)), smoothed_px_per_frame=float(np.mean(s_)),
                whiteline_px_per_frame=float(np.mean(g)))


def evaluate(model, clips, dev, thr_o_list=(0.3, 0.5), smooth=0):
    kps, offs, plys, balls, kpd = {}, {}, {}, {}, {}
    raw, sm = {}, {}
    for c in clips:
        kpd[c.name] = {}
        T = min(c.T, VIDEO_T)
        kin = None
        if getattr(model, "calib", False):
            kin = whiteline_landmarks(c.name, T)
        elif smooth and isinstance(model, PixelE2EGeo):
            raw[c.name] = clip_landmarks(model, c.name, T, dev)
            sm[c.name] = kin = smooth_landmarks(raw[c.name], smooth)
        kps[c.name], offs[c.name], plys[c.name], balls[c.name] = run_clip(model, c.name, T, dev,
                                                                          kp_out=kpd[c.name], kp_in=kin)
    gts = {c.name: c.kicks for c in clips}
    grid = np.arange(0.1, 0.96, 0.025)
    thr_k = float(max(grid, key=lambda t: prf({n: decode(v, t) for n, v in kps.items()}, gts, 2)["F1"]))
    pred = {n: decode(v, thr_k) for n, v in kps.items()}
    res = dict(thr_k=thr_k, kick_f1=[prf(pred, gts, t)["F1"] for t in (0, 1, 2)],
               diag=detection_diag(clips, plys, balls))
    if sm:                                   # report the landmarks actually used (smoothed)
        kpd = {c.name: {t: sm[c.name][t] for t in c.kicks} for c in clips}
    if any(kpd.values()):
        res["pitch"] = pitch_diag(clips, kpd)       # own landmarks vs the white-line homography
    if raw:
        res["jitter"] = jitter_diag(clips, raw, sm)
    for to in thr_o_list:
        c3, c4 = offside_cells(clips, kps, offs, thr_k, to)
        res[f"cell3@{to}"] = c3.scores()["player"][2]
        res[f"cell4@{to}"] = c4.scores()["player"][2]
    torch.cuda.empty_cache()                         # shared GPU budget: give eval memory back
    return res, kps, offs


def tune_thr_o(model, clips, dev, smooth=0):
    """Offside threshold from the train clips' labelled kick frames (human labels), per-frame heads only."""
    offs = {}
    for c in clips:
        kin = landmarks_for(model, c.name, min(c.T, VIDEO_T), dev, smooth) if isinstance(model, PixelE2EGeo) else None
        # a temporal-shift model needs consecutive frames, so it runs the whole clip
        fo = None if getattr(model, "tsm", False) else sorted(set(c.kicks))
        _, offs[c.name], _, _ = run_clip(model, c.name, min(c.T, VIDEO_T), dev, frames_only=fo, kp_in=kin)
    best = (-1, 0.5)
    for to in np.arange(0.05, 0.96, 0.05):
        cnt = Counter()
        for c in clips:
            for k in c.kicks:
                pk = offs[c.name][k]
                cnt.add(name_points(c, k, pk[pk[:, 0] > to, 1:]), c.offside[k])
        f = cnt.scores()["player"][2]
        if f > best[0]:
            best = (f, float(to))
    return best[1], best[0]


# ---------------------------------------------------------------- training
def train(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    data = pickle.load(open(TGT, "rb"))
    if args.smoke:
        data = data[:4]
    if args.tsm:
        args.chunk = args.win                     # one checkpointed forward per window keeps its frames together
    model = build_model(vars(args)).to(dev).to(memory_format=torch.channels_last)
    if args.init:                                 # e.g. the synthetic-only pretraining run
        sd = torch.load(os.path.join(RUNS, args.init, "model.pt"), map_location=dev)
        miss = model.load_state_dict(sd, strict=False)
        print("init from", args.init, "missing", len(miss.missing_keys), "unexpected", len(miss.unexpected_keys), flush=True)
    bb = [p for n, p in model.named_parameters() if n.startswith(("stem", "l2", "l3", "l4"))]
    rest = [p for n, p in model.named_parameters() if not n.startswith(("stem", "l2", "l3", "l4"))]
    opt = torch.optim.AdamW([{"params": bb, "lr": args.lr * args.bb_mult}, {"params": rest, "lr": args.lr}],
                            weight_decay=1e-4)
    n_real = 0 if args.synth_only else len(data) * args.per_clip
    n_syn = len(data) * args.per_clip if args.synth_only else int(len(data) * args.per_clip * args.synth)
    steps_ep = (n_real + n_syn) // args.bs
    total = steps_ep * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * args.bb_mult, args.lr], total_steps=total,
                                                pct_start=0.05, anneal_strategy="cos")
    pw = torch.tensor(5.0, device=dev)
    out_dir = os.path.join(RUNS, args.name)
    os.makedirs(out_dir, exist_ok=True)
    val = load_clips(("val",))
    trc = load_clips(("train",))
    synth = None
    if args.synth > 0 or args.synth_only:                                       # synthetic DFL windows (offside.e2e_pixel_synth)
        from . import e2e_pixel_synth as SY
        synth = (SY.load_dfl(), pickle.load(open(SY.ASSETS, "rb")))
    log = []
    step = 0
    for ep in range(args.epochs):
        model.train()
        items = sample_items(data, rng, args.per_clip, args.win)
        ds = Windows(data, items, args.win)
        if args.synth_only:                       # synthetic DFL windows only (pretraining)
            ds = SY.SynthWindows(len(items), args.win, seed=args.seed * 1000 + ep, dfl=synth[0], assets=synth[1])
        elif synth is not None:
            ds = torch.utils.data.ConcatDataset([ds, SY.SynthWindows(int(len(items) * args.synth), args.win,
                                                                      seed=args.seed * 1000 + ep, dfl=synth[0],
                                                                      assets=synth[1])])
        dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=synth is not None,
                                         num_workers=args.workers, pin_memory=True, drop_last=True,
                                         prefetch_factor=2 if args.workers > 0 else None,
                                         worker_init_fn=worker_init if args.workers > 0 else None)
        t0 = time.time()
        agg = np.zeros(6)
        nb = 0
        tf = args.calib or (args.geo and ep < args.kp_tf_epochs)   # white-line landmarks for the homography
        for imgs, hm_t, bm, y, kp_t, kw in dl:
            b, W = y.shape
            jit = (torch.empty(b, 1, 1, 1, 1, device=dev).uniform_(0.8, 1.2),       # one brightness/contrast per window
                   torch.empty(b, 1, 1, 1, 1, device=dev).uniform_(-0.08, 0.08))
            jit = tuple(j.expand(b, W, 1, 1, 1).reshape(b * W, 1, 1, 1) for j in jit)
            x = norm_img(imgs.view(b * W, *imgs.shape[2:]), dev, jit).contiguous(memory_format=torch.channels_last)
            hm_t = hm_t.to(dev, non_blocking=True).view(b * W, 4, *HM)
            bm = bm.to(dev).view(-1)
            y = y.to(dev)
            kp_t = kp_t.to(dev).view(b * W, 6, 2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hs, fs, ks, ls = [], [], [], []
                for i in range(0, b * W, args.chunk):
                    h, f, kq, lq = checkpoint(model.frames, x[i:i + args.chunk], kp_t[i:i + args.chunk] if tf else None,
                                              use_reentrant=False)
                    hs.append(h)
                    fs.append(f)
                    ks.append(kq)
                    ls.append(lq)
                hm = torch.cat(hs)
                kl = model.temporal(torch.cat(fs).view(b, W, -1))
            lh = focal(hm, hm_t, bm)
            kw = kw.to(dev).float()
            lk = (F.binary_cross_entropy_with_logits(kl.float(), y, pos_weight=pw, reduction="none") * kw[:, None]).sum() \
                / (kw.sum() * W).clamp(min=1)
            if args.lines:                         # line maps: BCE to soft masks drawn from the white-line landmarks
                lt = line_targets(kp_t, model.pix_grid)
                lgt = torch.cat(ls).float()
                lkp = (F.binary_cross_entropy_with_logits(lgt, lt, reduction="none") * (1 + 9 * lt)).mean()
                # landmark L1 only where every line map already has >= 20 "line" cells (else the least-squares fit
                # is undefined), capped at 0.2: an early run reached L1 118 and the clipped gradient starved the rest
                ok = ((lgt > 0).flatten(2).sum(-1) >= 20).all(-1).float()[:, None, None]
                d = (torch.cat(ks).float() - kp_t).abs().clamp(max=0.2)
                lkp = lkp + (d * ok).sum() / (ok.sum() * 12).clamp(min=1)
            elif args.geo or args.calib:
                lkp = (torch.cat(ks).float() - kp_t).abs().mean()
            else:
                lkp = torch.zeros((), device=dev)
            loss = lh[0] + lh[1] + args.ball_w * lh[2] + args.off_w * lh[3] + args.kick_w * lk + args.kp_w * lkp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            agg += np.array([lh[0].item() + lh[1].item(), lh[2].item(), lh[3].item(), lk.item(), loss.item(),
                             lkp.item()])
            nb += 1
            if args.smoke and nb >= 6:
                break
        agg /= max(1, nb)
        msg = (f"ep {ep + 1}: players {agg[0]:.3f} ball {agg[1]:.3f} offside {agg[2]:.3f} kick {agg[3]:.3f} "
               f"landmarks {agg[5]:.4f} "
               f"| {time.time() - t0:.0f}s, {nb} steps, peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        print(msg, flush=True)
        rec = dict(epoch=ep + 1, loss=agg.tolist())
        if args.smoke:
            res, _, _ = evaluate(model, val[:1], dev)
            print("smoke eval", json.dumps(res), flush=True)
            return
        if (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs:
            res, kps, offs = evaluate(model, val, dev)
            rec["val"] = res
            print("  val", json.dumps(res), flush=True)
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
        log.append(rec)
        json.dump(dict(args=vars(args), log=log), open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    # final: offside threshold from train kick frames, then the val cells at that threshold
    thr_o, f_tr = tune_thr_o(model, trc, dev)
    res, kps, offs = evaluate(model, val, dev, thr_o_list=(thr_o, 0.3, 0.5))
    res["thr_o_train"] = thr_o
    res["train_cell3_at_thr_o"] = f_tr
    print("final", json.dumps(res), flush=True)
    np.savez_compressed(os.path.join(out_dir, "val_out.npz"),
                        **{f"k_{n}": v for n, v in kps.items()},
                        **{f"o_{n}": np.stack([offs[n][t] for t in range(len(kps[n]))]) for n in kps})
    json.dump(dict(args=vars(args), log=log, final=res), open(os.path.join(out_dir, "summary.json"), "w"), indent=1)


def evalonly(args):
    """Re-score a finished run on val (offside threshold re-tuned on train), e.g. with --smooth k."""
    dev = torch.device("cuda")
    run = os.path.join(RUNS, args.name)
    summ = json.load(open(os.path.join(run, "summary.json")))
    model = build_model(summ["args"]).to(dev)
    model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location=dev))
    if args.use_own:
        model.calib = False
    thr_o, f_tr = tune_thr_o(model, load_clips(("train",)), dev, smooth=args.smooth)
    res, kps, offs = evaluate(model, load_clips(("val",)), dev, thr_o_list=(thr_o, 0.3, 0.5), smooth=args.smooth)
    res.update(thr_o_train=thr_o, train_cell3_at_thr_o=f_tr, smooth=args.smooth)
    print("evalonly", json.dumps(res), flush=True)
    json.dump(res, open(os.path.join(run, f"eval_smooth{args.smooth}{'_own' if args.use_own else ''}.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "train", "evalonly"))
    ap.add_argument("--smooth", type=int, default=0, help="evalonly: temporal median of the landmarks, +-k frames")
    ap.add_argument("--name", default="pix_s0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--per_clip", type=int, default=6)
    ap.add_argument("--win", type=int, default=32)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--bb_mult", type=float, default=0.2)
    ap.add_argument("--td", type=int, default=128)
    ap.add_argument("--t_layers", type=int, default=4)
    ap.add_argument("--ctx_layers", type=int, default=2)
    ap.add_argument("--ball_w", type=float, default=1.0)
    ap.add_argument("--off_w", type=float, default=1.0)
    ap.add_argument("--kick_w", type=float, default=2.0)
    ap.add_argument("--geo", action="store_true", help="pitch-frame variant (own landmarks + DLT homography)")
    ap.add_argument("--calib", action="store_true", help="pitch-frame variant with the white-line homography as the "
                    "camera calibration input (train and inference); the landmark head is still trained, unused")
    ap.add_argument("--lines", action="store_true", help="landmarks from learned line maps + least-squares lines")
    ap.add_argument("--use_own", action="store_true", help="evalonly: a --calib model uses its own landmarks")
    ap.add_argument("--synth", type=float, default=0.0, help="synthetic DFL windows per real window")
    ap.add_argument("--synth_only", action="store_true", help="train on synthetic DFL windows only (pretraining)")
    ap.add_argument("--tsm", action="store_true", help="temporal shift in every backbone block")
    ap.add_argument("--init", default=None, help="start from runs/<init>/model.pt")
    ap.add_argument("--nf", type=int, default=6)
    ap.add_argument("--kp_w", type=float, default=5.0)
    ap.add_argument("--kp_tf_epochs", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a)
    elif a.cmd == "evalonly":
        evalonly(a)
    else:
        train(a)


if __name__ == "__main__":
    main()
