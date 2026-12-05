"""Synthetic drone frames from DFL tracking for the pixel-input end-to-end model (offside.e2e_pixel --synth).

DFL (IDSSE) has 7 matches of player / ball coordinates but no video. Each synthetic window is drawn as:
  background : an empty TeamTrack pitch (per-pixel median of 15 frames of a train clip: moving players vanish)
  camera     : that clip's white-line homography (pitch metres -> 1280x720 pixels)
  players    : real TeamTrack player crops (from the dataset's ground-truth boxes, isolated players only) pasted at
               the DFL positions; the DFL team that defends the left goal gets TeamTrack team-0 crops, its keeper
               (the player deepest on average) gets team-0 keeper crops; one crop per player for the whole window
  ball       : a real ball crop at the DFL ball position when the ball is tracked
Targets come from the coordinates: player / ball centres, the 6 white-line landmarks of the clip, and the offside-
position set of every frame (the team's labelling rule on DFL coordinates, players as +-0.70 m boxes, the median
TeamTrack box half-width). Kick labels are not used (DFL kicks are placed by a ball-acceleration heuristic).

  python -m offside.e2e_pixel_synth prep          # -> runs/synth/assets.pkl (backgrounds, crops, cameras)
  python -m offside.e2e_pixel_synth show          # a few synthetic frames with their targets -> runs/synth/*.jpg
"""
import glob
import os
import pickle
import sys

import cv2
import numpy as np
import torch

from . import e2e_pixel as P
from .data import ball_track, load_clips

SEQ_DIR = os.path.join(P.RUNS, "dfl_seq")
ASSETS = os.path.join(P.RUNS, "synth", "assets.pkl")
S_UNIT = 3840.0 / 105.0
HW = 0.70                                      # TeamTrack median box half-width (m)


def prep():
    from .pitch import PitchMap
    pm = PitchMap()
    os.makedirs(os.path.dirname(ASSETS), exist_ok=True)
    rng = np.random.default_rng(0)
    cams, crops = [], {0: [], 1: [], "gk0": [], "gk1": [], "ball": []}
    for c in load_clips(("train",)):
        T = min(c.T, P.VIDEO_T)
        ts = np.linspace(0, T - 1, 15).astype(int)
        bg = np.median(np.stack([cv2.imread(os.path.join(P.FRAMES, c.name, f"{t:04d}.jpg")) for t in ts]), 0)
        tm = T // 2
        Hm = pm.H(c.name, tm)                                     # 4K image -> pitch metres
        A = np.diag([1 / 3.0, 1 / 3.0, 1.0]) @ np.linalg.inv(Hm)  # pitch metres -> 1280 image
        cams.append(dict(name=c.name, bg=bg.astype(np.uint8), A=A, kp=P.whiteline_landmarks(c.name, T)[tm]))
        # keepers: the player of each team deepest on average over the clip
        ctr = c.centers()[:T]
        mx = np.nanmean(ctr[:, :-1, 0], 0)
        gk = {}
        for team, f in (("0", np.nanargmin), ("1", np.nanargmax)):
            idx = [j for j, e in enumerate(c.ents[:-1]) if e[0] == team]
            gk[team] = idx[int(f(mx[idx]))]
        for t in range(0, T, 45):
            img = cv2.imread(os.path.join(P.FRAMES, c.name, f"{t:04d}.jpg"))
            b = c.boxes[t] / 3.0
            ok = ~np.isnan(b[:, 0])
            cc = b[:, :2] + b[:, 2:] / 2
            for j, e in enumerate(c.ents):
                if not ok[j]:
                    continue
                l, tp, w, h = b[j]
                if e[0] != "BALL":
                    others = [k for k in range(len(c.ents) - 1) if k != j and ok[k]]
                    if others and np.min(np.linalg.norm(cc[others] - cc[j], axis=1)) < max(w, h) + 4:
                        continue                                  # crop would contain a second player
                x0, y0 = int(np.floor(l - 2)), int(np.floor(tp - 2))
                x1, y1 = int(np.ceil(l + w + 2)), int(np.ceil(tp + h + 2))
                if x0 < 0 or y0 < 0 or x1 > 1280 or y1 > 720:
                    continue
                crop = img[y0:y1, x0:x1].copy()
                key = "ball" if e[0] == "BALL" else (f"gk{e[0]}" if j == gk[e[0]] else int(e[0]))
                crops[key].append(crop)
        print(c.name, {k: len(v) for k, v in crops.items()}, flush=True)
    for k in crops:
        if len(crops[k]) > 4000:
            sel = rng.choice(len(crops[k]), 4000, replace=False)
            crops[k] = [crops[k][i] for i in sel]
    pickle.dump(dict(cams=cams, crops=crops), open(ASSETS, "wb"))
    print("saved", ASSETS, len(cams), "cameras", {k: len(v) for k, v in crops.items()})


def load_dfl():
    """[(name, ball (T,2) m, seen (T,), players (T,P,2) m, teams (P,) with team 0 defending left, keeper per team)]"""
    out = []
    for path in sorted(glob.glob(os.path.join(SEQ_DIR, "*.npz"))):
        z = np.load(path)
        ball = (z["ball"] / S_UNIT).astype(np.float32)
        pl = (z["players"] / S_UNIT).astype(np.float32)
        teams = z["teams"].copy()
        mx = [np.nanmean(pl[:, teams == t, 0]) for t in (0, 1)]
        if mx[1] < mx[0]:
            teams = 1 - teams
        pmx = np.nanmean(pl[..., 0], 0)
        gk = {0: int(np.flatnonzero(teams == 0)[np.nanargmin(pmx[teams == 0])]),
              1: int(np.flatnonzero(teams == 1)[np.nanargmax(pmx[teams == 1])])}
        out.append((os.path.basename(path)[:-4], ball, z["seen"].astype(bool), pl, teams, gk))
    return out


def offside_at(cx, cy, bxy, teams, present):
    """The team's labelling rule on pitch coordinates (players as +-HW boxes; team 0 attacks +x): kicking team = team
    of the player nearest the ball; its players, kicker excluded, past the second-last opponent."""
    idx = np.flatnonzero(present)
    if len(idx) < 3:
        return set()
    ki = idx[int(np.argmin(np.hypot(cx[idx] - bxy[0], cy[idx] - bxy[1])))]
    team = teams[ki]
    sgn = 1.0 if team == 0 else -1.0
    ext = cx + HW if sgn > 0 else cx - HW
    opp = [j for j in idx if teams[j] != team]
    if len(opp) < 2:
        return set()
    line = sorted((ext[j] for j in opp), key=lambda v: -sgn * v)[1]
    return {int(j) for j in idx if teams[j] == team and j != ki and sgn * (ext[j] - line) > 0}


_MASKS = {}


def _mask(h, w):
    """soft elliptical alpha (1 at the centre, 0 at the crop border) so the crop's own grass does not leave a square"""
    if (h, w) not in _MASKS:
        yy, xx = np.mgrid[0:h, 0:w]
        r = ((xx - (w - 1) / 2) / max(1.0, w / 2)) ** 2 + ((yy - (h - 1) / 2) / max(1.0, h / 2)) ** 2
        _MASKS[(h, w)] = np.clip((1.0 - r) / 0.35, 0, 1)[..., None].astype(np.float32)
    return _MASKS[(h, w)]


def paste(canvas, crop, x, y):
    h, w = crop.shape[:2]
    x0, y0 = int(round(x - w / 2)), int(round(y - h / 2))
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(1280, x0 + w), min(720, y0 + h)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    src = crop[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0].astype(np.float32)
    dst = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    a = _mask(h, w)[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    ring = a[..., 0] < 0.05                                   # match the crop's grass colour to the background
    if ring.any():
        src = src + (dst[ring].mean(0) - src[ring].mean(0))
    canvas[cy0:cy1, cx0:cx1] = np.clip(dst * (1 - a) + src * a, 0, 255).astype(np.uint8)


class SynthWindows(torch.utils.data.Dataset):
    """Same outputs as e2e_pixel.Windows (+ kick weight 0): imgs, heatmaps, ball mask, kick target, landmarks, kick w."""

    def __init__(self, n, W, seed, dfl=None, assets=None):
        self.n, self.W, self.seed = n, W, seed
        self.dfl = dfl if dfl is not None else load_dfl()
        self.assets = assets if assets is not None else pickle.load(open(ASSETS, "rb"))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        name, ball, seen, pl, teams, gk = self.dfl[rng.integers(len(self.dfl))]
        T = len(ball)
        st = int(rng.integers(0, T - self.W))
        cam = self.assets["cams"][rng.integers(len(self.assets["cams"]))]
        cr = self.assets["crops"]
        A = cam["A"]
        Pn = pl.shape[1]
        pick = {}
        for j in range(Pn):
            key = f"gk{teams[j]}" if j == gk[int(teams[j])] else int(teams[j])
            pick[j] = cr[key][rng.integers(len(cr[key]))]
        bcrop = cr["ball"][rng.integers(len(cr["ball"]))]
        imgs = np.empty((self.W, 720, 1280, 3), np.uint8)
        hm = np.zeros((self.W, 4, *P.HM), np.float16)
        bmask = np.ones(self.W, np.float32)
        to_img = lambda xy: (np.c_[xy, np.ones(len(xy))] @ A.T)[:, :2] / (np.c_[xy, np.ones(len(xy))] @ A.T)[:, 2:]
        for f in range(self.W):
            t = st + f
            canvas = cam["bg"].copy()
            xy = pl[t].astype(np.float64)
            present = ~np.isnan(xy[:, 0])
            pix = np.full((Pn, 2), np.nan)
            if present.any():
                pix[present] = to_img(xy[present])
            for j in np.flatnonzero(present)[np.argsort(pix[present, 1])]:      # far-to-near paste order
                paste(canvas, pick[j], *pix[j])
            if seen[t]:
                bp = to_img(ball[t:t + 1].astype(np.float64))[0]
                paste(canvas, bcrop, *bp)
                P.draw(hm[f, 2], [bp / 4.0], P.SIG[2])
            else:
                bmask[f] = 0.0
            imgs[f] = canvas[..., ::-1]
            for ch in (0, 1):
                js = [j for j in np.flatnonzero(present) if teams[j] == ch]
                P.draw(hm[f, ch], pix[js] / 4.0, P.SIG[ch])
            off = offside_at(xy[:, 0], xy[:, 1], ball[t].astype(np.float64), teams, present)
            P.draw(hm[f, 3], pix[sorted(off)] / 4.0 if off else np.zeros((0, 2)), P.SIG[3])
        kp = np.repeat(cam["kp"][None], self.W, 0).copy()
        if rng.random() < 0.5:                                  # top/bottom mirror, as for the real windows
            imgs = imgs[:, ::-1]
            hm = hm[:, :, ::-1]
            kp = kp[:, P.FLIP_KP]
            kp[..., 1] *= -1
        return (torch.from_numpy(np.ascontiguousarray(imgs)), torch.from_numpy(np.ascontiguousarray(hm)),
                torch.from_numpy(bmask), torch.zeros(self.W), torch.from_numpy(kp), torch.tensor(0.0))


def show(n=4):
    ds = SynthWindows(n, 4, 0)
    out = os.path.dirname(ASSETS)
    for i in range(n):
        imgs, hm, bm, _, kp, _ = ds[i]
        im = np.ascontiguousarray(imgs[0].numpy()[..., ::-1])
        h = hm[0].float().numpy()
        for ch, col in ((3, (60, 255, 60)), (2, (0, 230, 255))):
            ys, xs = np.nonzero(h[ch] == 1)
            for x, y in zip(xs, ys):
                cv2.circle(im, (int(x * 4 + 2), int(y * 4 + 2)), 14, col, 2)
        for x, y in kp[0].numpy():
            cv2.drawMarker(im, (int((x + 1) * 640), int((y + 1) * 360)), (255, 220, 0), cv2.MARKER_CROSS, 16, 2)
        cv2.imwrite(os.path.join(out, f"synth_{i}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", os.path.join(out, f"synth_{i}.jpg"), "offside cells", int((h[3] == 1).sum()))


if __name__ == "__main__":
    {"prep": prep, "show": show}[sys.argv[1]]()
