"""Build a tiled YOLO dataset (player = 0, ball = 1) from TeamTrack ground-truth boxes, at native 4K resolution.

Each sampled frame is cut into 6 overlapping 1280x1280 tiles (x0 = 0, 1280, 2560; y0 = 0, 880), so players
(~36 px) and the ball (~14 px) keep their size. A box is kept in a tile if at least half of it is inside.

  python -m offside.yolo_data <out_dir> [--train_every 20] [--val_every 30]
"""
import argparse
import glob
import os

import cv2
import numpy as np

from .data import TRACKS, load_clips

TILE = 1280
XS, YS = (0, 1280, 2560), (0, 880)


def tiles_of(frame_boxes, ents):
    """frame_boxes (23, 4) left/top/w/h -> {(x0, y0): [(cls, cx, cy, w, h) normalised]}"""
    out = {}
    for x0 in XS:
        for y0 in YS:
            rows = []
            for i, e in enumerate(ents):
                l, t, w, h = frame_boxes[i]
                if np.isnan(l) or w <= 1 or h <= 1:
                    continue
                cl, ct = max(l, x0), max(t, y0)
                cr, cb = min(l + w, x0 + TILE), min(t + h, y0 + TILE)
                if cr <= cl or cb <= ct or (cr - cl) * (cb - ct) < 0.5 * w * h:
                    continue
                cls = 1 if e[0] == "BALL" else 0
                rows.append((cls, ((cl + cr) / 2 - x0) / TILE, ((ct + cb) / 2 - y0) / TILE, (cr - cl) / TILE, (cb - ct) / TILE))
            out[(x0, y0)] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train_every", type=int, default=20)
    ap.add_argument("--val_every", type=int, default=30)
    a = ap.parse_args()
    clips = load_clips(("train", "val"))
    n = {"train": 0, "val": 0}
    for split in ("train", "val"):
        os.makedirs(os.path.join(a.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(a.out, "labels", split), exist_ok=True)
    for c in clips:
        vid = glob.glob(os.path.join(TRACKS, "*", "videos", c.name + ".mp4"))[0]
        every = a.train_every if c.split == "train" else a.val_every
        cap = cv2.VideoCapture(vid)
        f = 0
        while True:
            ok = cap.grab()
            if not ok or f >= min(c.T, 900):
                break
            if f % every == 0:
                ok, img = cap.retrieve()
                if not ok:
                    break
                for (x0, y0), rows in tiles_of(c.boxes[f], c.ents).items():
                    stem = f"{c.name}_{f:03d}_{x0}_{y0}"
                    cv2.imwrite(os.path.join(a.out, "images", c.split, stem + ".jpg"), img[y0:y0 + TILE, x0:x0 + TILE],
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
                    with open(os.path.join(a.out, "labels", c.split, stem + ".txt"), "w") as fh:
                        fh.write("".join(f"{r[0]} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}\n" for r in rows))
                    n[c.split] += 1
            f += 1
        cap.release()
        print(c.name, c.split, n, flush=True)
    with open(os.path.join(a.out, "data.yaml"), "w") as fh:
        fh.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n  0: player\n  1: ball\n")
    print("tiles", n)


if __name__ == "__main__":
    main()
