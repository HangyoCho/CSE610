"""Ball-centred image crops for every frame (input of a video-based kick detector, E2E-Spot / SoccerNet-BAS style).

  python -m offside.ball_crops <out_dir> --tracks <learned-track dirs...> [--src 192 --size 96 --workers 4]
For each train/val clip, the ball position comes from the learned tracks (offside.track_pipeline, interpolated where
the ball was not detected), so the crops are what the full pipeline would see. A src x src window of the 4K frame around
the ball is resized to size x size; the window is padded with edge pixels at the image border.
Output: <out_dir>/<clip>.npz with crops (T, size, size, 3) uint8 BGR and the ball centre (T, 2).
"""
import argparse
import glob
import os
from multiprocessing import Pool

import cv2
import numpy as np

from .data import TRACKS, load_clips
from .eval_learned import load_pred, pred_ball


def one(job):
    name, track_file, out, src, size = job
    dst = os.path.join(out, name + ".npz")
    if os.path.exists(dst):
        return name, "exists"
    pb, _, bconf = load_pred(track_file)
    ball, _ = pred_ball(pb, bconf)
    cap = cv2.VideoCapture(glob.glob(os.path.join(TRACKS, "*", "videos", name + ".mp4"))[0])
    T = min(len(ball), 900)
    crops = np.zeros((T, size, size, 3), np.uint8)
    h = src // 2
    for t in range(T):
        ok, img = cap.read()
        if not ok:
            break
        x, y = int(round(ball[t, 0])), int(round(ball[t, 1]))
        ys = np.clip(np.arange(y - h, y - h + src), 0, img.shape[0] - 1)      # edge pixels repeat at the border
        xs = np.clip(np.arange(x - h, x - h + src), 0, img.shape[1] - 1)
        crops[t] = cv2.resize(img[np.ix_(ys, xs)], (size, size), interpolation=cv2.INTER_AREA)
    cap.release()
    np.savez_compressed(dst, crops=crops, ball=ball[:T].astype(np.float32))
    return name, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tracks", nargs="+", required=True)
    ap.add_argument("--src", type=int, default=192)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for c in load_clips(("train", "val")):
        f = next((os.path.join(d, c.name + ".npz") for d in a.tracks if os.path.exists(os.path.join(d, c.name + ".npz"))), None)
        if f:
            jobs.append((c.name, f, a.out, a.src, a.size))
    with Pool(a.workers) as pool:
        for i, (name, st) in enumerate(pool.imap_unordered(one, jobs)):
            print(f"{i + 1}/{len(jobs)} {name[-9:]} {st}", flush=True)


if __name__ == "__main__":
    main()
