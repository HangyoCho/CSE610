"""Decode TeamTrack 4K clips into 1280x720 JPEG frames for the pixel-input end-to-end model (offside.e2e_pixel).

  python -m offside.pixel_cache --splits train val --workers 8        # -> runs/frames720/<clip>/<frame:04d>.jpg
Only train and val clips are decoded; the test clips stay sealed.
"""
import argparse
import glob
import os
from multiprocessing import Pool

import cv2

from .data import TRACKS, load_clips

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "frames720")
SIZE = (1280, 720)


def one(args):
    name, T, q = args
    d = os.path.join(OUT, name)
    if os.path.exists(os.path.join(d, f"{T - 1:04d}.jpg")):
        return name, T, "cached"
    os.makedirs(d, exist_ok=True)
    cap = cv2.VideoCapture(glob.glob(os.path.join(TRACKS, "*", "videos", name + ".mp4"))[0])
    n = 0
    while n < T:
        ok, fr = cap.read()
        if not ok:
            break
        fr = cv2.resize(fr, SIZE, interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(d, f"{n:04d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, q])
        n += 1
    cap.release()
    return name, n, "ok" if n == T else "SHORT"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quality", type=int, default=90)
    a = ap.parse_args()
    assert "test" not in a.splits, "test clips stay sealed"
    clips = load_clips(tuple(a.splits))
    jobs = [(c.name, c.T, a.quality) for c in clips]
    with Pool(a.workers) as p:
        for name, n, st in p.imap_unordered(one, jobs):
            print(name, n, st, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    main()
