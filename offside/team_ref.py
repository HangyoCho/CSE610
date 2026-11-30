"""Reference shirt colour of each team, from ground-truth boxes of train clips (shirts do not change within a match).

  python -m offside.team_ref <out.json> [--every 60]
Learned tracks then take the team of the nearer reference colour (median Lab of the tracklet), instead of
k-means + a left/right guess, which flipped the two teams in about half of the clips.
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

from .data import TRACKS, load_clips
from .track_pipeline import shirt_colour

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=60)
    a = ap.parse_args()
    cols = {"0": [], "1": []}
    for c in load_clips(("train",)):
        cap = cv2.VideoCapture(glob.glob(os.path.join(TRACKS, "*", "videos", c.name + ".mp4"))[0])
        for f in range(0, min(c.T, 900), a.every):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                break
            for i, e in enumerate(c.ents[:-1]):
                l, t, w, h = c.boxes[f, i]
                if np.isnan(l):
                    continue
                col = shirt_colour(img, np.array([l, t, l + w, t + h]))
                if col is not None:
                    cols[e[0]].append(col)
        cap.release()
    ref = {k: np.median(np.array(v), axis=0).tolist() for k, v in cols.items()}
    spread = {k: np.median(np.abs(np.array(v) - np.array(ref[k])), axis=0).tolist() for k, v in cols.items()}
    json.dump({"ref": ref, "spread": spread, "n": {k: len(v) for k, v in cols.items()}}, open(a.out, "w"), indent=1)
    print(json.dumps({"ref": ref, "n": {k: len(v) for k, v in cols.items()}}))


if __name__ == "__main__":
    main()
