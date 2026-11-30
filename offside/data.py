"""Load TeamTrack soccer_top tracks and the team's kick / offside labels.

Tracks: one CSV per 30 s clip, 3 header rows (TeamID, PlayerID, Attributes) + a 'frame' row,
then one row per CSV frame (1..900) with bb_height, bb_left, bb_top, bb_width (4K pixels) for
22 players (team '0'/'1', ids '0'..'10') and the BALL.
Labels: one JSON per clip; the split comes from the file's own "split" field (the shared zip put
the test clips in the train/ folder). event['frame'] is the 0-based video frame; its CSV row is
frame + 1, so video frame f is array index f below.
"""
import csv
import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACKS = os.path.join(ROOT, "teamtrack", "soccer_top")
LABELS = os.path.join(ROOT, "labels_full", "pass_offside")
FPS = 29.97
W, H = 3840, 2160


@dataclass
class Clip:
    name: str                     # e.g. D_20220220_1_0000_0030
    split: str                    # train / val / test (from the label file)
    boxes: np.ndarray             # (T, 23, 4) left, top, w, h; NaN where missing; index = video frame
    ents: list                    # [(team, id)] * 23, BALL last
    kicks: list                   # sorted video frames of labelled kicks
    offside: dict = field(default_factory=dict)  # kick frame -> set of (team, id)
    note: str = ""

    @property
    def T(self):
        return self.boxes.shape[0]

    @property
    def ball_idx(self):
        return len(self.ents) - 1

    def centers(self):
        return self.boxes[:, :, :2] + self.boxes[:, :, 2:] / 2


def read_tracks(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    teams, ids, attrs = rows[0][1:], rows[1][1:], rows[2][1:]
    data = [r for r in rows[3:] if r and r[0].strip() not in ("", "frame")]
    frames = np.array([int(float(r[0])) for r in data])
    vals = np.array([[float(v) if v not in ("", "nan", "NaN") else np.nan for v in r[1:]] for r in data])
    ents = []
    for t, i in zip(teams, ids):
        if (t, i) not in ents:
            ents.append((t, i))
    ents = [e for e in ents if e[0] != "BALL"] + [e for e in ents if e[0] == "BALL"]
    col = {(t, i, a): k for k, (t, i, a) in enumerate(zip(teams, ids, attrs))}
    T = int(frames.max())  # CSV frames are 1..T
    boxes = np.full((T, len(ents), 4), np.nan)
    for e_i, (t, i) in enumerate(ents):
        for a_i, a in enumerate(("bb_left", "bb_top", "bb_width", "bb_height")):
            boxes[frames - 1, e_i, a_i] = vals[:, col[(t, i, a)]]
    return boxes, ents


def load_clips(splits=("train", "val", "test")):
    clips = []
    for f in sorted(glob.glob(os.path.join(LABELS, "**", "*.json"), recursive=True)):
        lab = json.load(open(f))
        if lab["split"] not in splits:
            continue
        csvs = glob.glob(os.path.join(TRACKS, "*", "annotations", lab["clip"] + ".csv"))
        assert len(csvs) == 1, (lab["clip"], csvs)
        boxes, ents = read_tracks(csvs[0])
        evs = sorted(lab["events"], key=lambda e: e["frame"])
        clips.append(Clip(
            name=lab["clip"], split=lab["split"], boxes=boxes, ents=ents,
            kicks=[e["frame"] for e in evs],
            offside={e["frame"]: {(p["team"], p["id"]) for p in e["offside_players"]} for e in evs},
            note=lab.get("note", ""),
        ))
    names = [c.name for c in clips]
    assert len(names) == len(set(names)), "duplicate clip"
    by = {s: {c.name for c in clips if c.split == s} for s in splits}
    for a in splits:
        for b in splits:
            assert a == b or not (by[a] & by[b]), f"split overlap {a}/{b}"
    return clips


def ball_track(clip):
    """Interpolated ball centre (T, 2) and observed mask (T,)."""
    c = clip.centers()[:, clip.ball_idx]
    seen = ~np.isnan(c[:, 0])
    t = np.arange(clip.T)
    out = np.zeros((clip.T, 2))
    for d in range(2):
        out[:, d] = np.interp(t, t[seen], c[seen, d]) if seen.any() else np.nan
    return out, seen


def defends_left(clip):
    """Team id ('0'/'1') whose deepest player sits on the left (small x) over the clip."""
    cx = np.nanmean(clip.centers()[:, :, 0], axis=0)
    left_most = {}
    for team in ("0", "1"):
        idx = [k for k, e in enumerate(clip.ents) if e[0] == team]
        left_most[team] = np.nanmin(cx[idx])
    return "0" if left_most["0"] < left_most["1"] else "1"


if __name__ == "__main__":
    clips = load_clips()
    for s in ("train", "val", "test"):
        cs = [c for c in clips if c.split == s]
        nk = sum(len(c.kicks) for c in cs)
        no = sum(bool(v) for c in cs for v in c.offside.values())
        npl = sum(len(v) for c in cs for v in c.offside.values())
        miss = np.mean([np.isnan(c.boxes[:, c.ball_idx, 0]).mean() for c in cs])
        print(f"{s}: {len(cs)} clips, frames/clip {sorted({c.T for c in cs})}, kicks {nk}, "
              f"offside kicks {no}, offside players {npl}, mean ball-missing {miss:.1%}")
    print("defends_left per clip:", "".join(defends_left(c) for c in clips))
    pmiss = np.mean([np.isnan(c.boxes[:, :-1, 0]).mean() for c in clips])
    print(f"player boxes missing: {pmiss:.2%}")
