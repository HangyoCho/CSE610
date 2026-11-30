"""Learned tracks for RQ2: tiled YOLO detection -> ByteTrack (players) + gated ball -> team colours per tracklet.

  python -m offside.track_pipeline <weights.pt> <split> <out_dir> [--conf 0.1]
Writes <out_dir>/<clip>.npz with boxes (T, M+1, 4) [left, top, w, h, NaN when absent], teams (M,) in {0,1},
track ids, ball confidence, and per-frame detection counts. The last column is the ball.

Team assignment (no ground truth used): median shirt colour of each tracklet (field-green pixels removed),
k-means into two clusters; the cluster whose players sit further left on average is team 0, because team 0
defends the left goal in every clip of this half.
"""
import argparse
import glob
import os

import cv2
import numpy as np
from types import SimpleNamespace
import torch
from torchvision.ops import nms
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker

from .data import TRACKS, load_clips

TILE, XS, YS = 1280, (0, 1280, 2560), (0, 880)


def detect_frame(model, img, conf, dev):
    tiles = [img[y0:y0 + TILE, x0:x0 + TILE] for x0 in XS for y0 in YS]
    offs = [(x0, y0) for x0 in XS for y0 in YS]
    res = model.predict(tiles, imgsz=TILE, conf=conf, iou=0.5, device=dev, verbose=False, half=(dev != 'cpu'))
    boxes, scores, cls = [], [], []
    for r, (x0, y0) in zip(res, offs):
        if r.boxes is None or len(r.boxes) == 0:
            continue
        b = r.boxes.xyxy.float().cpu().numpy(); b[:, [0, 2]] += x0; b[:, [1, 3]] += y0
        boxes.append(b); scores.append(r.boxes.conf.float().cpu().numpy()); cls.append(r.boxes.cls.int().cpu().numpy())
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    b, s, c = np.concatenate(boxes), np.concatenate(scores), np.concatenate(cls)
    if len(model.names) == 3:                              # team0, team1, ball -> group players for NMS
        groups = [np.where(c <= 1)[0], np.where(c == 2)[0]]
    else:                                                  # player, ball
        groups = [np.where(c == 0)[0], np.where(c == 1)[0]]
    keep = []
    for idx in groups:                                     # merge tile overlaps per group
        if len(idx):
            kk = nms(torch.from_numpy(b[idx]).float(), torch.from_numpy(s[idx]).float(), 0.5).numpy()
            keep += list(idx[kk])
    keep = np.array(sorted(keep), int)
    return b[keep], s[keep], c[keep]


class Dets:
    """Minimal detections object for ultralytics' BYTETracker (conf, cls, xywh centre format, boolean indexing)."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = xyxy, conf, cls
        self.xywh = np.c_[(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2,
                          xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]] if len(xyxy) else np.zeros((0, 4))

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, m):
        return Dets(self.xyxy[m], self.conf[m], self.cls[m])


TRACK_ARGS = SimpleNamespace(tracker_type="bytetrack", track_high_thresh=0.25, track_low_thresh=0.1,
                             new_track_thresh=0.25, track_buffer=30, match_thresh=0.8, fuse_score=True)


def shirt_colour(img, box):
    x1, y1, x2, y2 = box.astype(int)
    w, h = x2 - x1, y2 - y1
    crop = img[max(0, y1 + h // 5):max(0, y2 - h // 5), max(0, x1 + w // 5):max(0, x2 - w // 5)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] > 30) & (hsv[:, 0] < 90) & (hsv[:, 1] > 60)
    px = crop.reshape(-1, 3)[~grass]
    if len(px) < 5:
        return None
    lab = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab, axis=0)


def run_clip(model, clip, conf, dev, max_frames=900):
    vid = glob.glob(os.path.join(TRACKS, "*", "videos", clip.name + ".mp4"))[0]
    cap = cv2.VideoCapture(vid)
    tracker = BYTETracker(TRACK_ARGS)
    T = min(clip.T, 900, max_frames)
    per_frame, ball = [], np.full((T, 4), np.nan)
    ball_conf = np.zeros(T)
    colours, xs, votes = {}, {}, {}
    prev = None
    for f in range(T):
        ok, img = cap.read()
        if not ok:
            break
        b, s, c = detect_frame(model, img, conf, dev)
        three = len(model.names) == 3
        pm = (c <= 1) if three else (c == 0)
        ball_cls = 2 if three else 1
        tr = tracker.update(Dets(b[pm].astype(np.float32), s[pm].astype(np.float32), c[pm].astype(np.float32)), img)
        rows = []
        for row in (tr if len(tr) else []):
            xyxy, tid = np.asarray(row[:4], float), row[4]
            if three:
                votes.setdefault(int(tid), [0.0, 0.0])[int(row[6])] += float(row[5])
            rows.append((int(tid), xyxy))
            if f % 3 == 0:
                col = shirt_colour(img, xyxy)
                if col is not None:
                    colours.setdefault(int(tid), []).append(col)
            xs.setdefault(int(tid), []).append((xyxy[0] + xyxy[2]) / 2)
        per_frame.append(rows)
        bi = np.where(c == ball_cls)[0]
        if len(bi):
            if prev is not None:                          # gate: prefer detections near the last ball
                d = np.hypot((b[bi, 0] + b[bi, 2]) / 2 - prev[0], (b[bi, 1] + b[bi, 3]) / 2 - prev[1])
                ok_b = bi[d < 120]
                bi = ok_b if len(ok_b) else bi
            j = bi[np.argmax(s[bi])]
            x1, y1, x2, y2 = b[j]
            ball[f] = (x1, y1, x2 - x1, y2 - y1); ball_conf[f] = s[j]; prev = ((x1 + x2) / 2, (y1 + y2) / 2)
    cap.release()
    ids = sorted({tid for rows in per_frame for tid, _ in rows})
    col = {i: k for k, i in enumerate(ids)}
    boxes = np.full((T, len(ids) + 1, 4), np.nan)
    for f, rows in enumerate(per_frame):
        for tid, (x1, y1, x2, y2) in rows:
            boxes[f, col[tid]] = (x1, y1, x2 - x1, y2 - y1)
    boxes[:, -1] = ball
    # team colours per tracklet -> 2 clusters
    feats, have = [], []
    for i in ids:
        if len(colours.get(i, [])) >= 2:
            feats.append(np.median(np.array(colours[i]), axis=0)); have.append(i)
    teams = np.full(len(ids), -1)
    if len(feats) >= 2:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
        _, lab, cen = cv2.kmeans(np.float32(feats), 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
        lab = lab.ravel()
        mx = [np.mean([np.mean(xs[i]) for i, l in zip(have, lab) if l == k]) for k in (0, 1)]
        left = int(np.argmin(mx))                         # cluster further left = team 0 (defends left)
        for i, l in zip(have, lab):
            teams[col[i]] = 0 if l == left else 1
    # 3-class detector: the team is the confidence-weighted vote of the tracklet's detections (overrides colours)
    for i in ids:
        if i in votes and sum(votes[i]) > 0:
            teams[col[i]] = int(np.argmax(votes[i]))
    # tracklets without colour: side of the pitch decides
    for i in ids:
        if teams[col[i]] < 0:
            teams[col[i]] = 0 if np.mean(xs[i]) < 1920 else 1
    colour = np.full((len(ids), 3), np.nan)
    for i in ids:
        if colours.get(i):
            colour[col[i]] = np.median(np.array(colours[i]), axis=0)
    return dict(boxes=boxes, teams=teams, ids=np.array(ids), ball_conf=ball_conf, colour=colour)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("split")
    ap.add_argument("out")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--device", default=None, help="cpu for a smoke test without a GPU reservation")
    ap.add_argument("--max_frames", type=int, default=900)
    ap.add_argument("--clips", nargs="*", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = a.device if a.device is not None else (0 if torch.cuda.is_available() else "cpu")
    model = YOLO(a.weights)
    for clip in load_clips((a.split,)):
        if a.clips and not any(clip.name.endswith(x) for x in a.clips):
            continue
        out = os.path.join(a.out, clip.name + ".npz")
        if os.path.exists(out):
            continue
        r = run_clip(model, clip, a.conf, dev, a.max_frames)
        np.savez_compressed(out, **r)
        print(clip.name, "tracks", len(r["ids"]), "ball frames", int((r["ball_conf"] > 0).sum()), flush=True)


if __name__ == "__main__":
    main()
