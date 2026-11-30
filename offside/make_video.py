"""Demo video: drone frames with ground-truth boxes, the TCN kick probability strip, and the offside line at kicks.

  python -m offside.make_video <clip_suffix> <start> <end> <out.mp4> [--run runs/ckpt_tcn_r2_noisy --seed 0]
H.264 (yuv420p, faststart) via ffmpeg so it plays in any browser. Overlay text is English (OpenCV has no Hangul).
"""
import argparse
import glob
import json
import os
import subprocess

import cv2
import numpy as np
import torch

from .data import ROOT, TRACKS, ball_track, defends_left, load_clips
from .rule_offside import rule_at, rule_at_pitch
from .tcn import decode

TEAM = {"0": (235, 140, 40), "1": (60, 60, 230)}
W_OUT, H_VID, H_STRIP = 1280, 720, 150


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("start", type=int); ap.add_argument("end", type=int); ap.add_argument("out")
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "ckpt_tcn_r2_noisy"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hold", type=int, default=20, help="frames to keep the offside line after a detected kick")
    ap.add_argument("--pixel", action="store_true", help="old vertical pixel line instead of the pitch-homography line")
    ap.add_argument("--head", default=None, help="title text on the video (default: describes the TCN pipeline)")
    ap.add_argument("--ensemble", action="store_true", help="with --tracks: average every model_seed*.pt in --run (dirs joined by +)")
    ap.add_argument("--thr", type=float, default=None, help="override the decision threshold (e.g. the re-tuned ensemble threshold)")
    ap.add_argument("--tracks", default=None, help="dir of learned tracks: boxes, teams, ball and kick probabilities all "
                                                   "come from the video (fully automatic); GT kicks stay in the strip")
    a = ap.parse_args()
    c = [c for c in load_clips() if c.name.endswith(a.clip)][0]
    seen = None
    if a.tracks:
        from .eval_learned import load_pred, pred_ball
        from .features import frame_features
        from .tcn import model_from_ckpt, split_out
        boxes, ents, bconf = load_pred(os.path.join(a.tracks, c.name + ".npz"))
        T = min(len(boxes), 900)
        ball, seen = pred_ball(boxes, bconf)
        paths = (sorted(p for d in a.run.split("+") for p in glob.glob(os.path.join(d, "model_seed*.pt"))) if a.ensemble
                 else [os.path.join(a.run, f"model_seed{a.seed}.pt")])
        ctr = boxes[:T, :-1, :2] + boxes[:T, :-1, 2:] / 2
        feat = frame_features(ball[:T], seen[:T], ctr, np.array([int(e[0]) for e in ents[:-1]]), fill=False)
        probs, thrs = [], []
        for path in paths:
            ck = torch.load(path, weights_only=False, map_location="cpu")
            model = model_from_ckpt(ck); model.eval()
            with torch.no_grad():
                lg, _ = split_out(model(torch.from_numpy(((feat - ck["mu"]) / ck["sd"]).astype(np.float32))[None]))
            probs.append(torch.sigmoid(lg)[0].numpy()); thrs.append(ck["thr"])
        prob, thr = np.mean(probs, 0), float(np.mean(thrs))
    else:
        boxes, ents = c.boxes, c.ents
        prob = np.load(os.path.join(a.run, f"probs_seed{a.seed}.npz"))[c.name]
        thr = torch.load(os.path.join(a.run, f"model_seed{a.seed}.pt"), weights_only=False)["thr"]
        ball, _ = ball_track(c)
    if a.thr is not None:
        thr = a.thr
    pk, _ = decode(prob, thr)
    lt = defends_left(c)
    pm = None
    if not a.pixel:
        from .pitch import PitchMap
        pm = PitchMap()
    s = W_OUT / 3840
    ff = subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W_OUT}x{H_VID + H_STRIP}", "-r", "29.97", "-i", "-", "-c:v", "libx264", "-preset", "slow",
                           "-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(glob.glob(os.path.join(TRACKS, "*", "videos", c.name + ".mp4"))[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    active = None  # (kick frame, offside set, line)
    for f in range(a.start, a.end):
        ok, img = cap.read()
        if not ok:
            break
        if f in pk:
            if pm is not None:
                off, line, team, ends = rule_at_pitch(boxes, ents, ball, f, lt, pm.H(c.name, f))
            else:
                off, line, team = rule_at(boxes, ents, ball, f, lt)
                ends = np.array([[line, 0], [line, 2160]]) if line == line else None
            active = (f, off, ends, team)
        if active and f - active[0] > a.hold:
            active = None
        vis = cv2.resize(img, (W_OUT, H_VID), interpolation=cv2.INTER_AREA)
        b = boxes[f]
        if active and active[2] is not None:
            (x1, y1), (x2, y2) = active[2] * s
            n = int(np.hypot(x2 - x1, y2 - y1) // 14) + 1
            for i in range(n):                                  # dashed, along the projected goal-line parallel
                t0, t1 = i / n, min(1.0, (i + 0.55) / n)
                cv2.line(vis, (int(x1 + (x2 - x1) * t0), int(y1 + (y2 - y1) * t0)),
                         (int(x1 + (x2 - x1) * t1), int(y1 + (y2 - y1) * t1)), (255, 0, 255), 2, cv2.LINE_AA)
        for i, e in enumerate(ents[:-1]):
            if np.isnan(b[i, 0]):
                continue
            l, t, w, h = b[i] * s
            cv2.rectangle(vis, (int(l), int(t)), (int(l + w), int(t + h)), TEAM[e[0]], 1)
            if active and e in active[1]:
                cv2.rectangle(vis, (int(l) - 4, int(t) - 4), (int(l + w) + 4, int(t + h) + 4), (60, 220, 60), 2)
        if seen is None or seen[f]:
            cv2.circle(vis, (int(ball[f][0] * s), int(ball[f][1] * s)), 7, (0, 230, 255), 2)
        cv2.rectangle(vis, (0, 0), (W_OUT, 34), (0, 0, 0), -1)
        head = a.head or ("fully automatic: YOLO11s 3-class + ByteTrack + TCN + pitch homography" if a.tracks else
                          "GT tracks: TCN kick detector + offside line from pitch homography")
        cv2.putText(vis, f"val {c.name[-9:]}  frame {f}  t={f / 29.97:5.1f}s   {head}",
                    (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if active:
            n = len(active[1])
            cv2.putText(vis, f"KICK (team {active[3]})  offside players: {n}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 165, 255), 2, cv2.LINE_AA)
        # probability strip
        strip = np.full((H_STRIP, W_OUT, 3), 24, np.uint8)
        L = a.end - a.start
        xs = lambda fr: int((fr - a.start) / L * (W_OUT - 20)) + 10
        ys = lambda p: int(H_STRIP - 18 - p * (H_STRIP - 40))
        cv2.line(strip, (10, ys(thr)), (W_OUT - 10, ys(thr)), (90, 90, 90), 1)
        pts = np.array([[xs(fr), ys(prob[fr])] for fr in range(a.start, a.end)], np.int32)
        cv2.polylines(strip, [pts], False, (200, 200, 200), 1, cv2.LINE_AA)
        for k in c.kicks:
            if a.start <= k < a.end:
                cv2.line(strip, (xs(k), H_STRIP - 14), (xs(k), H_STRIP - 4), (60, 220, 60), 3)
        for k in pk:
            if a.start <= k < a.end:
                cv2.line(strip, (xs(k), 8), (xs(k), 20), (0, 165, 255), 3)
        cv2.line(strip, (xs(f), 0), (xs(f), H_STRIP), (255, 255, 255), 1)
        cv2.putText(strip, "kick probability   orange = detected kick   green = labelled kick   grey line = threshold",
                    (10, H_STRIP - 24 if False else 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
        ff.stdin.write(np.vstack([vis, strip]).tobytes())
    cap.release()
    ff.stdin.close(); ff.wait()
    print(json.dumps(dict(out=a.out, size_mb=round(os.path.getsize(a.out) / 1e6, 2), kicks=[k for k in c.kicks if a.start <= k < a.end],
                          detected=[k for k in pk if a.start <= k < a.end])))


if __name__ == "__main__":
    main()
