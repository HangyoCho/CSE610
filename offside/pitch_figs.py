"""Figures and numbers for the pitch-homography offside line.

  python -m offside.pitch_figs <out_dir> [--keys runs/pitch_keyframes.json]

1. drone motion: halfway-line tilt (deg from image vertical) and centre-spot drift (px) per keyframe, all 60 clips
   (no labels involved);
2. how wrong a vertical pixel line is: at every train+val kick, the pixel rule's vertical line x = line mapped onto the
   pitch spans [x_min, x_max] metres across the 68 m width;
3. one train/val kick where the pixel and pitch rules disagree on a player, drawn with both lines;
4. the projected pitch model on the clip with the largest tilt change, first and last frame.
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

from .data import TRACKS, ball_track, defends_left, load_clips
from .pitch import WD, PitchMap, draw_model, to_image, to_pitch
from .rule_offside import rule_at, rule_at_pitch


def frame(name, f):
    cap = cv2.VideoCapture(glob.glob(os.path.join(TRACKS, "*", "videos", name + ".mp4"))[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    cap.release()
    return img


def dashed(img, p, q, col, th=3, seg=28):
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = int(np.hypot(*(q - p)) // seg) + 1
    for i in range(n):
        a, b = p + (q - p) * i / n, p + (q - p) * min(1.0, (i + 0.55) / n)
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), col, th, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--keys", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pm = PitchMap(a.keys)
    res = {}

    # 1. drone motion per keyframe
    motion = {}
    for name, (keys, pts) in pm.k.items():
        tilt = [float(np.degrees(np.arctan2(p[5, 0] - p[4, 0], p[5, 1] - p[4, 1]))) for p in pts]
        spot = np.array([to_image(pm.H(name, int(k)), [[52.5, 34.0]])[0] for k in keys])
        motion[name] = dict(keys=keys.tolist(), tilt=tilt, drift=np.linalg.norm(spot - spot[0], axis=1).tolist())
    rng = {n: max(m["tilt"]) - min(m["tilt"]) for n, m in motion.items()}
    dr = {n: max(m["drift"]) for n, m in motion.items()}
    allt = np.concatenate([m["tilt"] for m in motion.values()])
    res["motion"] = dict(clips=len(motion), tilt_min=float(allt.min()), tilt_max=float(allt.max()),
                         tilt_range_median=float(np.median(list(rng.values()))), tilt_range_max=float(max(rng.values())),
                         drift_median=float(np.median(list(dr.values()))), drift_max=float(max(dr.values())),
                         keyframes_min=int(min(len(m["keys"]) for m in motion.values())))
    top = sorted(rng, key=lambda n: -rng[n])[:5]
    grid = list(range(0, 900, 30)) + [899]
    json.dump({"title": "드론 기울기: 하프라인이 이미지 세로축과 이루는 각 (기울기 변화가 큰 5클립)",
               "x": {"label": "frame", "values": grid},
               "y": {"label": "deg"},
               "series": [{"name": n[-9:], "values": [round(float(np.interp(f, motion[n]["keys"], motion[n]["tilt"])), 3)
                                                      for f in grid]} for n in top]},
              open(os.path.join(a.out, "drone-tilt.json"), "w"), ensure_ascii=False)
    order = sorted(motion, key=lambda n: n[-9:])
    json.dump({"title": "클립별 드론 움직임 (센터 스폿의 최대 이동, px, 4K 기준)",
               "x": {"label": "clip", "values": [n[-9:] for n in order]},
               "series": [{"name": "센터 스폿 최대 이동 (px)", "values": [round(dr[n], 1) for n in order]}]},
              open(os.path.join(a.out, "drone-drift-per-clip.json"), "w"), ensure_ascii=False)

    # 2./3. pixel line vs pitch line at train+val kicks
    clips = load_clips(("train", "val"))
    spans, cases = [], []
    ys = np.linspace(0, 2160, 400)
    for c in clips:
        ball, _ = ball_track(c); lt = defends_left(c)
        for k in c.kicks:
            Hm = pm.H(c.name, k)
            off_px, line_px, team = rule_at(c.boxes, c.ents, ball, k, lt)
            off_pt, line_m, _, ends = rule_at_pitch(c.boxes, c.ents, ball, k, lt, Hm)
            if line_px == line_px:                         # the vertical pixel line, between the two touchlines
                q = to_pitch(Hm, np.c_[np.full_like(ys, line_px), ys])
                q = q[(q[:, 1] >= 0) & (q[:, 1] <= WD)]
                spans.append(float(q[:, 0].max() - q[:, 0].min()))
            for p in off_px ^ off_pt:
                cases.append(dict(clip=c.name, kick=int(k), player=list(p), pixel=p in off_px, pitch=p in off_pt,
                                  label=p in c.offside[k], line_px=float(line_px), line_m=line_m,
                                  ends=None if ends is None else ends.tolist(), team=team))
    res["vertical_line_error_m"] = dict(kicks=len(spans), median=float(np.median(spans)), p90=float(np.percentile(spans, 90)),
                                        max=float(np.max(spans)))
    res["disagreements"] = cases
    json.dump({"title": "세로 픽셀 선의 오차: 킥마다 그 선을 경기장에 옮겼을 때 양 터치라인 사이 x 차이 (m)",
               "x": {"label": "m", "values": [round(v, 2) for v in np.linspace(0, max(spans), 13)]},
               "series": [{"name": "킥 수", "values": np.histogram(spans, bins=np.linspace(0, max(spans), 14))[0].tolist()}]},
              open(os.path.join(a.out, "vertical-line-error.json"), "w"), ensure_ascii=False)

    if cases:
        agree = [d for d in cases if d["pitch"] == d["label"]]     # prefer a case the human label settles for the pitch rule
        cs = (agree or cases)[0]
        cs["player"] = tuple(cs["player"])
        c = [x for x in clips if x.name == cs["clip"]][0]
        img = frame(c.name, cs["kick"])
        k = cs["kick"]
        x = cs["line_px"]
        dashed(img, (x, 0), (x, 2160), (0, 165, 255), 4)                        # pixel rule: vertical line
        if cs["ends"]:
            dashed(img, *cs["ends"], (255, 0, 255), 4)                            # pitch rule: goal-line parallel
        b = c.boxes[k]
        for i, e in enumerate(c.ents[:-1]):
            if np.isnan(b[i, 0]):
                continue
            l, t, w, h = b[i]
            col = (235, 140, 40) if e[0] == "0" else (60, 60, 230)
            cv2.rectangle(img, (int(l), int(t)), (int(l + w), int(t + h)), col, 2)
            if e == cs["player"]:
                cv2.circle(img, (int(l + w / 2), int(t + h / 2)), 45, (60, 220, 60), 4)
        ball, _ = ball_track(c)
        cv2.circle(img, (int(ball[k][0]), int(ball[k][1])), 14, (0, 230, 255), 3)
        p = [b[i] for i, e in enumerate(c.ents[:-1]) if e == cs["player"]][0]
        cx, cy = int(p[0] + p[2] / 2), int(p[1] + p[3] / 2)
        x0, y0 = max(0, cx - 640), max(0, cy - 360)
        cv2.imwrite(os.path.join(a.out, "pixel-vs-pitch-line.jpg"), img[y0:y0 + 720, x0:x0 + 1280], [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(os.path.join(a.out, "pixel-vs-pitch-line-full.jpg"), cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        cs["player"] = list(cs["player"])
        res["example"] = cs

    # 4. overlay on the clip whose tilt changes most
    n = top[0]
    tiles = []
    for f in (0, 899):
        img = frame(n, f)
        draw_model(img, pm.H(n, f), th=5)
        cv2.putText(img, f"{n[-9:]}  frame {f}", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (255, 255, 255), 6, cv2.LINE_AA)
        tiles.append(cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA))
    cv2.imwrite(os.path.join(a.out, "pitch-overlay-tilt.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    res["overlay_clip"] = n
    json.dump(res, open(os.path.join(a.out, "pitch_figs.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}, indent=1))
    print("disagreements", len(cases), [(d["clip"][-9:], d["kick"], d["player"], "pixel says off" if d["pixel"] else "pitch says off",
                                         "label off" if d["label"] else "label on") for d in cases])


if __name__ == "__main__":
    main()
