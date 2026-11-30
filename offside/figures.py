"""Figures for the write-ups: drone frames with boxes / offside line, and JSON data for the site's figure kit.

  python -m offside.figures <out_dir>
Frames need the local videos (clips 0900-1350); everything else needs only tracks and labels.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

from .data import ROOT, TRACKS, ball_track, defends_left, load_clips
from .features import ball_signals
from .rule_offside import rule_at, rule_at_pitch

PM = None


def pitch_map():
    global PM
    if PM is None:
        from .pitch import PitchMap
        PM = PitchMap()
    return PM


def dashed(img, p, q, col, th=4, seg=40):
    """dashed segment p-q (the offside line between the two touchlines, parallel to the goal line on the pitch)"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = max(1, int(np.hypot(*(q - p)) // seg))
    for i in range(n):
        a, b = p + (q - p) * i / n, p + (q - p) * min(1.0, (i + 0.55) / n)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, th, cv2.LINE_AA)


def line_x_at(ends, y):
    """image x of the offside line at image row y"""
    (x1, y1), (x2, y2) = ends
    return x1 + (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9)

TEAM_COL = {"0": (235, 140, 40), "1": (60, 60, 230)}   # BGR: team 0 blue-ish, team 1 red-ish
LINE_COL = (255, 0, 255)
LAB_COL = (60, 220, 60)
RULE_ONLY = (0, 170, 255)
BALL_COL = (0, 230, 255)


def video_frame(clip, f):
    vids = glob.glob(os.path.join(TRACKS, "*", "videos", clip.name + ".mp4"))
    if not vids:
        return None
    cap = cv2.VideoCapture(vids[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def draw_kick(clip, k, img, label_offside=True):
    """Boxes (team colour), ball, kicker ring, offside line, labelled / rule-only offside players."""
    b = clip.boxes[k]
    ball, _ = ball_track(clip)
    lt = defends_left(clip)
    rule, _, team, ends = rule_at_pitch(clip.boxes, clip.ents, ball, k, lt, pitch_map().H(clip.name, k))
    lab = clip.offside.get(k, set())
    line = float(np.mean(ends[:, 0])) if ends is not None else np.nan   # image x near the middle, for cropping
    if ends is not None:
        dashed(img, ends[0], ends[1], LINE_COL, 4)
    ctr = b[:, :2] + b[:, 2:] / 2
    dists = [np.hypot(*(ctr[i] - ball[k])) if not np.isnan(b[i, 0]) else 1e9 for i in range(len(clip.ents) - 1)]
    kicker = int(np.argmin(dists))
    for i, e in enumerate(clip.ents[:-1]):
        if np.isnan(b[i, 0]):
            continue
        l, t, w, h = b[i]
        p1, p2 = (int(l), int(t)), (int(l + w), int(t + h))
        cv2.rectangle(img, p1, p2, TEAM_COL[e[0]], 3)
        if label_offside and e in lab:
            cv2.rectangle(img, (p1[0] - 8, p1[1] - 8), (p2[0] + 8, p2[1] + 8), LAB_COL, 6)
        elif label_offside and e in rule:
            cv2.rectangle(img, (p1[0] - 8, p1[1] - 8), (p2[0] + 8, p2[1] + 8), RULE_ONLY, 6)
    kc = ctr[kicker]
    cv2.circle(img, (int(kc[0]), int(kc[1])), 45, (255, 255, 255), 4)
    cv2.circle(img, (int(ball[k][0]), int(ball[k][1])), 16, BALL_COL, 5)
    return rule, lab, line, team


def crop_around(img, xs, ys, pad=220, aspect=16 / 9):
    x0, x1 = max(0, int(min(xs) - pad)), min(img.shape[1], int(max(xs) + pad))
    y0, y1 = max(0, int(min(ys) - pad)), min(img.shape[0], int(max(ys) + pad))
    w, h = x1 - x0, y1 - y0
    if w / h < aspect:                                  # widen to the aspect ratio
        nw = int(h * aspect); c = (x0 + x1) // 2
        x0, x1 = max(0, c - nw // 2), min(img.shape[1], c + nw // 2)
    else:
        nh = int(w / aspect); c = (y0 + y1) // 2
        y0, y1 = max(0, c - nh // 2), min(img.shape[0], c + nh // 2)
    return img[y0:y1, x0:x1]


def save(img, path, width=1600):
    s = width / img.shape[1]
    out = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return os.path.getsize(path)


def frame_figures(clips, out):
    by = {c.name[-9:]: c for c in clips}
    made = {}
    # 1) a labelled kick with offside players (val clip), full view + zoom
    for name, k in (("1320_1350", None), ("1110_1140", None)):
        c = by[name]
        cands = [kk for kk in c.kicks if c.offside[kk]]
        if not cands:
            continue
        kk = max(cands, key=lambda x: len(c.offside[x]))
        img = video_frame(c, kk)
        if img is None:
            continue
        rule, lab, line, team = draw_kick(c, kk, img)
        made[f"offside-example-{name}-full.jpg"] = save(img.copy(), os.path.join(out, f"offside-example-{name}-full.jpg"))
        b = c.boxes[kk]; ball, _ = ball_track(c)
        idx = [c.ents.index(e) for e in (lab | rule)] or [0]
        xs = [b[i, 0] for i in idx] + [b[i, 0] + b[i, 2] for i in idx] + [line, ball[kk][0]]
        ys = [b[i, 1] for i in idx] + [b[i, 1] + b[i, 3] for i in idx] + [ball[kk][1]]
        made[f"offside-example-{name}-zoom.jpg"] = save(crop_around(img, xs, ys), os.path.join(out, f"offside-example-{name}-zoom.jpg"))
        made[f"offside-example-{name}-info"] = dict(clip=c.name, frame=int(kk), labelled=sorted(map("-".join, lab)),
                                                     rule=sorted(map("-".join, rule)), line=float(line))
        break
    # 2) a near-line disagreement (rule flags, label does not) in the local range
    for c in clips:                                     # train+val only (the caller passes no test clips)
        ball, _ = ball_track(c); lt = defends_left(c)
        for kk in c.kicks:
            rule, _, team, ends = rule_at_pitch(c.boxes, c.ents, ball, kk, lt, pitch_map().H(c.name, kk))
            line = float(np.mean(ends[:, 0])) if ends is not None else 0.0
            extra = rule - c.offside[kk]
            if extra:
                img = video_frame(c, kk)
                if img is None:
                    continue
                draw_kick(c, kk, img)
                b = c.boxes[kk]
                idx = [c.ents.index(e) for e in extra] + [c.ents.index(e) for e in c.offside[kk]]
                xs = [b[i, 0] for i in idx] + [b[i, 0] + b[i, 2] for i in idx] + [line]
                ys = [b[i, 1] for i in idx] + [b[i, 1] + b[i, 3] for i in idx]
                made["offside-near-line.jpg"] = save(crop_around(img, xs, ys, pad=160), os.path.join(out, "offside-near-line.jpg"))
                made["offside-near-line-info"] = dict(clip=c.name, frame=int(kk), rule_only=sorted(map("-".join, extra)))
                break
        if "offside-near-line.jpg" in made:
            break
    # 3) filmstrip around a kick: crops centred on the ball, frames k-3..k+3
    c = by["1290_1320"] if "1290_1320" in by else clips[0]
    kk = c.kicks[len(c.kicks) // 2]
    ball, _ = ball_track(c)
    tiles = []
    for f in range(kk - 3, kk + 4):
        img = video_frame(c, f)
        if img is None:
            break
        bx, by_ = ball[kk]
        x0, y0 = int(max(0, bx - 170)), int(max(0, by_ - 170))
        tile = img[y0:y0 + 340, x0:x0 + 340].copy()
        cv2.circle(tile, (int(ball[f][0] - x0), int(ball[f][1] - y0)), 14, BALL_COL, 3)
        col = (60, 220, 60) if f == kk else (255, 255, 255)
        cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), col, 8 if f == kk else 2)
        cv2.putText(tile, f"{f - kk:+d}", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 3, cv2.LINE_AA)
        tiles.append(tile)
    if len(tiles) == 7:
        strip = np.hstack(tiles)
        made["kick-filmstrip.jpg"] = save(strip, os.path.join(out, "kick-filmstrip.jpg"), width=1750)
        made["kick-filmstrip-info"] = dict(clip=c.name, frame=int(kk))
    return made


def json_figures(clips, out):
    made = {}
    # ball speed / acceleration aligned to the kick frame (all 439 kicks)
    W = 15
    sp_rows, ac_rows = [], []
    for c in clips:
        ball, _ = ball_track(c)
        _, sp, ac = ball_signals(ball)
        for k in c.kicks:
            if W <= k < len(sp) - W:
                sp_rows.append(sp[k - W:k + W + 1]); ac_rows.append(ac[k - W:k + W + 1])
    sp_rows, ac_rows = np.array(sp_rows), np.array(ac_rows)
    x = list(range(-W, W + 1))
    d = {"title": "kick frame 기준 공 속도·가속도 (439 kicks)", "x": {"label": "kick frame 기준 프레임", "values": x},
         "series": [{"name": "속도 중앙값", "values": np.round(np.median(sp_rows, 0), 2).tolist(), "unit": "px/frame"},
                    {"name": "속도 상위 25%", "values": np.round(np.percentile(sp_rows, 75, 0), 2).tolist(), "unit": "px/frame"},
                    {"name": "가속도 중앙값", "values": np.round(np.median(ac_rows, 0), 2).tolist(), "unit": "px/frame²", "panel": 1}],
         "panels": [{"label": "속도", "unit": "px/frame"}, {"label": "가속도", "unit": "px/frame²"}],
         "bands": [{"from": -1, "to": 1, "label": "kick ±1"}]}
    json.dump(d, open(os.path.join(out, "ball-signal-around-kick.json"), "w"), ensure_ascii=False)
    made["ball-signal-around-kick.json"] = len(sp_rows)
    # one val clip: TCN / BiGRU probability with the labelled kicks as bands
    runs = os.path.join(ROOT, "runs")
    pt = np.load(os.path.join(runs, "tcn_r1_pw5_L6", "probs_seed0.npz"))
    pg = np.load(os.path.join(runs, "gru_r1_pw5_L6", "probs_seed0.npz"))
    c = [c for c in clips if c.name.endswith("1440_1470")][0]
    ball, _ = ball_track(c); _, sp, _ = ball_signals(ball)
    T = min(len(pt[c.name]), 900)
    d = {"title": f"val 클립 {c.name[-9:]}: 프레임별 kick 확률과 정답 kick", "x": {"label": "프레임", "values": list(range(T))},
         "series": [{"name": "TCN", "values": np.round(pt[c.name][:T], 3).tolist()},
                    {"name": "BiGRU", "values": np.round(pg[c.name][:T], 3).tolist()},
                    {"name": "공 속도", "values": np.round(sp[:T], 1).tolist(), "unit": "px/frame", "panel": 1}],
         "panels": [{"label": "kick 확률", "unit": ""}, {"label": "공 속도", "unit": "px/frame"}],
         "bands": [{"from": k - 1, "to": k + 1, "label": "kick"} for k in c.kicks]}
    json.dump(d, open(os.path.join(out, "kick-probability-val-clip.json"), "w"), ensure_ascii=False)
    made["kick-probability-val-clip.json"] = len(c.kicks)
    # per-labeller block: offside-kick rate and rule agreement
    blocks = [(0, 450), (450, 900), (900, 1350), (1350, 1800)]
    rate, P, R = [], [], []
    for lo, hi in blocks:
        cs = [c for c in clips if lo <= int(c.name[-9:-5]) < hi]
        nk = sum(len(c.kicks) for c in cs); no = sum(bool(v) for c in cs for v in c.offside.values())
        tp = fp = fn = 0
        for c in cs:
            ball, _ = ball_track(c); lt = defends_left(c)
            for k in c.kicks:
                r, _, _ = rule_at(c.boxes, c.ents, ball, k, lt)
                tp += len(r & c.offside[k]); fp += len(r - c.offside[k]); fn += len(c.offside[k] - r)
        rate.append(round(no / nk, 3)); P.append(round(tp / max(1, tp + fp), 3)); R.append(round(tp / max(1, tp + fn), 3))
    d = {"title": "라벨러 구간별 오프사이드 kick 비율과 기하 규칙 일치도", "categories": [f"{lo:04d}–{hi:04d} s" for lo, hi in blocks],
         "unit": "", "valueLabel": "비율",
         "series": [{"name": "오프사이드 kick 비율", "values": rate}, {"name": "규칙 precision", "values": P},
                    {"name": "규칙 recall", "values": R}]}
    json.dump(d, open(os.path.join(out, "labeller-blocks.json"), "w"), ensure_ascii=False)
    made["labeller-blocks.json"] = rate
    # signed distance of mismatched players to the offside line
    fp_d, fn_d = [], []
    for c in clips:
        ball, _ = ball_track(c); lt = defends_left(c)
        for k in c.kicks:
            off, line, team = rule_at(c.boxes, c.ents, ball, k, lt, -1e9)
            if team is None or np.isnan(line):
                continue
            sgn = 1 if team == lt else -1; b = c.boxes[k]
            rule_set, _, _ = rule_at(c.boxes, c.ents, ball, k, lt)
            for e in off | c.offside[k]:
                i = c.ents.index(e)
                if np.isnan(b[i, 0]):
                    continue
                dist = sgn * (((b[i, 0] + b[i, 2]) if sgn > 0 else b[i, 0]) - line)
                if e in rule_set and e not in c.offside[k]:
                    fp_d.append(dist)
                elif e in c.offside[k] and e not in rule_set:
                    fn_d.append(dist)
    edges = [-1e9, -5, 0, 5, 10, 15, 30, 100, 1e9]
    labels = ["< −5", "−5–0", "0–5", "5–10", "10–15", "15–30", "30–100", "> 100"]
    hist = lambda v: [int(sum(edges[i] < x <= edges[i + 1] for x in v)) for i in range(len(labels))]
    d = {"title": "규칙과 라벨이 어긋난 선수의 offside line까지 거리", "categories": labels, "unit": "명", "valueLabel": "선수 수 (px, + = 라인 너머)",
         "series": [{"name": "규칙만 표시", "values": hist(fp_d)}, {"name": "라벨만 표시", "values": hist(fn_d)}]}
    json.dump(d, open(os.path.join(out, "mismatch-distance.json"), "w"), ensure_ascii=False)
    made["mismatch-distance.json"] = (len(fp_d), len(fn_d))
    # label statistics per split
    sp_names = ("train", "val", "test")
    d = {"title": "분할별 라벨 수", "categories": list(sp_names), "unit": "개", "valueLabel": "개수",
         "series": [{"name": "kicks", "values": [sum(len(c.kicks) for c in clips if c.split == s) for s in sp_names]},
                    {"name": "오프사이드 kick", "values": [sum(bool(v) for c in clips if c.split == s for v in c.offside.values()) for s in sp_names]},
                    {"name": "오프사이드 선수", "values": [sum(len(v) for c in clips if c.split == s for v in c.offside.values()) for s in sp_names]}]}
    json.dump(d, open(os.path.join(out, "labels-per-split.json"), "w"), ensure_ascii=False)
    # kicks per clip along the match
    d = {"title": "클립별 kick 수 (30 s 단위, 경기 시간 순)", "x": {"label": "경기 시간 (s, 클립 시작)", "values": [int(c.name[-9:-5]) for c in sorted(clips, key=lambda c: c.name)]},
         "series": [{"name": "kicks", "values": [len(c.kicks) for c in sorted(clips, key=lambda c: c.name)]},
                    {"name": "오프사이드 kick", "values": [sum(bool(v) for v in c.offside.values()) for c in sorted(clips, key=lambda c: c.name)]}],
         "bands": [{"from": 1260, "to": 1500, "label": "val"}, {"from": 1530, "to": 1770, "label": "test"}]}
    json.dump(d, open(os.path.join(out, "kicks-per-clip.json"), "w"), ensure_ascii=False)
    # ball trajectory of one clip with kick positions (pixels, y flipped so up = up on screen)
    c = [c for c in clips if c.name.endswith("1440_1470")][0]
    ball, _ = ball_track(c)
    t = (np.arange(len(ball)) / 29.97).round(2).tolist()
    trajs = [{"name": "공 궤적", "t": t, "x": ball[:, 0].round(1).tolist(), "y": (-ball[:, 1]).round(1).tolist()}]
    for i, k in enumerate(c.kicks):
        trajs.append({"name": f"kick {i + 1}", "t": [round(k / 29.97, 2)] * 2,
                      "x": [round(float(ball[k, 0]), 1)] * 2, "y": [round(float(-ball[k, 1]), 1)] * 2})
    d = {"title": f"val 클립 {c.name[-9:]} 공 궤적과 kick 위치 (4K 픽셀)", "unit": "px", "trajectories": trajs,
         "scene": {"rects": [[0, -2160, 3840, 0]], "lines": [[[1920, 0], [1920, -2160]]]}}
    json.dump(d, open(os.path.join(out, "ball-trajectory-val-clip.json"), "w"), ensure_ascii=False)
    return made


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    clips = load_clips()
    print(json.dumps(json_figures(clips, out), ensure_ascii=False))
    print(json.dumps(frame_figures(clips, out), ensure_ascii=False))
