"""Demo video of the pixel-input end-to-end model (offside.e2e_pixel): video frames in, kicks and offside players out.

  python -m offside.e2e_pixel_video --run pix_s0 --clip D_20220220_1_1320_1350 --start 60 --end 660 --out pix.mp4
Overlay: offside heatmap (green), ball heatmap peak (yellow ring), flagged offside players at each detected kick
(green squares, held 1 s), kick probability strip with detected (orange) and labelled (green) kicks.
"""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np
import torch

from . import e2e_pixel as P
from .data import load_clips
from .pitch import PITCH_PTS, draw_model
from .tcn import decode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pix_s0")
    ap.add_argument("--clip", default="D_20220220_1_1320_1350")
    ap.add_argument("--start", type=int, default=60)
    ap.add_argument("--end", type=int, default=660)
    ap.add_argument("--out", default="pix_demo.mp4")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--smooth", type=int, default=0, help="--geo model: temporal median of its landmarks, +-k frames")
    ap.add_argument("--eval_json", default=None, help="take thr_k / thr_o from this evalonly result")
    ap.add_argument("--track_ball", action="store_true", help="draw the Viterbi ball path through the heatmap peaks")
    ap.add_argument("--use_own", action="store_true", help="a --calib model uses its own (line-map) homography")
    a = ap.parse_args()
    dev = torch.device("cuda")
    run = os.path.join(P.RUNS, a.run)
    summ = json.load(open(os.path.join(run, "summary.json")))
    if "final" in summ:
        thr_k, thr_o = summ["final"]["thr_k"], summ["final"]["thr_o_train"]
        stage = "final"
    else:                                    # mid-training preview: last val kick threshold, offside threshold 0.3
        last = [r for r in summ["log"] if "val" in r][-1]
        thr_k, thr_o = last["val"]["thr_k"], 0.3
        stage = f"epoch {last['epoch']} checkpoint"
    if a.eval_json:
        ev = json.load(open(os.path.join(run, a.eval_json)))
        thr_k, thr_o, stage = ev["thr_k"], ev["thr_o_train"], f"final, landmarks smoothed +-{ev.get('smooth', 0)} frames"
    model = P.build_model(summ["args"]).to(dev)
    model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location=dev))
    model.eval()
    if a.use_own:
        model.calib = False
    clip = [c for c in load_clips(("val",)) if c.name == a.clip][0]
    T = min(clip.T, P.VIDEO_T)
    feats, offmaps, balls, kps_img, ball_pk = [], {}, {}, {}, {}
    geo = isinstance(model, P.PixelE2EGeo)
    kp_all = P.landmarks_for(model, clip.name, T, dev, a.smooth) if geo else None
    with torch.no_grad():
        for i in range(0, T, 32):
            ts = list(range(i, min(T, i + 32)))
            x = P.norm_img(torch.from_numpy(P.read_frames(clip.name, ts)), dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kin = None if kp_all is None else torch.from_numpy(kp_all[ts]).to(dev)
                hm, f, kq = model.frames(x, kin)[:3]
                if kin is not None:
                    kq = kin
            feats.append(f.float())
            p = hm.float().sigmoid().cpu().numpy()
            for j, t in enumerate(ts):
                if a.start <= t < a.end:
                    offmaps[t] = p[j, 3]
                    if kq.numel():
                        kps_img[t] = np.stack([(kq[j, :, 0].float().cpu().numpy() + 1) * 640,
                                               (kq[j, :, 1].float().cpu().numpy() + 1) * 360], -1)
                b = p[j, 2]
                yy, xx = np.unravel_index(b.argmax(), b.shape)
                balls[t] = ((xx + 0.5) * 4, (yy + 0.5) * 4)
                bt = torch.from_numpy(b)
                nb = ((bt == torch.nn.functional.max_pool2d(bt[None, None], 3, 1, 1)[0, 0]) * bt).flatten()
                v, ix = nb.topk(12)
                ys_, xs_ = np.divmod(ix.numpy(), b.shape[1])
                ball_pk[t] = np.c_[v.numpy(), (xs_ + 0.5) * 12, (ys_ + 0.5) * 12]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kp = torch.sigmoid(model.temporal(torch.cat(feats)[None]).float())[0].cpu().numpy()
    if a.track_ball:
        path, _ = P.track_ball([ball_pk[t] for t in range(T)])
        balls = {t: (path[t, 0] / 3.0, path[t, 1] / 3.0) for t in range(T)}
    fr, sc = decode(kp, thr_k)
    flags = {}
    for k in fr:
        o = offmaps.get(int(k))
        if o is None:
            continue
        nms = (o == cv2.dilate(o, np.ones((3, 3), np.uint8))) & (o > thr_o)
        ys, xs = np.nonzero(nms)
        flags[int(k)] = [((x + 0.5) * 4, (y + 0.5) * 4) for x, y in zip(xs, ys)]
    Wd, Hd, strip = 1280, 720, 150
    proc = subprocess.Popen([a.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                             f"{Wd}x{Hd + 40 + strip}", "-r", "29.97", "-i", "-", "-c:v", "libx264", "-pix_fmt",
                             "yuv420p", "-crf", "23", a.out], stdin=subprocess.PIPE)
    span = a.end - a.start
    for t in range(a.start, a.end):
        img = cv2.imread(os.path.join(P.FRAMES, clip.name, f"{t:04d}.jpg"))
        o = cv2.resize(offmaps[t], (Wd, Hd), interpolation=cv2.INTER_LINEAR)
        # widen the 4-px peaks for display (max filter keeps their height), then soften
        o = cv2.GaussianBlur(cv2.dilate(o, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))), (0, 0), 3)
        green = np.zeros_like(img)
        green[..., 1] = 255
        al = np.clip(o / thr_o, 0, 1)[..., None] * 0.55          # 1 = the offside threshold
        img = (img * (1 - al) + green * al).astype(np.uint8)
        if t in kps_img:                      # the network's own landmarks and the pitch model through its homography
            Hp, _ = cv2.findHomography(kps_img[t], PITCH_PTS, 0)
            if Hp is not None:
                draw_model(img, Hp, col=(255, 220, 0), th=1)
            for x, y in kps_img[t]:
                cv2.drawMarker(img, (int(x), int(y)), (255, 220, 0), cv2.MARKER_CROSS, 16, 2)
        bx, by = balls[t]
        cv2.circle(img, (int(bx), int(by)), 10, (0, 230, 255), 2)
        recent = [k for k in flags if 0 <= t - k < 30]
        for g in clip.kicks:                                         # labelled offside players, for reference
            if 0 <= t - g < 30:
                for e in clip.offside[g]:
                    j = clip.ents.index(e)
                    cx, cy = clip.centers()[g, j] / 3.0
                    if not np.isnan(cx):
                        cv2.circle(img, (int(cx), int(cy)), 19, (255, 255, 255), 1, cv2.LINE_AA)
        for k in recent:
            for x, y in flags[k]:
                cv2.rectangle(img, (int(x) - 12, int(y) - 14), (int(x) + 12, int(y) + 14), (60, 255, 60), 2)
        canvas = np.zeros((Hd + 40 + strip, Wd, 3), np.uint8)
        canvas[40:40 + Hd] = img
        title = (f"val {clip.name[-9:]}  frame {t}  pixel-input end-to-end network ({('pitch-frame: white-line homography as calibration' if getattr(model, 'calib', False) else 'pitch-frame: its own line maps -> homography') if kps_img else 'image grid'}, {stage}): "
                 f"video in, kicks and offside players out")
        cv2.putText(canvas, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        if kps_img:
            cv2.rectangle(canvas, (0, 40 + Hd - 28), (720, 40 + Hd), (0, 0, 0), -1)
            cv2.putText(canvas, ("cyan = pitch lines through the white-line homography given to the network" if getattr(model, "calib", False) else "cyan = pitch lines through the network's own homography (crosses = its 6 landmarks)"),
                        (8, 40 + Hd - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 0), 1, cv2.LINE_AA)
        if recent:
            n = len(flags[recent[-1]])
            cv2.putText(canvas, f"KICK  offside players (network): {n}", (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (40, 170, 255), 2, cv2.LINE_AA)
        y0 = 40 + Hd
        cv2.putText(canvas, "kick probability (network)   orange = detected kick   green = labelled kick   |   "
                            "green box = flagged by the network, white ring = labelled offside player",
                    (8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        xs = np.linspace(0, Wd - 1, span).astype(int)
        ys = (y0 + strip - 15 - kp[a.start:a.end] * (strip - 45)).astype(int)
        cv2.polylines(canvas, [np.c_[xs, ys].astype(np.int32)], False, (220, 220, 220), 1, cv2.LINE_AA)
        for k in fr:
            if a.start <= k < a.end:
                xk = xs[int(k) - a.start]
                cv2.line(canvas, (xk, y0 + 25), (xk, y0 + 33), (40, 170, 255), 3)
        for g in clip.kicks:
            if a.start <= g < a.end:
                xg = xs[g - a.start]
                cv2.line(canvas, (xg, y0 + strip - 10), (xg, y0 + strip - 2), (60, 220, 60), 3)
        xt = xs[t - a.start]
        cv2.line(canvas, (xt, y0 + 22), (xt, y0 + strip), (255, 255, 255), 1)
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    proc.wait()
    print("wrote", a.out, "detected kicks", [int(k) for k in fr if a.start <= k < a.end],
          "labelled", [g for g in clip.kicks if a.start <= g < a.end],
          "flags", {k: len(v) for k, v in flags.items()})


if __name__ == "__main__":
    main()
