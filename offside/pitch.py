"""Image -> pitch homography per clip, from the painted lines, and the offside rule in pitch coordinates.

The drone is not perfectly aligned with the pitch: goal lines and the halfway line are slightly slanted in the image,
so an offside line must be parallel to the goal line on the pitch, not a vertical pixel line.

Per clip: median of a few frames (removes the players) -> white-line mask inside the grass -> long straight lines ->
touchlines (top/bottom), goal lines (left/right) and the halfway line, each refined by least squares on its white
pixels -> 6 correspondences (4 corners + halfway x touchlines) -> homography to a 105 x 68 m pitch
(the penalty-area aspect in the image, 0.412, matches the 16.5 / 40.32 m standard).

  python -m offside.pitch <out.json> [--debug_dir DIR]       # all clips; reports reprojection error and drift
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

from .data import TRACKS, load_clips

L, WD = 105.0, 68.0


def median_frame(video, frames):
    cap = cv2.VideoCapture(video)
    imgs = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if ok:
            imgs.append(img)
    cap.release()
    return np.median(np.stack(imgs), axis=0).astype(np.uint8)


def masks(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    grass = ((hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 50)).astype(np.uint8)
    k = max(15, int(61 * img.shape[1] / 3840)) | 1
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))   # fill the painted lines
    field = cv2.erode(grass, np.ones((max(5, k // 4), max(5, k // 4)), np.uint8))
    white = ((hsv[..., 2] > 170) & (hsv[..., 1] < 60)).astype(np.uint8)
    return white & field, field


def fit_line(white, p1, p2, vertical, band=8):
    """least squares on white pixels within `band` px of the segment p1-p2. vertical: x = a*y + b, else y = a*x + b."""
    ys, xs = np.nonzero(white)
    (x1, y1), (x2, y2) = p1, p2
    if vertical:
        a = (x2 - x1) / (y2 - y1 + 1e-9); b = x1 - a * y1
        sel = np.abs(xs - (a * ys + b)) < band
        sel &= (ys >= min(y1, y2) - 50) & (ys <= max(y1, y2) + 50)
        return np.polyfit(ys[sel], xs[sel], 1) if sel.sum() > 50 else np.array([a, b])
    a = (y2 - y1) / (x2 - x1 + 1e-9); b = y1 - a * x1
    sel = np.abs(ys - (a * xs + b)) < band
    sel &= (xs >= min(x1, x2) - 50) & (xs <= max(x1, x2) + 50)
    return np.polyfit(xs[sel], ys[sel], 1) if sel.sum() > 50 else np.array([a, b])


def intersect(v, h):
    """v: x = a*y + b ; h: y = c*x + d"""
    a, b = v; c, d = h
    y = (c * b + d) / (1 - c * a)
    return np.array([a * y + b, y])


def estimate(img, scale=1.0):
    """scale < 1: detect and fit the lines on a downscaled frame (much faster), return full-resolution points."""
    if scale != 1.0:
        Hm, pts, err, lines = estimate(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        pts = pts / scale
        Hm, _ = cv2.findHomography(pts, PITCH_PTS, 0)
        return Hm, pts, err, lines
    white, field = masks(img)
    H, W = white.shape
    segs = cv2.HoughLinesP(white * 255, 1, np.pi / 720, threshold=150, minLineLength=int(0.08 * H), maxLineGap=60)
    segs = [] if segs is None else np.asarray(segs).reshape(-1, 4)
    vert, hor = [], []
    for x1, y1, x2, y2 in segs:
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        if abs(ang - 90) < 8:
            a = (x2 - x1) / (y2 - y1 + 1e-9)
            vert.append((x1 + a * (H / 2 - y1), min(y1, y2), max(y1, y2), (x1, y1), (x2, y2)))
        elif ang < 8 or ang > 172:
            a = (y2 - y1) / (x2 - x1 + 1e-9)
            hor.append((y1 + a * (W / 2 - x1), min(x1, x2), max(x1, x2), (x1, y1), (x2, y2)))

    def clusters(items, tol=25):
        """group collinear fragments by their intercept; keep (intercept, extent lo, extent hi, end points)"""
        out = []
        for it in sorted(items, key=lambda s: s[0]):
            if out and abs(it[0] - out[-1][0]) < tol:
                c = out[-1]
                lo, hi = min(c[1], it[1]), max(c[2], it[2])
                pts = c[3] + [it[3], it[4]]
                out[-1] = (np.mean([c[0], it[0]]), lo, hi, pts)
            else:
                out.append((it[0], it[1], it[2], [it[3], it[4]]))
        return out

    def span(c, vertical):
        pts = np.array(c[3], float)
        k = 1 if vertical else 0                           # extremes along the line direction
        return tuple(pts[np.argmin(pts[:, k])]), tuple(pts[np.argmax(pts[:, k])])

    vc = [c for c in clusters(vert) if c[2] - c[1] > 0.6 * H]     # goal lines, the halfway line, fences
    hc = [c for c in clusters(hor) if c[2] - c[1] > 0.45 * W]     # touchlines, banner edges (painted text is shorter)
    if len(vc) < 3 or len(hc) < 2:
        raise RuntimeError(f"not enough long lines: {len(vc)} vertical, {len(hc)} horizontal")
    # Fences and the banner edge below the pitch are also long straight white lines, so picking the outermost lines
    # fails on some frames. Instead try every (top, bottom, left, right, halfway) combination and keep the one whose
    # projected pitch model (boundary, penalty and goal areas, centre circle) lands on painted white pixels.
    fits = {}

    def fit(c, vertical):
        if id(c) not in fits:
            fits[id(c)] = fit_line(white, *span(c, vertical), vertical)
        return fits[id(c)]

    hit = cv2.dilate(white, np.ones((5, 5), np.uint8)).astype(bool)
    model = model_points()
    best = None
    tops = [c for c in hc if c[0] < 0.5 * H]; bots = [c for c in hc if c[0] >= 0.5 * H]
    lefts = [c for c in vc if c[0] < 0.5 * W]; rights = [c for c in vc if c[0] >= 0.5 * W]
    for tc in tops:
        for bc in bots:
            for lc in lefts:
                for rc in rights:
                    if rc[0] - lc[0] < 0.4 * W or bc[0] - tc[0] < 0.4 * H:
                        continue
                    mids = [c for c in vc if lc[0] + 0.3 * (rc[0] - lc[0]) < c[0] < lc[0] + 0.7 * (rc[0] - lc[0])]
                    for mc in mids or [None]:
                        lv, rv, th, bh = fit(lc, True), fit(rc, True), fit(tc, False), fit(bc, False)
                        img_pts = [intersect(lv, th), intersect(rv, th), intersect(rv, bh), intersect(lv, bh)]
                        if mc is not None:
                            mv = fit(mc, True)
                            img_pts += [intersect(mv, th), intersect(mv, bh)]
                        img_pts = np.array(img_pts, np.float64)
                        Hm, _ = cv2.findHomography(img_pts, PITCH_PTS[:len(img_pts)], 0)
                        if Hm is None:
                            continue
                        q = to_image(Hm, model)
                        ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
                        s = np.zeros(len(q), bool)
                        s[ok] = hit[q[ok, 1].astype(int), q[ok, 0].astype(int)]
                        score = s.mean()
                        if best is None or score > best[0]:
                            best = (score, Hm, img_pts, mc is not None)
    if best is None:
        raise RuntimeError("no consistent line combination")
    score, Hm, img_pts, has_mid = best
    if not has_mid:
        raise RuntimeError("halfway line not found")
    proj = cv2.perspectiveTransform(img_pts[None], Hm)[0]
    err_m = np.linalg.norm(proj - PITCH_PTS, axis=1)
    return Hm, img_pts, err_m, dict(score=float(score))


def model_points(step=0.5):
    """points every `step` m along every painted line of the 105 x 68 m model, used to score a candidate homography"""
    segs = [((0, 0), (L, 0)), ((L, 0), (L, WD)), ((L, WD), (0, WD)), ((0, WD), (0, 0)), ((L / 2, 0), (L / 2, WD))]
    for x0, s in ((0, 1), (L, -1)):
        for d, hw in ((16.5, 20.16), (5.5, 9.16)):
            a, b = (x0, WD / 2 - hw), (x0 + s * d, WD / 2 - hw)
            c, e = (x0 + s * d, WD / 2 + hw), (x0, WD / 2 + hw)
            segs += [(a, b), (b, c), (c, e)]
    pts = [np.linspace(p, q, int(np.hypot(q[0] - p[0], q[1] - p[1]) / step) + 1) for p, q in segs]
    t = np.linspace(0, 2 * np.pi, int(2 * np.pi * 9.15 / step), endpoint=False)
    pts.append(np.c_[L / 2 + 9.15 * np.cos(t), WD / 2 + 9.15 * np.sin(t)])
    return np.concatenate(pts)


def to_pitch(Hm, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, Hm).reshape(-1, 2)


def to_image(Hm, pts):
    return to_pitch(np.linalg.inv(Hm), pts)


def draw_model(img, Hm, col=(0, 255, 255), th=3):
    """project the pitch model (boundary, halfway, penalty and goal areas) back onto the image"""
    def poly(p, closed=False):
        q = to_image(Hm, p).astype(np.int32)
        cv2.polylines(img, [q], closed, col, th, cv2.LINE_AA)
    poly([[0, 0], [L, 0], [L, WD], [0, WD]], True)
    poly([[L / 2, 0], [L / 2, WD]])
    for x0, s in ((0, 1), (L, -1)):
        poly([[x0, WD / 2 - 20.16], [x0 + s * 16.5, WD / 2 - 20.16], [x0 + s * 16.5, WD / 2 + 20.16], [x0, WD / 2 + 20.16]])
        poly([[x0, WD / 2 - 9.16], [x0 + s * 5.5, WD / 2 - 9.16], [x0 + s * 5.5, WD / 2 + 9.16], [x0, WD / 2 + 9.16]])
    t = np.linspace(0, 2 * np.pi, 72)
    poly(np.c_[L / 2 + 9.15 * np.cos(t), WD / 2 + 9.15 * np.sin(t)], True)
    return img


PITCH_PTS = np.array([[0, 0], [L, 0], [L, WD], [0, WD], [L / 2, 0], [L / 2, WD]], np.float64)
MIN_SCORE = 0.5   # fraction of model points on white paint; correct fits score far higher (checked on debug frames)


def clip_keyframes(args):
    """single-frame line detection every `step` frames (the drone drifts in some clips)."""
    name, vid, n, step = args
    cap = cv2.VideoCapture(vid)
    keys, pts, errs, scores = [], [], [], []
    want = set(range(0, n, step)) | {n - 1}
    for f in range(n):                                     # sequential decode: seeking in 4K H.264 is far slower
        if not cap.grab():
            break
        if f not in want:
            continue
        ok, img = cap.retrieve()
        if not ok:
            continue
        try:
            _, p, e, info = estimate(img, scale=0.5)
        except Exception:
            continue
        if e.max() > 0.5 or info["score"] < MIN_SCORE:     # inconsistent line set or model off the paint -> reject
            continue
        keys.append(f); pts.append(p); errs.append(float(e.max())); scores.append(info["score"])
    cap.release()
    keys, pts = np.array(keys), np.array(pts)
    if len(keys) >= 5:                                     # temporal outlier rejection (median of 5 neighbours)
        good = []
        for i in range(len(keys)):
            lo, hi = max(0, i - 2), min(len(keys), i + 3)
            med = np.median(pts[lo:hi], axis=0)
            good.append(np.max(np.linalg.norm(pts[i] - med, axis=1)) < 40)
        keys, pts = keys[good], pts[np.array(good)]
        scores = [s for s, g in zip(scores, good) if g]
    return name, keys, pts, errs, scores


class PitchMap:
    """per-frame homography by linear interpolation of the 6 reference points between keyframes"""

    def __init__(self, path=None):
        path = path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "pitch_keyframes.json")
        d = json.load(open(path))
        self.k = {c: (np.array(v["keys"]), np.array(v["pts"])) for c, v in d.items() if v["keys"]}
        self.cache = {}

    def H(self, clip, f):
        if (clip, f) in self.cache:
            return self.cache[(clip, f)]
        keys, pts = self.k[clip]
        p = np.stack([np.stack([np.interp(f, keys, pts[:, j, d]) for d in range(2)]) for j in range(6)])
        Hm, _ = cv2.findHomography(p, PITCH_PTS, 0)
        self.cache[(clip, f)] = Hm
        return Hm


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--step", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--debug_dir", default=None)
    a = ap.parse_args()
    jobs = [(c.name, glob.glob(os.path.join(TRACKS, "*", "videos", c.name + ".mp4"))[0], min(c.T, 900), a.step) for c in load_clips()]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    jobs = [j for j in jobs if j[0] not in res]
    with Pool(a.workers) as pool:
        for name, keys, pts, errs, scores in pool.imap_unordered(clip_keyframes, jobs):
            motion = float(np.max(np.linalg.norm(pts - pts[0], axis=2))) if len(keys) else float("nan")
            res[name] = dict(keys=keys.tolist(), pts=pts.tolist(), max_err_m=max(errs) if errs else None, motion_px=motion,
                             scores=scores)
            print(f"{name[-9:]} keyframes {len(keys)}  max reproj {max(errs) if errs else float('nan'):.3f} m  "
                  f"model-on-paint min {min(scores) if scores else float('nan'):.2f}  "
                  f"max point motion within clip {motion:.1f} px", flush=True)
            json.dump(res, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
    json.dump(res, open(a.out, "w"))
    bad = [k for k, v in res.items() if len(v["keys"]) < 10]
    mot = [v["motion_px"] for v in res.values() if v["keys"]]
    print(f"clips {len(res)}, clips with <10 keyframes: {[b[-9:] for b in bad]}; motion median {np.median(mot):.1f} px, max {max(mot):.1f} px")
    if a.debug_dir:
        os.makedirs(a.debug_dir, exist_ok=True)
        pm = PitchMap(a.out)
        for name in sorted(res, key=lambda k: -res[k]["motion_px"])[:3]:
            vid = glob.glob(os.path.join(TRACKS, "*", "videos", name + ".mp4"))[0]
            cap = cv2.VideoCapture(vid)
            for f in (0, 450, 899):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
                if ok and name in pm.k:
                    draw_model(img, pm.H(name, f))
                    cv2.imwrite(os.path.join(a.debug_dir, f"{name[-9:]}_{f}.jpg"), cv2.resize(img, (1600, 900)), [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    main()
