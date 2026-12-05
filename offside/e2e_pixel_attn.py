"""What the pixel-input end-to-end model attends to (offside.e2e_pixel).

The model's global context is a 2-layer Transformer over the 40x23 stride-32 tokens of each frame. At every labelled
val kick frame, players get roles from the ground truth (analysis only; the model never sees it):
  kicker (nearest the ball), second-last defender (the offside line), labelled offside attackers,
  other attackers, other defenders.
For a query token (the ball's cell, or a labelled offside attacker's cell) we report the attention weight on each
role's cell divided by the uniform weight 1/920 ("lift"; 1 = uniform), per layer, heads averaged.
Also draws one kick frame: ball-token attention, offside-attacker attention, the offside heatmap output and the kick
head's ball soft-attention.

  python -m offside.e2e_pixel_attn --run pix_s0 [--clip D_20220220_1_1320_1350 --frame 174]
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import e2e_pixel as P
from .data import ball_track, defends_left, load_clips
from .pitch import PitchMap

ROLES = ["kicker", "second_last", "offside", "attacker", "defender"]


@torch.no_grad()
def attn_maps(model, x, kin=None):
    """Per-layer self-attention (n, L, L), heads averaged, recomputed exactly as the pre-norm encoder runs; grid (h, w)."""
    _, _, _, tok, (h, w), _, _ = model.ctx_input(x, kin)     # image-grid or pitch-coordinate position encoding
    out = []
    for layer in model.ctx.layers:
        xn = layer.norm1(tok)
        a, wts = layer.self_attn(xn, xn, xn, need_weights=True, average_attn_weights=True)
        tok = tok + a
        tok = tok + layer._ff_block(layer.norm2(tok))
        out.append(wts.float().cpu().numpy())
    return out, (h, w)


def roles_at(clip, t, pm):
    """GT roles at frame t with the pitch rule's definitions: {role: [player index]}, ball centre (4K px)."""
    ball, _ = ball_track(clip)
    b = clip.boxes[t]
    pl = [k for k in range(len(clip.ents) - 1) if not np.isnan(b[k, 0])]
    Hm = pm.H(clip.name, t)
    l, tp, w, h = b[pl, 0], b[pl, 1], b[pl, 2], b[pl, 3]
    corners = np.stack([np.c_[l, tp], np.c_[l + w, tp], np.c_[l + w, tp + h], np.c_[l, tp + h]], 1)
    pc = cv2.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float64), Hm).reshape(len(pl), 4, 2)
    bp = cv2.perspectiveTransform(np.array([[ball[t]]], np.float64), Hm)[0, 0]
    ki = int(np.argmin(np.linalg.norm(pc.mean(1) - bp, axis=1)))
    team = clip.ents[pl[ki]][0]
    sgn = 1 if team == defends_left(clip) else -1
    ext = pc[:, :, 0].max(1) if sgn > 0 else pc[:, :, 0].min(1)
    opp = sorted((i for i, k in enumerate(pl) if clip.ents[k][0] != team), key=lambda i: -sgn * ext[i])
    lab = clip.offside.get(t, set())
    r = {k: [] for k in ROLES}
    for i, k in enumerate(pl):
        e = clip.ents[k]
        if i == ki:
            r["kicker"].append(k)
        elif e[0] == team:
            r["offside" if e in lab else "attacker"].append(k)
        elif len(opp) > 1 and i == opp[1]:
            r["second_last"].append(k)
        else:
            r["defender"].append(k)
    return r, ball[t]


def cell(xy4k, h, w):
    """stride-32 token index of a 4K-pixel point (4K -> 1280 is a factor 3)."""
    c = int(np.clip(xy4k[0] / 3.0 / 32, 0, w - 1))
    rr = int(np.clip(xy4k[1] / 3.0 / 32, 0, h - 1))
    return rr * w + c


def overlay(img, m, color, gamma=0.5):
    m = m / max(1e-9, m.max())
    m = cv2.resize(m.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) ** gamma
    col = np.zeros_like(img)
    col[:] = color
    a = (0.75 * m)[..., None]
    return (img * (1 - a) + col * a).astype(np.uint8)


def boxes(img, clip, t, r):
    ctr = clip.centers()[t]
    for role, colr in (("offside", (60, 255, 60)), ("second_last", (40, 40, 255)), ("kicker", (0, 165, 255))):
        for k in r[role]:
            x, y = ctr[k] / 3.0
            cv2.rectangle(img, (int(x) - 12, int(y) - 15), (int(x) + 12, int(y) + 15), colr, 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pix_s0")
    ap.add_argument("--clip", default="D_20220220_1_1320_1350")
    ap.add_argument("--frame", type=int, default=174)
    a = ap.parse_args()
    dev = torch.device("cuda")
    run = os.path.join(P.RUNS, a.run)
    args = json.load(open(os.path.join(run, "summary.json")))["args"]
    model = P.build_model(args).to(dev)
    model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location=dev))
    model.eval()
    pm = PitchMap()
    clips = load_clips(("val",))
    lift = {q: {f"layer{li + 1}": {k: [] for k in ROLES + ["ball"]} for li in range(args["ctx_layers"])}
            for q in ("ball", "offside")}
    n_frames = 0
    for c in clips:
        for k in c.kicks:
            x = P.norm_img(torch.from_numpy(P.read_frames(c.name, [k])), dev)
            kin = None
            if getattr(model, "calib", False):
                kin = torch.from_numpy(P.whiteline_landmarks(c.name, k + 1)[k:k + 1]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                At, (h, w) = attn_maps(model, x, kin)
            r, bxy = roles_at(c, k, pm)
            ctr = c.centers()[k]
            L = h * w
            bq = cell(bxy, h, w)
            queries = {"ball": [bq], "offside": [cell(ctr[j], h, w) for j in r["offside"]]}
            for q, qs in queries.items():
                for qi in qs:
                    for li, A in enumerate(At):
                        row = A[0, qi] * L
                        for role in ROLES:
                            for j in r[role]:
                                cj = cell(ctr[j], h, w)
                                if cj != qi:
                                    lift[q][f"layer{li + 1}"][role].append(float(row[cj]))
                        if q != "ball" and bq != qi:
                            lift[q][f"layer{li + 1}"]["ball"].append(float(row[bq]))
            n_frames += 1
    stats = {q: {ly: {role: (float(np.mean(v)) if v else None, len(v)) for role, v in d.items()} for ly, d in lq.items()}
             for q, lq in lift.items()}
    stats["n_kick_frames"] = n_frames
    json.dump(stats, open(os.path.join(run, "attn_stats.json"), "w"), indent=1)
    for q in ("ball", "offside"):
        for ly, d in stats[q].items():
            print(q, "query", ly, {role: (round(m, 2) if m is not None else None) for role, (m, n) in d.items()})

    # one frame, four panels
    c = [x for x in clips if x.name == a.clip][0]
    t = a.frame
    img = P.read_frames(c.name, [t])[0][..., ::-1].copy()          # BGR for cv2
    x = P.norm_img(torch.from_numpy(P.read_frames(c.name, [t])), dev)
    kin = torch.from_numpy(P.whiteline_landmarks(c.name, t + 1)[t:t + 1]).to(dev) if getattr(model, "calib", False) else None
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        At, (h, w) = attn_maps(model, x, kin)
        hm = model.frames(x, kin)[0]
    p = hm.float().sigmoid()[0].cpu().numpy()
    r, bxy = roles_at(c, t, pm)
    ctr = c.centers()[t]
    bq = cell(bxy, h, w)
    widen = lambda m: cv2.GaussianBlur(cv2.dilate(cv2.resize(m.astype(np.float32), (1280, 720)),
                                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))), (0, 0), 3)
    pa = boxes(overlay(img, At[0][0][bq].reshape(h, w), (255, 80, 255)), c, t, r)
    pb = boxes(overlay(img, At[-1][0][bq].reshape(h, w), (255, 80, 255)), c, t, r)
    thr_o = json.load(open(os.path.join(run, "summary.json"))).get("final", {}).get("thr_o_train", 0.5)
    pc_ = boxes(overlay(img, np.clip(widen(p[3]) / thr_o, 0, 1), (60, 255, 60), gamma=1.0), c, t, r)
    pk = p[3] * (p[3] == cv2.dilate(p[3], np.ones((3, 3), np.uint8)))
    for yy, xx in zip(*np.nonzero(pk > 0.1)):
        X, Y = int((xx + 0.5) * 4), int((yy + 0.5) * 4)
        cv2.putText(pc_, f"{p[3, yy, xx]:.2f}", (X + 14, Y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (60, 255, 60) if p[3, yy, xx] > thr_o else (200, 200, 200), 1, cv2.LINE_AA)
    ball_att = torch.softmax(hm[0, 2].float().flatten(), 0).reshape(P.HM).cpu().numpy()
    pd = boxes(overlay(img, widen(ball_att), (0, 230, 255), gamma=0.5), c, t, r)
    by, bx = np.unravel_index(ball_att.argmax(), ball_att.shape)
    cv2.drawMarker(pd, (int((bx + 0.5) * 4), int((by + 0.5) * 4)), (0, 230, 255), cv2.MARKER_CROSS, 40, 2)
    for im in (pa, pb):
        cv2.circle(im, (int(bxy[0] / 3), int(bxy[1] / 3)), 14, (0, 230, 255), 2)
    titles = ["(a) context attention from the ball's token, layer 1",
              "(b) context attention from the ball's token, layer 2",
              f"(c) offside-player heatmap output (peaks; flagged above {thr_o:.2f})",
              "(d) kick head: spatial soft-attention over the ball channel (+ = peak)"]
    panels = []
    for im, ti in zip((pa, pb, pc_, pd), titles):
        im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
        bar = np.zeros((34, 960, 3), np.uint8)
        cv2.putText(bar, ti, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(np.vstack([bar, im]))
    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    leg = np.zeros((36, grid.shape[1], 3), np.uint8)
    cv2.putText(leg, f"val {c.name[-9:]} frame {t} (labelled kick).  green box = labelled offside attackers, red = "
                     f"second-last defender, orange = kicker (ground truth, for reference only)",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    out = os.path.join(run, f"attn_{c.name[-9:]}_{t}.jpg")
    cv2.imwrite(out, np.vstack([grid, leg]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", out)


if __name__ == "__main__":
    main()
