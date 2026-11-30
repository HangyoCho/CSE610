"""Picture of the rule on learned tracks vs ground truth at one kick frame.

  python -m offside.vis_learned <pred_dir> <team_ref.json|none> <out.jpg> [clip_suffix frame]
Draws predicted players coloured by predicted team, the predicted ball, the offside line from learned tracks (orange)
and from ground truth (magenta), and the human-labelled offside players (green). Picks a kick where they disagree
if no clip/frame is given.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

from . import eval_learned as E
from .data import TRACKS, ball_track, load_clips
from .figures import dashed
from .pitch import PitchMap
from .rule_offside import rule_at_pitch

def main():
    PM = PitchMap()

    pred_dir, ref, out = sys.argv[1], sys.argv[2], sys.argv[3]
    if ref != "none":
        E.TEAM_REF = json.load(open(ref))["ref"]
    want = (sys.argv[4], int(sys.argv[5])) if len(sys.argv) > 5 else None
    pick = None
    for c in load_clips(("val",)):
        if want and not c.name.endswith(want[0]):
            continue
        pb, pents, bconf = E.load_pred(os.path.join(pred_dir, c.name + ".npz"))
        pball, _ = E.pred_ball(pb, bconf)
        gball, _ = ball_track(c)
        for k in ([want[1]] if want else c.kicks):
            Hm = PM.H(c.name, k)
            goff, gline, gteam, gends = rule_at_pitch(c.boxes, c.ents, gball, k, "0", Hm)
            poff, pline, pteam, pends = rule_at_pitch(pb, pents, pball, k, "0", Hm)
            if want or (c.offside[k] and (pteam != gteam or abs(pline - gline) > 1.0)):
                pick = (c, k, pb, pents, pball, gball, gline, pline, pteam, gteam, poff, gends, pends)
                break
        if pick:
            break
    c, k, pb, pents, pball, gball, gline, pline, pteam, gteam, poff, gends, pends = pick
    cap = cv2.VideoCapture(glob.glob(os.path.join(TRACKS, "*", "videos", c.name + ".mp4"))[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, img = cap.read()
    H = img.shape[0]
    TEAM = {"0": (235, 140, 40), "1": (60, 60, 230)}
    for ends, col in ((gends, (255, 0, 255)), (pends, (0, 165, 255))):
        if ends is not None:
            dashed(img, ends[0], ends[1], col, 5)
    for j, e in enumerate(pents[:-1]):
        bx = pb[k, j]
        if np.isnan(bx[0]):
            continue
        l, t, w, h = bx
        cv2.rectangle(img, (int(l), int(t)), (int(l + w), int(t + h)), TEAM[e[0]], 3)
        if e in poff:
            cv2.rectangle(img, (int(l) - 8, int(t) - 8), (int(l + w) + 8, int(t + h) + 8), (0, 165, 255), 5)
    for e in c.offside[k]:
        i = c.ents.index(e); l, t, w, h = c.boxes[k, i]
        cv2.circle(img, (int(l + w / 2), int(t + h / 2)), 40, (60, 220, 60), 5)
    cv2.circle(img, (int(pball[k][0]), int(pball[k][1])), 18, (0, 230, 255), 4)
    cv2.circle(img, (int(gball[k][0]), int(gball[k][1])), 26, (255, 255, 255), 2)
    s = 1600 / img.shape[1]
    cv2.imwrite(out, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(json.dumps(dict(clip=c.name, frame=int(k), pred_team=pteam, gt_team=gteam, pred_line_m=float(pline), gt_line_m=float(gline),
                          labelled=sorted(map("-".join, c.offside[k])), flagged=len(poff))))


if __name__ == "__main__":
    main()
