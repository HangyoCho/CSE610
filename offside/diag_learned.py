"""Why does the rule fail on learned tracks? Per GT kick frame: kicking team, offside line shift, team errors."""
import json
import os
import sys

import numpy as np

from . import eval_learned as E
from .data import ball_track, load_clips
from .rule_offside import rule_at

def main():
    pred_dir, ref = sys.argv[1], sys.argv[2]
    E.TEAM_REF = json.load(open(ref))["ref"]
    rows = []
    jumps = []
    for c in load_clips(("val",)):
        pb, pents, bconf = E.load_pred(os.path.join(pred_dir, c.name + ".npz"))
        pball, pseen = E.pred_ball(pb, bconf)
        gball, _ = ball_track(c)
        raw = pb[:, -1, :2] + pb[:, -1, 2:] / 2
        sp = np.hypot(*np.diff(raw, axis=0).T)
        jumps += list(sp[~np.isnan(sp)])
        for k in c.kicks:
            goff, gline, gteam = rule_at(c.boxes, c.ents, gball, k, "0")
            poff, pline, pteam = rule_at(pb, pents, pball, k, "0")
            m, _, _ = E.assign(c.boxes, c.ents, pb, pents, k)
            ball_err = float(np.hypot(*(pball[k] - gball[k])))
            wrong_team_near_line = 0
            for pe, ge in m.items():
                if pe[0] != ge[0]:
                    wrong_team_near_line += 1
            rows.append(dict(team_ok=pteam == gteam, line_dx=float(pline - gline) if pline == pline and gline == gline else np.nan,
                             ball_err=ball_err, n_team_err=wrong_team_near_line, n_pred=len(poff), n_gt=len(c.offside[k])))
    r = rows
    print("kicks", len(r))
    print("kicking team correct:", np.mean([x["team_ok"] for x in r]).round(3))
    dx = np.array([abs(x["line_dx"]) for x in r if x["team_ok"] and x["line_dx"] == x["line_dx"]])
    print("|line shift| px when kicking team correct: median %.1f, >20px %.2f, >100px %.2f" % (np.median(dx), np.mean(dx > 20), np.mean(dx > 100)))
    print("ball error at kick frame: median %.1f px, >20px %.2f" % (np.median([x["ball_err"] for x in r]), np.mean([x["ball_err"] > 20 for x in r])))
    print("team errors among matched players per kick: mean %.2f" % np.mean([x["n_team_err"] for x in r]))
    print("flagged per kick: pred %.2f vs gt %.2f" % (np.mean([x["n_pred"] for x in r]), np.mean([x["n_gt"] for x in r])))
    print("raw ball jumps between consecutive detections: >60px %.3f of steps, >200px %.3f" % (np.mean(np.array(jumps) > 60), np.mean(np.array(jumps) > 200)))


if __name__ == "__main__":
    main()
