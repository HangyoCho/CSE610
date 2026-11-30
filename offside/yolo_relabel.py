"""3-class version of the tile dataset: team-0 player = 0, team-1 player = 1, ball = 2.

Images are not copied: the new dataset (on the Linux home disk) holds symbolic links to the existing tiles and new
label files recomputed from the ground-truth CSVs. Shirt colours do not change within the match, so the detector can
learn team identity directly.

  python -m offside.yolo_relabel <old_tiles_dir> <new_dir>
"""
import os
import sys

from .data import load_clips
from .yolo_data import TILE

def main():
    src, dst = sys.argv[1], sys.argv[2]
    clips = {c.name: c for c in load_clips(("train", "val"))}
    n = 0
    for split in ("train", "val"):
        os.makedirs(os.path.join(dst, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dst, "labels", split), exist_ok=True)
        for f in sorted(os.listdir(os.path.join(src, "images", split))):
            stem = f[:-4]
            clip, fr, x0, y0 = stem[:22], int(stem.split("_")[5]), int(stem.split("_")[6]), int(stem.split("_")[7])
            c = clips[clip]
            rows = []
            for i, e in enumerate(c.ents):
                l, t, w, h = c.boxes[fr, i]
                if l != l or w <= 1 or h <= 1:
                    continue
                cl, ct = max(l, x0), max(t, y0)
                cr, cb = min(l + w, x0 + TILE), min(t + h, y0 + TILE)
                if cr <= cl or cb <= ct or (cr - cl) * (cb - ct) < 0.5 * w * h:
                    continue
                k = 2 if e[0] == "BALL" else int(e[0])
                rows.append(f"{k} {((cl + cr) / 2 - x0) / TILE:.6f} {((ct + cb) / 2 - y0) / TILE:.6f} {(cr - cl) / TILE:.6f} {(cb - ct) / TILE:.6f}\n")
            link = os.path.join(dst, "images", split, f)
            if not os.path.lexists(link):
                os.symlink(os.path.join(src, "images", split, f), link)
            with open(os.path.join(dst, "labels", split, stem + ".txt"), "w") as fh:
                fh.write("".join(rows))
            n += 1
    with open(os.path.join(dst, "data.yaml"), "w") as fh:
        fh.write(f"path: {os.path.abspath(dst)}\ntrain: images/train\nval: images/val\nnames:\n  0: team0\n  1: team1\n  2: ball\n")
    print("relabelled", n)


if __name__ == "__main__":
    main()
