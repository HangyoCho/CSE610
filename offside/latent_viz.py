"""What the kick detectors carry inside: hidden states (TCN, BiMamba) and Mamba's selection step size Delta.

  python -m offside.latent_viz <out_dir> --tracks <val learned-track dir> --tcn <run>/model_seed0.pt --mamba <run>/model_seed0.pt
Outputs (val clips, learned tracks):
  latent-pca-{tcn,mamba}.json   per-frame hidden vectors -> 2-D PCA, coloured by distance to the nearest labelled kick
  mamba-delta-<clip>.json       one clip: kick probability (TCN, Mamba) and Mamba's mean Delta per direction over time
  latent.png, mamba-delta.png   the same as static figures (for the repository README)
  latent_stats.json             how well each latent signal separates kick frames from frames far from any kick (AUC)
Delta_t = softplus(dt_proj(x_t)) is Mamba's input-dependent step size: large Delta = the state is overwritten by the
current frame (a "reset"), small Delta = the state carries on. If Mamba has learned kicks as events, Delta should peak there.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_clips
from .features import clip_arrays, frame_features
from .tcn import model_from_ckpt, split_out

PAL = {"kick": "#2a78d6", "near": "#eb6834", "far": "#9a9893"}       # slot 1, slot 2, neutral gray
CATS = [("kick", "kick ±2 프레임"), ("near", "kick에서 3–10 프레임"), ("far", "kick에서 10 프레임 넘게")]


def auc(pos, neg):
    """P(score of a kick frame > score of a far frame), ties half (Mann-Whitney)."""
    s = np.r_[pos, neg]
    r = s.argsort().argsort().astype(float) + 1
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    r = (sums / cnt)[inv]
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def run_model(ck, feats):
    """-> prob (T,), hidden (T, H), and for BiMamba the mean Delta per block (dict name -> (T,))."""
    model = model_from_ckpt(ck)
    caps, deltas = {}, {}
    hooks = []
    if ck["args"]["arch"] == "tcn":
        hooks.append(model.blocks.register_forward_hook(lambda m, i, o: caps.__setitem__("h", o[0].T.detach())))
    else:
        hooks.append(model.head.register_forward_pre_hook(lambda m, i: caps.__setitem__("h", i[0][0].detach())))
        for name, stack in (("fw", model.fw), ("bw", model.bw)):
            for li, blk in enumerate(stack):
                key = f"{name}{li + 1}"
                hooks.append(blk.dt_proj.register_forward_hook(
                    lambda m, i, o, key=key: deltas.__setitem__(key, F.softplus(o)[0].mean(-1).detach())))
    x = torch.from_numpy(((feats - ck["mu"]) / ck["sd"]).astype(np.float32))[None]
    with torch.no_grad():
        lg, _ = split_out(model(x))
    for h in hooks:
        h.remove()
    d = {k: (v.flip(0) if k.startswith("bw") else v).numpy() for k, v in deltas.items()}   # backward stack runs on reversed time
    return torch.sigmoid(lg)[0].numpy(), caps["h"].numpy(), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tracks", default=None, help="learned-track dir; omit with --gt")
    ap.add_argument("--gt", action="store_true", help="use the ground-truth tracks instead of learned tracks")
    ap.add_argument("--tcn", required=True)
    ap.add_argument("--mamba", default=None)
    ap.add_argument("--clip", default="1320_1350")
    ap.add_argument("--max_points", type=int, default=1800)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    clips = load_clips(("val",))
    if a.gt:
        arrs = {c.name: (*clip_arrays(c), True) for c in clips}
    else:                                                       # learned tracks need offside.tcn.learned_arrays
        from .tcn import learned_arrays
        arrs = learned_arrays(clips, [a.tracks])
    cks = {"tcn": torch.load(a.tcn, weights_only=False, map_location="cpu")}
    if a.mamba:
        cks["mamba"] = torch.load(a.mamba, weights_only=False, map_location="cpu")
    src = "정답 tracks" if a.gt else "학습 tracks"
    per = {m: {"H": [], "dist": [], "prob": {}, "delta": {}} for m in cks}
    for c in clips:
        b, s, p, t, fill = arrs[c.name]
        feats = frame_features(b, s, p, t, fill=fill)
        T = len(feats)
        ks = np.array([k for k in c.kicks if k < T])
        dist = np.abs(np.arange(T)[:, None] - ks[None]).min(1) if len(ks) else np.full(T, 999)
        for m, ck in cks.items():
            prob, H, d = run_model(ck, feats)
            per[m]["H"].append(H); per[m]["dist"].append(dist); per[m]["prob"][c.name] = prob
            if d:
                per[m]["delta"][c.name] = d
    stats = {}
    rng = np.random.default_rng(0)
    for m in cks:
        H = np.concatenate(per[m]["H"]); dist = np.concatenate(per[m]["dist"])
        Hc = H - H.mean(0)
        U, S, Vt = np.linalg.svd(Hc, full_matrices=False)
        Z = Hc @ Vt[:2].T
        var = (S[:2] ** 2 / (S ** 2).sum()).tolist()
        kick, near, far = dist <= 2, (dist > 2) & (dist <= 10), dist > 10
        a1 = auc(Z[kick, 0], Z[far, 0])
        stats[m] = dict(frames=int(len(H)), hidden=int(H.shape[1]), pca_var=[round(v, 3) for v in var],
                        auc_pc1_kick_vs_far=round(max(a1, 1 - a1), 3))
        idx = np.r_[np.where(kick)[0], rng.choice(np.where(near)[0], min(near.sum(), a.max_points // 3), replace=False),
                    rng.choice(np.where(far)[0], min(far.sum(), a.max_points // 2), replace=False)]
        lab = np.where(kick, "kick", np.where(near, "near", "far"))
        name = {"tcn": "TCN", "mamba": "BiMamba"}[m]
        json.dump({"title": f"{name} 은닉 상태의 PCA (val {src}, 프레임 {len(H):,}개 중 일부)",
                   "x": {"label": f"PC1 ({var[0] * 100:.0f}%)"}, "y": {"label": f"PC2 ({var[1] * 100:.0f}%)"},
                   "points": [{"x": round(float(Z[i, 0]), 3), "y": round(float(Z[i, 1]), 3), "category": dict(CATS)[lab[i]]}
                              for i in idx]},
                  open(os.path.join(a.out, f"latent-pca-{m}.json"), "w"), ensure_ascii=False)
        per[m]["Z"], per[m]["lab"] = Z, lab
    if "mamba" not in cks:                                      # TCN only: one latent panel, no Delta
        json.dump(stats, open(os.path.join(a.out, "latent_stats.json"), "w"), indent=1)
        print(json.dumps(stats, indent=1))
        plot_latent(a, per, stats, ("tcn",), rng)
        return
    # Delta statistics over all val frames
    dist = np.concatenate(per["mamba"]["dist"])
    kick, far = dist <= 2, dist > 10
    for key in ("fw1", "fw2", "bw1", "bw2"):
        v = np.concatenate([per["mamba"]["delta"][c.name][key] for c in clips])
        stats["mamba"][f"auc_delta_{key}"] = round(auc(v[kick], v[far]), 3)
        stats["mamba"][f"delta_ratio_{key}"] = round(float(v[kick].mean() / v[far].mean()), 3)
    json.dump(stats, open(os.path.join(a.out, "latent_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))
    # one clip over time
    c = [x for x in clips if x.name.endswith(a.clip)][0]
    dl = per["mamba"]["delta"][c.name]
    T = len(per["tcn"]["prob"][c.name])
    fw = (dl["fw1"] + dl["fw2"]) / 2; bw = (dl["bw1"] + dl["bw2"]) / 2
    json.dump({"title": f"val {a.clip}: kick 확률과 Mamba의 선택 단계 Δ (학습된 tracks)",
               "x": {"label": "frame", "values": list(range(T))},
               "panels": [{"label": "kick 확률", "unit": ""}, {"label": "Mamba Δ (채널 평균)", "unit": ""}],
               "bands": [{"from": int(k) - 2, "to": int(k) + 2, "label": "kick"} for k in c.kicks],
               "series": [{"name": "TCN", "values": [round(float(v), 4) for v in per["tcn"]["prob"][c.name]], "panel": 0},
                          {"name": "BiMamba", "values": [round(float(v), 4) for v in per["mamba"]["prob"][c.name]], "panel": 0},
                          {"name": "Δ 앞방향", "values": [round(float(v), 4) for v in fw], "panel": 1},
                          {"name": "Δ 뒷방향", "values": [round(float(v), 4) for v in bw], "panel": 1}]},
              open(os.path.join(a.out, f"mamba-delta-{a.clip}.json"), "w"), ensure_ascii=False)
    # static figures for the README
    plot_latent(a, per, stats, ("tcn", "mamba"), rng)
    plt = _style()
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(11, 4.8), dpi=130, sharex=True)
    _delta_panels(a, per, c, fw, bw, fig, a0, a1)


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9893",
                         "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
    return plt


def plot_latent(a, per, stats, models, rng):
    plt = _style()
    eng = {"kick": "kick ±2 frames", "near": "3–10 frames from a kick", "far": "> 10 frames from a kick"}
    fig, axes = plt.subplots(1, len(models), figsize=(5.6 * len(models), 4.6), dpi=130)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        Z, lab = per[m]["Z"], per[m]["lab"]
        for key in ("far", "near", "kick"):
            sel = np.where(lab == key)[0]
            if key != "kick":
                sel = rng.choice(sel, min(len(sel), 900), replace=False)
            ax.scatter(Z[sel, 0], Z[sel, 1], s=9 if key == "kick" else 5, c=PAL[key], alpha=0.85 if key == "kick" else 0.35,
                       linewidths=0, label=eng[key])
        st = stats[m]
        ax.set_title(f"{'TCN' if m == 'tcn' else 'BiMamba'} hidden state, PCA  (AUC of PC1, kick vs far: {st['auc_pc1_kick_vs_far']:.2f})",
                     fontsize=10, color="#0b0b0b", loc="left")
        ax.set_xlabel(f"PC1 ({st['pca_var'][0] * 100:.0f}% of variance)"); ax.set_ylabel(f"PC2 ({st['pca_var'][1] * 100:.0f}%)")
        ax.grid(color="#e8e7e3", linewidth=0.6); ax.set_axisbelow(True)
    axes[-1].legend(frameon=False, loc="upper right", fontsize=9, markerscale=2)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "latent.png")); plt.close(fig)


def _delta_panels(a, per, c, fw, bw, fig, a0, a1):
    plt = _style()
    for k in c.kicks:
        for ax in (a0, a1):
            ax.axvspan(k - 2, k + 2, color="#cde2fb", alpha=0.9, linewidth=0)
    a0.plot(per["tcn"]["prob"][c.name], color="#2a78d6", lw=1.6, label="TCN")
    a0.plot(per["mamba"]["prob"][c.name], color="#eb6834", lw=1.6, label="BiMamba")
    a0.set_ylabel("kick probability"); a0.legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
    a1.plot(fw, color="#1baf7a", lw=1.6, label="Δ forward"); a1.plot(bw, color="#eda100", lw=1.6, label="Δ backward")
    a1.set_ylabel("Mamba Δ (mean)"); a1.set_xlabel(f"frame (val clip {a.clip}; blue bands = labelled kicks ±2)")
    a1.legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
    for ax in (a0, a1):
        ax.grid(color="#e8e7e3", linewidth=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "mamba-delta.png")); plt.close(fig)


if __name__ == "__main__":
    main()
