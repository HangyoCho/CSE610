# CSE610 · BiMamba as the temporal model for kick detection (`HangyoCho/mamba`)

This branch adds a **bidirectional Mamba** temporal head to `HangyoCho/gt-tracks` (ground-truth tracks, kick detection and the pitch-coordinate offside rule). The rest of the code and the data setup are the same as on gt-tracks.

- **`BiMamba` in `offside/tcn.py`:** two Mamba blocks running forward and two running backward in time, concatenated into an acausal head. It uses the same 52-d frame features, the same ±2 targets and the same ball-noise training as the TCN and the BiGRU.
- **Pure-PyTorch selective scan, no custom CUDA kernels:**
  - It uses a log-space cumulative sum inside short chunks of length 4.
  - The per-step log decay is clamped at −20 (exp(−20) ≈ 2e-9, effectively a state reset). Without the clamp, float32 overflowed and F1 dropped to 0.
  - The largest difference from a sequential scan is 5.7e-6.

![demo](docs/demo.gif)

*BiMamba kick detector on ground-truth tracks, val clip 1320–1350 (first 6 s):*
- *This clip is in the held-out block of cross-validation fold 4, so the model never trained on it.*
- *It found all 5 kicks of the 20 s segment within ±2 frames of the labels.*

## Results: 5-fold blocked cross-validation in time (51 train+val clips)

| Model | F1@±1 | F1@±2 | F1@±5 |
|---|---|---|---|
| Rule K1 | 0.576 | 0.693 ± 0.039 | 0.767 |
| TCN | 0.736 | 0.851 ± 0.043 | 0.894 |
| TCN + offset head | 0.756 | 0.843 ± 0.058 | 0.887 |
| BiGRU + offset head | 0.736 | 0.823 ± 0.044 | 0.874 |
| **BiMamba + offset head** | **0.757** | **0.839 ± 0.046** | **0.898** |
| Transformer + offset head | 0.449 | 0.544 ± 0.054 | 0.597 |

- **Per fold:** BiMamba F1@±2 is 0.824, 0.927, 0.802, 0.803 and 0.837.
- **Against the TCN:** within the error of the TCN, slightly higher at ±1 and ±5.
- **Interpretation:** on 30 s clips (900 frames), the dilated TCN's 127-frame receptive field is already enough, so Mamba's advantage on long sequences does not show here.

## On learned tracks (YOLO11s + ByteTrack), val

Same setup as the TCN on the `HangyoCho/yolo-bytetrack` branch: trained on learned tracks, 3 seeds, scored with the pitch-coordinate offside rule.

| Kick detector | Kick F1@±2 (seed mean) | ④ Offside player F1 (seed mean) | ④ Seed ensemble |
|---|---|---|---|
| TCN | 0.842 ± 0.011 | 0.810 | **0.882** |
| BiMamba | 0.815 ± 0.006 | 0.674 | 0.600 |
| BiMamba + offset head | **0.849 ± 0.009** | 0.711 | 0.533 |

- **Kick timing:** Mamba with the offset head is on par with the TCN.
- **Offside:** it is clearly worse, because its detected kick frames are less precise at ±0–1 frames and offside decisions are sensitive to that.
- **Ensembles:** the seed ensembles average probabilities without the offsets, which hurts Mamba further.
- **But the val sample is small:** it has only 16 labelled offside players, so these val differences are not reliable on their own.
- **Cross-validation (5 folds, ground-truth tracks, predicted kicks, all 82 offside players of train+val):** BiMamba + offset reaches offside F1 0.747 against 0.711 for the TCN, +0.036 [95% −0.030, +0.110]. The TCN with an offset head reaches 0.760.
- **Conclusion:** BiMamba is neither better nor worse than the TCN; the offset head is what helps. Logs are in `results/learned_tracks/`.

## Inside the networks: latent space and Mamba's selection step

Hidden states of the two kick detectors trained on learned tracks were taken with forward hooks on all 8,100 val frames, reduced to 2-D with PCA, and coloured by the distance to the nearest labelled kick.

![latent space](docs/latent.png)

- **TCN:** its first principal component *is* "kick-ness". It separates kick frames (±2) from frames more than 10 frames away with AUC 0.994. Frames just before and after a kick trace an arc into the kick cluster.
- **BiMamba:** it spreads the same information over more directions (PC1 AUC 0.832).

Mamba's input-dependent step size Δ_t = softplus(dt_proj(x_t)) decides how much the current frame overwrites the state. If Mamba had learned kicks as events, Δ should spike at them:

![Mamba delta](docs/mamba-delta.png)

- **It does not.** The channel-mean Δ moves by only ±4% at kicks, and the four blocks disagree (AUC 0.40, 0.53, 0.66, 0.17; see `results/learned_tracks/latent_stats.json`).
- **The one consistent effect is small:** the second backward block slightly *lowers* Δ near kicks, i.e. it holds its state there. This repeats on ground-truth tracks with the cross-validation fold-4 models (AUC 0.106), so it is a real but weak pattern (about 4% in magnitude).

### Does Mamba have an edge here?

Not that we could measure:
- **Accuracy:** it is within the error of the TCN, both for kick detection and, under cross-validation, for offside.
- **Interpretability:** its selection step does not single out kicks.
- **Where it could still matter:** its general strengths are compute linear in sequence length and streaming inference with a fixed-size state. These would count for full 90-minute matches or real-time use, not for 30 s clips.

## Running

```bash
python -m offside.tcn --arch mamba --offset --r 2 --ball_jitter 6 --drop_ball 0.5 --fold 0 --name cv_mamba_off   # folds 0..4
python -m offside.tcn --arch mamba --offset --r 2 --ball_jitter 6 --drop_ball 0.5 --seeds 0 1 2 --name ckpt_mamba
```

To reproduce the latent analysis on ground-truth tracks (the figures above used learned tracks from the yolo-bytetrack branch):

```bash
python -m offside.latent_viz figs_latent --gt --tcn runs/cv_tcn_off_fold4/model_seed0.pt --mamba runs/cv_mamba_off_fold4/model_seed0.pt
```

One fold takes about a minute on a GPU and tens of minutes on a CPU. Results are in `results/runs/cv_mamba_off_fold*.json`.
