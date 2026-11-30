# CSE610 · Kick detection and offside from ground-truth tracks (`HangyoCho/gt-tracks`)

Using the **ground-truth tracks** of TeamTrack soccer_top (top-down drone video, 4K, 29.97 fps, 60 clips × 30 s) and our own team labels:

- **Module A** finds the kick (pass or shot) frames from the ball and player trajectories. It covers a rule baseline and temporal models (TCN, BiGRU, Transformer).
- **Module B** finds, at each kick frame, the attacking players beyond the second-last defender. The decision is made in **pitch coordinates**, through an image→pitch homography estimated every frame from the painted lines, so the offside line is parallel to the goal line.

The version that also runs a detector and tracker (YOLO + ByteTrack) lives on the `HangyoCho/yolo-bytetrack` branch. The 9 test clips stay sealed until the team fixes the final setup, so every number below is train/val.

![demo](docs/demo.gif)

*Val clip 1320–1350, first 6 s:*
- *Inputs: ground-truth tracks and the ball-noise TCN.*
- *The strip at the bottom is the kick probability (orange = detected kick, green = labelled kick).*
- *At each detected kick, the offside line parallel to the goal line (magenta) and the attackers beyond it (green boxes) are shown.*
- *Full 20 s video: [`docs/kick-demo-1320.mp4`](docs/kick-demo-1320.mp4).*

## Results

**Kick detection: 5-fold blocked cross-validation in time** (51 train+val clips, mean ± std)

| Model | F1@±1 | F1@±2 | F1@±5 |
|---|---|---|---|
| Rule K1 (tuned on train in every fold) | 0.576 | 0.693 ± 0.039 | 0.767 |
| TCN | 0.736 | **0.851 ± 0.043** | 0.894 |
| TCN + offset head | 0.756 | 0.843 ± 0.058 | 0.887 |
| BiGRU + offset head | 0.736 | 0.823 ± 0.044 | 0.874 |
| Transformer + offset head | 0.449 | 0.544 ± 0.054 | 0.597 |

- **Ball-position noise:** with 4 px of jitter, F1@±2 is 0.145 for the rule, 0.661 for the TCN and 0.831 for a TCN trained with ball noise (`results/robust_eval.json`).
- **Why these kick numbers are an upper bound:** 74% of the ground-truth ball positions are linear interpolations between keyframes, and 95% of the kicks fall within ±2 frames of a bend in that trajectory.

**Offside decision at the labelled kick frames** (player-level F1 against the human labels)

| | Vertical pixel line | Pitch-coordinate line |
|---|---|---|
| train (42 clips) | 0.887 | 0.901 |
| val (9 clips) | 0.914 | **0.941** |
| train+val | 0.893 | 0.909 |

- **The drone is not aligned with the pitch.** Its tilt is −2.2° to +4.5° depending on the clip, and it rotates by up to 4.9° within a clip. All 60 clips are calibrated every 10 frames, with a maximum 6-point reprojection error of 0.073 m.
- **How the lines are chosen:** every combination of candidate touchlines, goal lines and halfway line is scored by how well the projected 105 × 68 m model lands on white paint, including the penalty boxes and the centre circle. Picking the outermost lines instead locks onto banner edges and fences.

![pitch overlay](docs/pitch-overlay.jpg)

**Demo video:** [`docs/kick-demo-1320.mp4`](docs/kick-demo-1320.mp4). It shows val clip 1320–1350 with ground-truth tracks, the ball-noise TCN and the pitch-coordinate offside line.

## Inside the kick detector

Hidden states of the TCN (last block, 64-d) on all 8,100 val frames, reduced to 2-D with PCA and coloured by the distance to the nearest labelled kick. The first principal component alone separates kick frames (±2) from frames more than 10 frames away with AUC 0.994. Frames just before and just after a kick form two arms on either side of the kick cluster.

![latent space](docs/latent.png)

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Place soccer_top from TeamTrack (<https://github.com/AtomScott/TeamTrack>) as below. The videos are only needed for figures, videos and the homography.

```
teamtrack/soccer_top/{train,val,test}/annotations/<clip>.csv
teamtrack/soccer_top/{train,val,test}/videos/<clip>.mp4
```

The team labels are in `labels_full/pass_offside/<split>/<clip>.json`:

- Each kick has its video `frame` and the attackers beyond the offside line at that moment (`offside_players`).
- They are position labels: the Law 11 exceptions (own half, behind the ball, set pieces) are ignored.
- The labelling tool is `tools/pass_offside_labeler.py`.

## Running

```bash
python -m offside.rule_kick                                   # rule K0/K1 (tuned on train -> runs/k1_params.json)
python -m offside.tcn --arch tcn --r 2 --seeds 0 1 2 --name ckpt_tcn_r2
python -m offside.tcn --arch tcn --r 2 --ball_jitter 6 --drop_ball 0.5 --seeds 0 1 2 --name ckpt_tcn_r2_noisy
python -m offside.tcn --arch tcn --r 2 --ball_jitter 6 --drop_ball 0.5 --fold 0 --name cv_tcn   # folds 0..4
python -m offside.rule_cv                                     # the same 5 folds for the rule
python -m offside.robust_eval runs/ckpt_tcn_r2 runs/ckpt_tcn_r2_noisy

mkdir -p runs && cp results/pitch_keyframes.json runs/        # or: python -m offside.pitch runs/pitch_keyframes.json --step 10
python -m offside.rule_offside --pitch                        # pixel vs pitch-coordinate rule (train+val)
python -m offside.rule_offside --kicks runs/ckpt_tcn_r2_noisy --split val --seeds 0 1 2 --pitch_rule
python -m offside.make_video 1320_1350 60 660 demo.mp4 --run runs/ckpt_tcn_r2_noisy
python -m offside.latent_viz figs_latent --gt --tcn runs/ckpt_tcn_r2_noisy/model_seed0.pt   # hidden-state PCA
```

The test split is evaluated only when a script is given `--test`.

## Files

| File | Contents |
|---|---|
| `offside/data.py` | Label and ground-truth track loading, split checks, ball trajectory, attack direction |
| `offside/features.py` | 52-d per-frame features (11 ball + 5 nearest players × 7 + 6 summary), augmentation |
| `offside/metrics.py` | P/R/F1 at frame tolerances ±{0,1,2,5,15}, mAP |
| `offside/rule_kick.py`, `offside/rule_cv.py` | Rule-based kick detector and its cross-validation |
| `offside/tcn.py` | TCN / BiGRU / Transformer heads, ±r targets, offset head, 5-fold CV |
| `offside/robust_eval.py` | Robustness to ball-position noise |
| `offside/pitch.py`, `offside/pitch_figs.py` | Homography from the painted lines, per-frame interpolation, figures |
| `offside/rule_offside.py` | Geometric rule (pixel and pitch coordinates), the ground-truth-track cells of the 2×2 table, kick-timing sensitivity |
| `offside/figures.py`, `offside/make_video.py` | Figures and demo video |
| `offside/latent_viz.py` | Hidden-state PCA of a kick detector (forward hooks), kick-vs-far AUC |
| `results/` | Cross-validation tables, per-run summaries, homography keyframes, rule comparison log |
