# CSE610 · v2: video-only offside with an offset-head kick-detector ensemble (`HangyoCho/v2`)

v2 keeps the full pipeline of `HangyoCho/yolo-bytetrack`:
- 3-class YOLO11s on native-resolution tiles
- ByteTrack
- per-frame pitch homography
- pitch-coordinate offside rule

It replaces the kick detector:
- **v1:** a TCN trained on learned tracks, 3 seeds.
- **v2:** a TCN with an **offset head** (the displacement head of T-DEED, used as an auxiliary training signal), 5 seeds. The probabilities are averaged, and the ensemble threshold is re-tuned on val.

Peaks are still decoded from the probability alone. v2 also adds the evaluation tools used to choose it.

![v2 demo](docs/demo.gif)

*v2 from video only, val clip 1320–1350, first 6 s. It found all 5 kicks of the 20 s segment within ±2 frames of the labels. Full video: [`docs/v2-demo-1320.mp4`](docs/v2-demo-1320.mp4).*

## Architecture

The full write-up, with every setting, is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

**1. Detection.**
- Each 4K frame is cut into 6 native-resolution 1280×1280 tiles.
- YOLO11s (9.4 M parameters) detects team-0 players, team-1 players and the ball.
- Tile overlaps are merged by NMS.

**2. Tracking.**
- ByteTrack links the players.
- The ball is the most confident detection within 120 px of the previous one.
- Each tracklet's team is the confidence-weighted vote of its detections.

**3. Kick timing.**
- Every frame gets 52 features: ball state, the 5 players nearest the ball, and a summary.
- A dilated TCN reads them: 6 residual blocks, 64 channels, ±63-frame receptive field, 102,594 parameters.
- It has two heads, kick probability and offset. The offset head is used for training only.
- 5 seeds are averaged, and kick frames are the peaks at or above 0.575.

**4. Offside.**
- At each kick frame, player boxes are mapped to pitch metres with a homography from the painted lines.
- The kicker is the player nearest the ball. The line is the second-last defender.
- Teammates beyond it are flagged.

**YOLO training data:**
- **Source:** the ground-truth boxes that come with TeamTrack. Our kick and offside labels were not used.
- **Frames:** every 20th frame of the 42 train clips gives 11,340 tiles; every 30th frame of the 9 val clips gives 1,620 tiles. The 9 test clips were not used.
- **Training:** two stages. First player/ball from COCO weights (30 epochs), then team0/team1/ball from those weights (20 epochs). Hue augmentation is off so shirt colours stay intact.
- **Result:** val mAP50 0.772 (team0 0.730, team1 0.762, ball 0.824). On learned tracks, team accuracy is 0.998.

## Why the offset head: cross-validated offside

val has only 16 labelled offside players, too few to rank kick detectors. We therefore pooled the held-out folds of the 5-fold blocked cross-validation:
- **Data:** ground-truth tracks, predicted kicks, the pitch-coordinate rule, and all 82 offside players of train+val.
- **Intervals:** 95% intervals come from a clip-level bootstrap (`results/v2/cv_offside.txt`).

| Kick detector | Kick F1@±2 | Offside player F1 | vs TCN |
|---|---|---|---|
| TCN (v1) | 0.853 | 0.711 [0.606, 0.805] | – |
| **TCN + offset head** | 0.852 | **0.760** [0.674, 0.838] | **+0.049** [−0.004, +0.108] |
| BiMamba + offset head | 0.834 | 0.747 [0.652, 0.833] | +0.036 [−0.030, +0.110] |
| BiGRU + offset head | 0.825 | 0.695 [0.579, 0.800] | −0.017 [−0.074, +0.041] |
| Transformer + offset head | 0.488 | 0.446 [0.336, 0.550] | −0.265 [−0.383, −0.168] |
| TCN + TCN-offset (ensemble) | 0.868 | 0.767 [0.682, 0.844] | +0.056 [+0.013, +0.109] |
| TCN-offset + BiMamba-offset (ensemble) | 0.871 | 0.773 [0.684, 0.854] | +0.062 [+0.003, +0.127] |

- **Kick F1 vs offside F1:** kick F1@±2 barely moves, but offside F1 does. Offside decisions depend on ±0–1-frame accuracy, which the offset head improves.
- **Ensembles of two different detectors:** they are significantly better than the plain TCN on these folds.

## v1 vs v2 on the full pipeline (val, learned tracks)

All thresholds re-tuned on val kick F1@±2 (`results/v2/eval_probs_v2_retune.json`).

| Kick detector | Kick F1@±1 (seed mean / ensemble) | Kick F1@±2 (seed mean / ensemble) | Offside player F1 (ensemble) |
|---|---|---|---|
| v1: TCN, 3 seeds | 0.717 / 0.745 | 0.842 / 0.876 | 0.857 |
| **v2: TCN + offset head, 5 seeds** | **0.766 / 0.765** | **0.883 / 0.897** | **0.882** |
| TCN-offset ×5 + BiMamba-offset ×5 | 0.735 / 0.770 | 0.852 / 0.904 | 0.562 |

- **Kick timing:** v2 is clearly better.
- **Offside:** v2 ties or improves on v1 on val (one player in 16), and improves under cross-validation.
- **Why Mamba is not in v2:** mixing in BiMamba helped on ground-truth tracks but breaks offside on learned tracks. The two detectors' peaks sit about a frame apart, and averaging them moves the peak.

## Tried and dropped

| Idea (source) | Result on val learned tracks |
|---|---|
| Gaussian smoothing of the probability, peak spacing 3/5/8 (lRomul, E2E-Spot, T-DEED evaluation code) | No gain; smoothing σ=1 drops offside F1 0.810 → 0.727 (seed mean) |
| Ball-centred video crops: frozen ImageNet ResNet18 features, PCA-32, appended to the track features (SoccerNet ball action spotting, E2E-Spot) | Kick F1@±2 drops 0.842 → 0.712; at ~14 px the ball covers little of a 96 px crop, so the features mostly see grass |
| Offset-refined peaks at decoding (T-DEED) | Kick F1@±1 up (ensemble 0.758 → 0.803), offside not better |

Fine-tuning the crop CNN together with the temporal model (E2E-Spot style) is the next thing to try for kick timing; it was not done here.

## Running

Same data setup as the gt-tracks branch, and the same tracking commands as the yolo-bytetrack branch. Then:

```bash
TR="--r 2 --ball_jitter 6 --drop_ball 0.5 --tracks runs/tracks_train3 runs/tracks_val3 --tracks_mode learned --offset"
python -m offside.tcn $TR --seeds 0 1 2 --name ckpt_tcn_off
python -m offside.tcn $TR --seeds 3 4 --name ckpt_tcn_off_s34

# full-pipeline scores: kick F1 at ±0/1/2 and video-only offside, per seed and for the ensemble
python -m offside.eval_probs --tracks runs/tracks_val3 --runs runs/ckpt_tcn_off+runs/ckpt_tcn_off_s34 --retune
# demo video with the ensemble (use the re-tuned ensemble threshold printed above)
python -m offside.make_video 1320_1350 60 660 v2.mp4 --run runs/ckpt_tcn_off+runs/ckpt_tcn_off_s34 \
    --tracks runs/tracks_val3 --ensemble --thr <threshold>

# cross-validated offside comparison (needs the --fold 0..4 runs of each detector on ground-truth tracks)
python -m offside.cv_offside --models cv_tcn cv_tcn_off cv_tcn_off+cv_mamba_off
```

## Files added or changed on this branch

| File | Contents |
|---|---|
| `offside/tcn.py` | All temporal heads (TCN, BiGRU, Transformer, BiMamba), learned-track training, optional crop features (`--video`) |
| `offside/eval_probs.py` | Scores saved probabilities on val learned tracks; seeds, pooled ensembles (`A+B`), post-processing grid, offset-refined decoding |
| `offside/cv_offside.py` | Offside F1 at predicted kicks under 5-fold CV with clip-level bootstrap intervals; ensembles |
| `offside/make_video.py` | `--ensemble` and `--thr` for the v2 demo |
| `offside/ball_crops.py`, `offside/video_feats.py` | Ball-centred crops and frozen ResNet18 features (the dropped crop experiment) |
| `results/v2/` | CV comparison, val evaluations (v2, post-processing, crops), training summaries |

The 9 test clips are still sealed. Every number above is val or cross-validation on train+val.
