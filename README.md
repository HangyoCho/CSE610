# CSE610 · Pixel-input end-to-end offside network (`HangyoCho/pixel-e2e`)

This branch adds a single network that takes **only the drone video** and outputs, for each kick, the kick frame and the attacking players in offside position. There is no detector, no tracker, no rule and, in the best variant, no hand-made homography at inference.

It branches from `HangyoCho/v2`, the final modular pipeline (YOLO + ByteTrack + TCN kick detector + pitch-coordinate rule). The v2 code and its write-up ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)) are unchanged here. The pixel network is a comparison experiment; **v2 remains the better system**.

![pixel e2e demo](docs/pixel-e2e-demo.gif)

*Best pixel-input network, val clip 1320–1350, first 6 s. Cyan lines are drawn through the network's own homography (from its own line maps). Green box = player the network flags as offside; white ring = labelled offside player; bottom strip = kick probability. Full 20 s video: [`docs/pixel-e2e-demo-1320.mp4`](docs/pixel-e2e-demo-1320.mp4).*

**Full report** (Korean, with figures, tables, the video and the attention analysis): [`docs/pixel-e2e-report.html`](docs/pixel-e2e-report.html). Download it and open it in a browser; it is one self-contained file.

## Results (val, 9 clips, 16 offside players, seed 0)

Columns:
- **③**: offside player F1 at the labelled kick frames.
- **④**: offside player F1 at the network's own kick frames (the full video-only pipeline).

The offside threshold is chosen on train; the kick threshold on val.

| Model | Kick F1@0 / ±1 / ±2 | Offside ③ | Offside ④ | Train ③ |
|---|---|---|---|---|
| ① Image-grid positions | 0.213 / 0.525 / 0.780 | 0.414 | 0.414 | 0.794 |
| ② Learned point landmarks → homography (+ temporal median) | 0.169 / 0.521 / 0.775 | 0.452 | 0.529 | 0.878 |
| **③ White-line calibration + line-map landmark head** | 0.200 / 0.586 / **0.814** | **0.600** | **0.606** | 0.867 |
| **③ with its own line-map homography (+ temporal median)** | 0.199 / 0.582 / 0.809 | **0.600** | **0.606** | 0.867 |
| ③ with its own homography, no median | 0.186 / 0.586 / 0.814 | 0.593 | 0.552 | 0.868 |
| ④ ③ + DFL synthetic frames 1:1 (20 ep) | 0.238 / 0.583 / 0.742 | 0.533 | 0.258 | 0.803 |
| ⑤ ③ + temporal shift (TSM) | 0.148 / 0.563 / 0.800 | 0.593 | 0.571 | 0.876 |
| ⑥ Synthetic frames only (no real video) | 0.011 / 0.043 / 0.068 | 0.438 | 0.014 | 0.565 |
| ⑦ Synthetic pretraining → fine-tune | 0.185 / 0.437 / 0.755 | **0.645** | 0.424 | 0.830 |
| ⑧ TSM + synthetic pretraining → fine-tune | 0.128 / 0.496 / 0.752 | 0.625 | 0.424 | 0.792 |
| Track-level e2e (DFL-pretrained, seed mean; input = tracks) | 0.267 / 0.724 / 0.874 | 0.825 | 0.733 | – |
| **Modular v2** (seed ensemble) | 0.368 / 0.765 / 0.897 | 0.909 | 0.882 | – |

**What one network learns from pixels (model ③, val):**

| | Pixel e2e | v2 (YOLO + ByteTrack) |
|---|---|---|
| Player recall / precision (kick frames, 30 px) | 1.000 / 0.990 | 0.972 / 0.980 |
| Team accuracy | 0.995 | 0.998 |
| Ball within 20 px (all annotated frames, confidence-gated track) | 0.950 | 0.885 |
| Player pitch-x error of its own homography (mean / 90 %) | 4.8 cm / 11.3 cm | white-line fit, ~5 cm reprojection |
| Landmark motion between frames (4K px): own (+ median) vs white-line | 6.3 → 0.63 | 0.07 |

**Takeaways**
- **Perception and pitch geometry reach v2 level.** One network finds players and teams and builds a CV-grade homography from its own line maps. Swapping the white-line homography for its own leaves offside F1 unchanged.
- **The offside decision does not.** It stops near 0.60 against v2's 0.88. Train ③ is 0.87 against 0.60 on val, so the network overfits one half-match. Kick timing (F1@0 0.20 vs 0.37) suffers when the ball (≈5 px at 1280×720) merges with a player's feet: 81 % of ball misses happen there.
- **Synthetic DFL frames carry offside knowledge.** A model that never saw real video reaches ③ 0.44. Pretraining on them lifts ③ to 0.645 and narrows the train–val gap, but weakens the kick head (④ 0.42), because synthetic windows carry no kick loss.
- **Temporal shift did not help.**

## Architecture (model ③)

```
1280×720 frames ──► ResNet18 (ImageNet, fine-tuned, frozen BN)
                     ├─ stride-32 tokens (40×23) + pitch-coordinate encoding ──► 2-layer Transformer (global context)
                     ├─ FPN to stride 4 (320×180) + pitch-coordinate encoding per cell
                     │      └─► heatmaps: team-0 players · team-1 players · ball · offside-position players
                     └─ line head (stride 4): touchlines, goal lines, halfway line
                            └─► weighted total-least-squares lines → 6 intersections → DLT homography
frame vector = [mean context token, ball-attended feature, soft-argmax ball, ball peak]
     └─► dilated temporal convs ──► kick probability per frame
```

- **Positions in pitch coordinates:**
  - Every context token and every stride-4 cell gets Fourier features of its pitch position (metres), computed through a homography.
  - Model ③ is trained with the white-line homography as a camera-calibration input, as BEV networks take calibration matrices. The line head learns to reproduce that homography.
  - At inference the network can use its own homography: line maps → least squares → DLT, smoothed with a ±7-frame temporal median of the landmarks.
- **Targets:**
  - Kicks: labelled kick frames ±2.
  - Offside heatmap: human labels at labelled kicks ±1, and on every other frame the pitch rule applied to the dataset's ground-truth boxes. This turns 66 labelled players into 8,061 player-frames. The rule is a training teacher only; at inference the network sees pixels only.
  - Players and ball: ground-truth box centres. Line maps: drawn from the white-line landmarks.
- **Losses:** CenterNet focal loss on the heatmaps, BCE (positive weight 5) on kicks, BCE on line maps, and an L1 landmark loss.
  - The landmark L1 is gated to frames whose line maps are filled and clipped at 0.2.
  - Landmarks are detached before the DLT.
- **Training:** 32-frame windows, half of them containing a labelled kick; batch 2; AdamW + OneCycle (lr 5e-4, backbone ×0.2); 30 epochs; about 1.5 min per epoch within a 20 GB GPU budget.
- **Decoding:**
  - Kicks are the peaks of the kick probability.
  - Offside players are the offside-heatmap peaks above the train-chosen threshold at those frames. They are named by Hungarian matching to ground-truth centres within 30 px, as for the learned-track evaluation.
  - For display, the ball is tracked through the heatmap peaks: frames with peak < 0.3 count as unseen, then a Viterbi path is fitted and interpolated.

## Things that failed (kept for the report)

- **Gradients into the landmarks:** letting the offside/kick gradients flow through the DLT into the landmark head collapsed the homography (landmark L1 0.04 → 0.22 in two epochs). Fixed by stop-gradient.
- **Point landmarks:** stride-8 soft-argmax points stopped at 12.5 cm mean error and jittered 3.7 px per frame. Line maps + least squares reached 4.8 cm.
- **Soft weights in the line fit:** 57,600 background cells at p ≈ 0.05 outweighed the line cells (landmark error 948 px). Fixed by giving weight only above p = 0.5.
- **Unclamped landmark loss:** while the line maps were still empty, it spiked to 118 and, through gradient clipping, starved the other losses.
- **Synthetic 1:1 mixing:** no gain (③ 0.53 / ④ 0.26).
- **TSM:** no gain.

## Running

The data setup is the same as the earlier branches (TeamTrack clips under `teamtrack/`, labels under `labels_full/`). The white-line homography keyframes come from `python -m offside.pitch` (v2).

```bash
# frames and targets
python -m offside.pixel_cache --splits train val --workers 4      # 1280x720 JPEGs -> runs/frames720
python -m offside.e2e_pixel prep                                  # heatmap / landmark targets -> runs/pixel_targets.pkl

# best model (③) and its evaluation with its own homography
P="python -m offside.e2e_pixel train --seed 0 --bs 2 --per_clip 8 --workers 4 --eval_every 5"
$P --name pix_calib_s0 --calib --lines --chunk 8 --epochs 30
python -m offside.e2e_pixel evalonly --name pix_calib_s0 --use_own --smooth 7
python -m offside.e2e_pixel_video --run pix_calib_s0 --use_own --smooth 7 --eval_json eval_smooth7_own.json \
    --track_ball --out demo.mp4
python -m offside.e2e_pixel_attn --run pix_calib_s0             # attention statistics and figure

# other variants
$P --name pix_s0 --epochs 30                                      # ① image grid
$P --name pix_geo_s0 --geo --epochs 30                            # ② learned point landmarks
$P --name pix_tsm_s0 --calib --lines --tsm --epochs 30            # ⑤ temporal shift

# synthetic DFL frames (needs the IDSSE/DFL open data)
python -m offside.ext_kick prep --dfl <IDSSE raw dir>             # DFL tracks + kicks -> runs/dfl_seq
python -m offside.e2e_pixel_synth prep                            # empty pitches, player/ball crops, cameras
$P --name pix_synpre_s0 --calib --lines --chunk 8 --synth_only --epochs 20           # ⑥
$P --name pix_synft_s0 --calib --lines --chunk 8 --synth 0.5 --init pix_synpre_s0 --epochs 30   # ⑦
```

## Files added on this branch

| File | Contents |
|---|---|
| `offside/e2e_pixel.py` | The network (image-grid, learned-landmark `--geo`, calibrated `--calib`, line head `--lines`, `--tsm`), targets, training, evaluation (`evalonly`), Viterbi ball tracking |
| `offside/e2e_pixel_synth.py` | Synthetic drone frames from DFL coordinates (empty pitch + real player/ball crops through the white-line homography) |
| `offside/e2e_pixel_video.py` | Demo video (own homography, ball track, flagged players, kick strip) |
| `offside/e2e_pixel_attn.py` | Context-attention statistics by player role and the 4-panel attention figure |
| `offside/pixel_cache.py` | Decodes the 4K clips into 1280×720 JPEGs (train and val only) |
| `offside/ext_kick.py` | DFL (IDSSE) tracking + events → resampled sequences with kick frames (used by the synthetic frames) |
| `results/pixel_e2e/` | Per-run training logs and final evaluations, own-homography evaluations, attention statistics |
| `docs/pixel-e2e-report.html` | Full report (Korean), self-contained |
| `docs/pixel-e2e-demo-1320.mp4`, `docs/pixel-e2e-demo.gif` | Demo of model ③ with its own homography |
| `docs/pixel-e2e-attention.jpg`, `docs/dfl-synthetic-frame.jpg` | Attention figure; one synthetic frame with its targets |

The 9 test clips are still sealed. Every number above is val (or train for the train column).
