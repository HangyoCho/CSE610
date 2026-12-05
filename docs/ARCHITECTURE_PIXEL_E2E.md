# Pixel-input end-to-end network in detail

The pixel e2e network takes only the drone video. For each kick it outputs the kick frame and the attacking players in offside position at that frame. Everything is one network trained with one loss:
- no detector, no tracker and no rule;
- in the best variant, at inference, no hand-made homography either.

The same write-up in Korean, with the figures and the demo video, is [`pixel-e2e-architecture.html`](pixel-e2e-architecture.html). It uses the same template as the v2 architecture report.

```mermaid
flowchart LR
  subgraph S1["1 · Per frame: features and pitch frame"]
    V["Frame<br/>1280×720 RGB"] --> R["ResNet18<br/>ImageNet, frozen BN"]
    R --> LH["Line head<br/>5 line maps, 320×180"]
    LH --> LS["Weighted TLS lines<br/>→ 6 intersections"]
    LS --> H["DLT homography H<br/>differentiable"]
    H --> PE["Pitch coordinates<br/>Fourier, 26-d"]
  end
  subgraph S2["2 · Per frame: context and heatmaps"]
    TK["920 tokens<br/>40×23 × 256 + pitch enc."] --> TR["Transformer<br/>2 layers, 8 heads"]
    TR --> FP["FPN<br/>stride 32 → 4"]
    FP --> HM["Heatmaps ×4<br/>team0 · team1 · ball · offside"]
  end
  subgraph S3["3 · Per clip: kick timing"]
    FV["Frame vector<br/>323-d"] --> TC["Temporal convs<br/>4 blocks, dil. 1–8"]
    TC --> PK["Kick prob → peaks<br/>thr 0.70, ≥5 frames apart"]
  end
  R -- "c5" --> TK
  PE -- "per token" --> TK
  PE -- "per stride-4 cell" --> HM
  HM -- "context mean + ball-attended feature" --> FV
  PK -- "kick frame t" --> OUT["Offside players<br/>offside peaks > 0.40 at t"]
  HM --> OUT
  WL["White-line homography<br/>(training only: calibration input)"] -.-> H
```

Numbers below are val (9 clips, 16 offside players, seed 0) unless stated. The 9 test clips are sealed and were not used anywhere.

## Data and splits

The data are the same TeamTrack soccer_top clips and the same splits as v2. The 4K clips are decoded once into 1280×720 JPEGs (quality 90; train + val, 9.4 GB). Six CSVs run a few rows past the 900 video frames and are cut at 900.

| Split | Clips · frames | Kicks | Offside players (human) | Used for |
|---|---|---|---|---|
| train | 42 · 37,800 | 314 | 66 | training; heatmap targets, offside teacher, white-line landmarks; choosing the offside threshold |
| val | 9 · 8,100 | 68 | 16 | choosing the kick threshold; reported numbers |
| test | 9 | 57 | 20 | sealed; frames not even decoded |

**Where the targets come from:**
- Player and ball positions are the centres of TeamTrack's ground-truth boxes.
- Landmarks are the six white-line homography points, interpolated between keyframes taken every 10 frames.
- Kicks and human offside labels are the team's labels.

**Offside teacher:**
- Human offside labels exist only at labelled kick frames (66 players in train). They are used at labelled kicks ±1.
- Every other train frame is labelled by v2's pitch-coordinate rule, applied to the ground-truth boxes and the white-line homography. That gives offside targets on 6,868 frames (8,061 player-frames).
- The rule is a training teacher only; at inference the network sees no boxes and no rule.

Frames without a ball annotation (958 of 37,800 in train) are masked out of the ball loss.

## 1. Input and backbone

- **Input:** 1280×720 RGB, ImageNet-normalised. At this size a player is about 12 px and the ball about 5 px (36 px and 14 px in 4K).
- **Backbone:** ImageNet ResNet18, fully fine-tuned at 0.2× the head learning rate.
  - Batch norm is frozen (FrozenBatchNorm): batches are small (2 windows × 32 frames) and come from one match.
- **Outputs:**

  | Feature | Stride | Channels | Size |
  |---|---|---|---|
  | c2 | 4 | 64 | 320×180 |
  | c3 | 8 | 128 | |
  | c4 | 16 | 256 | |
  | c5 | 32 | 512 | 40×23 |

## 2. Pitch frame: from line maps to a homography

v2 finds the white lines with Hough and least squares. The pixel network moves the same recipe inside the network: the lines are painted by the network, and line fitting and DLT are differentiable.

| Step | What it does |
|---|---|
| Line head | c3 → 1×1 conv (128→64), upsampled to stride 4, concatenated with c2 (64). Then two 3×3 convs (64) and a 1×1 conv give 5 line maps (top / bottom touchline, left / right goal line, halfway line) at 320×180. Output bias starts at −3 (p ≈ 0.05). 119,301 parameters |
| Line-map target | Gaussian of the distance to the segments drawn through the six white-line landmarks (σ = 1 cell = 12 px in 4K). BCE weighted by (1 + 9 × target) |
| Line fit | Only cells with p > 0.5 get weight 2·(p − 0.5). Each line is the weighted mean point plus the principal axis of the weighted covariance (total least squares) |
| Intersections | top·left, top·right, bottom·right, bottom·left, halfway·top, halfway·bottom ↔ pitch model (0,0), (105,0), (105,68), (0,68), (52.5,0), (52.5,68) m |
| DLT | 12 equations solved by least squares (1e-6 ridge) for H (H₃₃ = 1), in float32 |
| Landmark loss | L1 in normalised coordinates, applied only to frames whose line maps all have ≥ 20 "line" cells, clipped at 0.2. Landmarks are detached before the DLT |
| Training vs inference | Training feeds the white-line homography as a camera-calibration input, as BEV networks take calibration matrices. Inference can use the network's own landmarks: computed for the whole clip, smoothed with a ±7-frame temporal median, then fed back |
| Pitch encoding | Token centres (stride 32) and heatmap cell centres (stride 4) are mapped through H. Normalised pitch coordinates p = (x/52.5 − 1, y/34 − 1) with sin and cos of 2ᵏπp for k = 0–5 give 26-d. Added to tokens through an MLP (26→256→256) and concatenated to heatmap cells as channels. There is no image-grid position embedding: the network judges "where on the pitch", not "where on the screen" |

**Accuracy of the homography** (val labelled kick frames, against the white-line homography):

| Pitch frame | Landmark error, median (4K px) | Player pitch-x error, mean / 90 % | Landmark motion per frame (4K px) | Offside ③ / ④ |
|---|---|---|---|---|
| White-line CV (calibration input) | – | ~5 cm reprojection (median of per-clip max 4.8 cm) | 0.07 | 0.600 / 0.606 |
| **Own line maps + temporal median** | 1.7 | **4.8 cm / 11.3 cm** | 0.63 | **0.600 / 0.606** |
| Own line maps, no median | 4.1 | 9.7 cm / 19.9 cm | 6.3 | 0.593 / 0.552 |
| (other variant) point landmarks + median | 6.0 | 12.5 cm / 24.8 cm | 0.43 | 0.452 / 0.529 |

**What failed on the way:**
- **Gradients into the landmarks:** letting offside/kick gradients flow through the DLT into the landmarks collapsed the homography (landmark L1 0.04 → 0.22 in two epochs).
- **Soft weights in the line fit:** 57,600 background cells at p ≈ 0.05 outweighed the line cells and pulled every line to the image centre (948 px landmark error).
- **Unclamped landmark loss:** while the line maps were still empty, it spiked to 118 and, through gradient clipping, starved the other losses.

## 3. Context and heatmaps

| Part | Setting |
|---|---|
| Tokens | c5 → 1×1 conv (512→256) gives 920 tokens (40×23), plus the pitch encoding. One token covers 96 px in 4K, about 2.6 m |
| Transformer | 2 encoder layers, d 256, 8 heads, FFN 512, pre-norm, dropout 0.1. It mixes the whole frame: who kicks, where the defensive line is |
| FPN | Tokens back to a 40×23 map → 128 channels. Add c4 and c3 laterals → 3×3 conv at stride 8. Reduce to 64 channels, add c2 → 3×3 conv at stride 4 |
| Heatmap head | [FPN 64 + pitch encoding 26 per cell] → 3×3 conv (64) → 1×1 conv. Outputs 4 maps (team-0 players, team-1 players, ball, offside-position players) at 320×180. Bias starts at −2.19 (p ≈ 0.1) |
| Targets | Gaussian peaks of height 1 at box centres; σ 1.5 cells for players and offside, 1.0 for the ball; 1 cell = 12 px in 4K |
| Loss | CenterNet focal loss (α 2, β 4), each channel divided by max(#peaks, #frames). Most windows have no offside player; dividing by peaks alone blew the offside term up to ~1,700 |

**Perception** (val):

| | Pixel e2e | v2 (YOLO + ByteTrack) |
|---|---|---|
| Player recall / precision (kick frames, 30 px) | 1.000 / 0.990 | 0.972 / 0.980 |
| Team accuracy (kick frames / every 30th frame) | 0.996 / 0.994 | 0.998 |
| Ball within 20 px (all annotated frames): argmax / confidence-gated track | 0.918 / 0.950 | 0.885 |
| Ball within 20 px (labelled kick frames) | 0.676 | – |

## 4. Kick timing: frame vector + temporal convs

- **Frame vector (323-d):** a summary the network builds itself, replacing v2's hand-picked 52 features. It concatenates:
  - the mean context token (256);
  - the stride-4 feature averaged under the softmax of the ball heatmap (64);
  - the ball's soft-argmax position (2);
  - the ball-heatmap maximum (1).
- **Temporal convs:**
  - Linear 323→128, then 4 residual blocks. Each block: k = 3 conv with dilation 1, 2, 4 or 8, GroupNorm(8), GELU, dropout 0.1, 1×1 conv.
  - A final 1×1 conv gives the kick logit per frame.
  - The convs are acausal. Receptive field ±15 frames (±0.5 s), inside 32-frame training windows.
- **Target and loss:** labelled kicks ±2 frames = 1 (as v2); BCE with positive weight 5. There is no offset head.

**Parameters** (best model ③):

| Part | Parameters |
|---|---|
| ResNet18 backbone (stem, layer1–4) | 11,166,912 |
| c5 1×1 (512 → 256) | 131,328 |
| Pitch-encoding MLP (26 → 256 → 256) | 72,704 |
| Context Transformer, 2 layers | 1,054,208 |
| FPN | 279,232 |
| Heatmap head (4 maps) | 52,164 |
| Line head (5 maps) | 119,301 |
| Frame-vector projection (323 → 128) | 41,472 |
| Temporal convs (4 blocks) + kick 1×1 | 264,321 |
| **Used at inference** | **13,181,642** |
| (unused) point-landmark head, image-grid position table | 346,630 |

## Training (best model ③, everything at once)

| Setting | Value |
|---|---|
| Data | train 42 clips: video, ground-truth boxes (heatmaps), white-line landmarks (line maps and calibration input), human kick and offside labels, rule teacher |
| Windows | 32 consecutive frames; 8 per clip per epoch, half containing a labelled kick; batch 2 → 168 steps per epoch |
| Optimiser | AdamW, lr 5e-4 (backbone 1e-4), weight decay 1e-4, OneCycle (5 % warm-up, cosine), gradient-norm clip 5, 30 epochs, bf16 |
| Loss weights | players (team0 + team1) 1 + ball 1 + offside 1 + kick 2 + line maps and landmarks 5 |
| Augmentation | Top/bottom flip 0.5: valid because attack directions are unchanged; landmark order flipped too. Contrast 0.8–1.2 and brightness ±0.08 per window. No hue shift: teams are told apart by shirt colour |
| Memory and time | Gradient checkpointing per 8 frames; about 6 GB GPU memory; about 100 s per epoch within a 20 GB reservation |
| Model selection | Last epoch (30). Kick threshold chosen by val kick F1@±2 (0.70); offside threshold by train player F1 at labelled kick frames (0.40) |

## Inference

1. Run every frame of the clip, 16 at a time, to get heatmaps, frame vectors and landmarks.
2. With the network's own homography: take a ±7-frame temporal median of the clip's landmarks and run again with them.
3. Run the temporal convs over the whole clip. Kick frames are peaks ≥ 0.70, at least 5 frames apart.
4. At each kick frame, find 3×3-NMS peaks of the offside heatmap. Of the top 12, those above 0.40 are the offside players (4K position = cell × 12).
5. Ball for display: keep the top-12 ball peaks per frame and treat frames whose best peak is < 0.3 as unseen. Link the rest by a Viterbi path (0.05 per px of motion, jumps > 400 px forbidden) and interpolate.
   - 87 % of ball misses sit on players and are low-confidence. With this filter, frames whose ball jumps more than 100 px drop from 4.7 % to 0 %.

## Evaluation

- **Kick F1@±k:** as v2. Predictions are matched one-to-one, in score order, to the nearest labelled kick within k frames (k = 0, 1, 2).
- **Offside player F1:** ③ at labelled kick frames, ④ at the network's own kick frames.
  - Predicted positions are named by Hungarian matching to ground-truth centres within 30 px, as for learned tracks.
  - Players at unmatched predicted kicks are FP; labelled players at missed kicks are FN.
- **Perception and geometry:** player recall and precision, team accuracy, ball hit rate, landmark error, player pitch-x error against the white-line homography, landmark motion between frames.

## Compared with v2

| Stage | v2 (modular) | Pixel e2e (one network) |
|---|---|---|
| Input | 6 native-resolution 4K tiles | 1280×720 frames |
| Players and teams | YOLO11s 3-class (9.4 M) + tracklet team vote | team-0 / team-1 heatmap channels |
| Tracking | ByteTrack | none: frames are read independently, only kick frames are decoded |
| Ball | 120 px gate on the previous position | ball heatmap (confidence-gated track for display only) |
| Kick timing | 52 hand-picked features + TCN (±63 frames) × 5 seeds, offset head | learned 323-d frame vector + temporal convs (±15 frames), 1 seed |
| Pitch frame | white-line Hough + least squares (not learned) | line head + differentiable line fit and DLT |
| Offside decision | pitch-coordinate rule (second-last defender) | offside-position heatmap (rule only as a training teacher) |
| Training | YOLO and TCN separately | all parts jointly, one loss |
| val kick F1@0 / ±1 / ±2 | 0.368 / 0.765 / 0.897 | 0.199 / 0.582 / 0.809 |
| val offside ③ / ④ | 0.909 / 0.882 | 0.600 / 0.606 |

- **Perception and pitch geometry reach v2 level.** The pitch frame became CV-grade only once the CV recipe was put inside the network (lines → line fit → intersections → homography). Point landmarks stopped at 25 cm (90 %).
- **The offside decision and the exact kick frame stay below v2.**
  - The decision overfits one half-match: train ③ 0.87 against val 0.60. Offside position is an order statistic (the second-last defender), for which the explicit rule is a far stronger inductive bias.
  - Kick timing suffers when the ≈5 px ball merges with a player's feet.
- **v2 remains the final system.** All variants and the extra experiments (temporal shift, synthetic DFL frames) are in the [README](../README.md) and the [full report](pixel-e2e-report.html).

## Known limitations

- **One seed, 16 val offside players.** Differences of about 0.1 can be chance.
- **One match.** Team channels learned this match's kits, and the offside decision learned this match's scenes.
- **Ball resolution.** A high-resolution ball branch, re-checking candidates on 4K crops, was not tried. Temporal shift did not help.
- **Own homography only at inference.** Training always used the white-line homography as the calibration input. Training with the network's own homography was not tried.
