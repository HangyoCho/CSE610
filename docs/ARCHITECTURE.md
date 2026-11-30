# v2 architecture in detail

v2 takes only the drone video. For each kick, it outputs the kick frame and the attacking players beyond the offside line at that frame. Two parts are learned:
- a YOLO11s detector
- a temporal convolutional kick detector

Everything else is geometry, classical tracking, or a fixed rule.

```mermaid
flowchart LR
  subgraph S1["1 · Detection and tracking (every frame)"]
    V["4K drone video<br/>3840×2160, 29.97 fps"] --> T["6 tiles<br/>1280×1280, native pixels"]
    T --> Y["YOLO11s<br/>team0 / team1 / ball"]
    Y --> N["Merge tiles<br/>NMS per group, IoU 0.5"]
    N --> B["ByteTrack for players<br/>ball gate 120 px"]
    B --> TV["Team vote<br/>per tracklet"]
  end
  subgraph S2["2 · Kick timing"]
    F["52 features<br/>per frame"] --> C["TCN + offset head<br/>×5 seeds"]
    C --> P["Mean probability<br/>peaks ≥ 0.575, ≥ 5 frames apart"]
  end
  subgraph S3["3 · Offside decision"]
    H["Pitch homography H(t)<br/>white lines, every 10 frames"] --> R["Pitch-coordinate rule<br/>second-last defender"]
    R --> OUT["Offside players<br/>per kick"]
  end
  TV --> F
  TV -- "boxes at the kick frame" --> R
  P -- "kick frame t" --> R
  V -- "white lines only" --> H
```

Numbers below are val (9 clips) unless stated. The 9 test clips are sealed and were not used anywhere, including detector training.

## Data and splits

TeamTrack soccer_top: 60 clips of 30 s, all from the same half of one match. Each clip has:
- 4K drone video
- the dataset's ground-truth boxes: 22 players with team 0/1 and number 0–10 (goalkeepers included), and the ball

Kick frames and the offside players at each kick were labelled by the team. The split comes from each label file.

| Split | Clips | Kicks | Kicks with offside players | Offside players | Used for |
|---|---|---|---|---|---|
| train | 42 | 314 | 59 | 66 | detector training, kick-detector training |
| val | 9 | 68 | 12 | 16 | detector checkpoint, kick-detector epoch and threshold, reported numbers |
| test | 9 | 57 | 14 | 20 | sealed |

Labelling rule (team agreement):
- The kick frame is the first frame after the ball leaves the foot.
- Every player of the kicking team ahead of the defending team's second-last player at that frame is clicked.
- The exceptions of Law 11 (own half, behind the ball, set pieces) are ignored, so the labels describe position only. The v2 rule follows the same definition.
- Team 0 defends the left goal in every clip.

## 1. Detector: YOLO11s, 3 classes

### Training data

The detector is trained on the **ground-truth boxes that ship with TeamTrack**. Our kick and offside labels are not used, and no boxes were drawn by hand. Only train and val clips are used.

| | |
|---|---|
| Video | TeamTrack soccer_top 4K drone video, first 900 frames of each clip |
| Box labels | TeamTrack ground-truth CSV boxes (22 players + ball). The dataset boxes are interpolated between keyframes taken every 1–50 frames |
| Training frames | every 20th frame of the 42 train clips (45 per clip, 1,890 frames) |
| Validation frames | every 30th frame of the 9 val clips (30 per clip, 270 frames) |
| Tiles | 6 per frame → **11,340 train tiles, 1,620 val tiles** (JPEG quality 92) |
| Box-in-tile rule | a box is kept in a tile if at least half of its area is inside, then clipped to the tile. Boxes of width or height ≤ 1 px and empty boxes are skipped |
| Classes, stage 1 | player, ball |
| Classes, stage 2 (used in v2) | team-0 player, team-1 player, ball. Same images; labels recomputed from the CSV team. Shirt colours do not change within the match, so the detector can learn team identity |
| Train instances | team0 27,536 · team1 28,411 · ball 2,279 |
| Val instances | team0 3,978 · team1 3,982 · ball 315 |

Tiles are cut at x = 0, 1280, 2560 and y = 0, 880. There is no horizontal overlap and a 400 px vertical overlap band. Nothing is downscaled, so players (~36 px) and the ball (~14 px) keep their native size. Referees and people outside the pitch have no ground-truth box and are learned as background.

<p align="center"><img src="tile-layout.jpg" width="49%" alt="The six tiles drawn over a full 4K frame, with the vertical overlap band shaded"> <img src="tile-example.jpg" width="40%" alt="One training tile with team0, team1 and ball labels and a zoomed inset of the ball"></p>

*Left: tile layout over a 4K frame (overlap band shaded). Right: one training tile with its 3-class labels (white team0, black team1, yellow ball; bottom right is a 4× zoom of the ball).*

### Training (Ultralytics)

| Setting | Stage 1: 2 classes | Stage 2: 3 classes (v2) |
|---|---|---|
| Initial weights | COCO-pretrained YOLO11s | best stage-1 checkpoint |
| Model | 181 layers, 9.43 M parameters, 21.7 GFLOPs at 640 | same |
| Image size · batch | 1280 · 12 | same |
| Epochs | 30 (patience 10, ran all 30) | 20 |
| lr0 | 0.01 | 0.005 |
| Geometric augmentation | horizontal and vertical flips 0.5 (both valid from above), mosaic 1.0 (off for the last 5 epochs), scale ±25%, translate 10%, no rotation | same |
| Colour augmentation | hue 0 (hue shifts would change the team colours), saturation and value ±30% | same |
| Wall time | ~88 min | ~68 min |
| Val mAP50 / mAP50-95 | 0.779 / 0.311 | 0.772 / 0.293 |

Per-class val AP of the checkpoint used:

| Model | Class | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| stage 1 | player | 7,960 | 0.769 | 0.754 | 0.744 | 0.250 |
| stage 1 | ball | 315 | 0.885 | 0.825 | 0.814 | 0.372 |
| stage 2 | team0 | 3,978 | 0.769 | 0.793 | 0.730 | 0.242 |
| stage 2 | team1 | 3,982 | 0.774 | 0.801 | 0.762 | 0.262 |
| stage 2 | ball | 315 | 0.913 | 0.844 | 0.824 | 0.375 |

**Why mAP50-95 is low:** the objects are tiny, so 1–2 px of error fails the high IoU thresholds, and the interpolated ground truth adds its own error. The later stages only need box centres and teams. At a 30 px centre threshold, player recall is 0.972 and precision 0.980 (see tracking below).

### Inference

- **Detection:** the 6 tiles of a frame go through YOLO as one batch (image size 1280, confidence ≥ 0.1, per-tile NMS IoU 0.5, fp16).
- **Merging tiles:** boxes are shifted back to 4K coordinates, and duplicates from the overlap band are merged by NMS (IoU 0.5).
- **Groups for merging:** players (team0 and team1 together) and the ball are merged separately. Keeping both teams in one group stops the same player surviving once as each team.

## 2. Tracking

| Part | What it does |
|---|---|
| Players | Ultralytics ByteTrack on all player detections (team ignored). Settings: high threshold 0.25, low threshold 0.1 (a second association pass with low-score detections), new-track threshold 0.25, lost tracks kept 30 frames, match threshold 0.8, score fusion on |
| Ball | Of the ball detections, those within 120 px of the previous ball position are kept, and the most confident one is taken. If none is near, the most confident one overall is taken. Frames with no detection are linearly interpolated and flagged as unseen |
| Team | Per tracklet, the class confidences of its detections are summed per team, and the larger sum wins. No ground truth is used. A tracklet without votes falls back to the half of the image it is in |
| Output per clip | boxes (T, M+1, 4) for M tracklets plus the ball, NaN where absent; team, track id, ball confidence |

Quality on val (players matched one-to-one to ground truth within 30 px, every 10th frame):

| Metric | Value |
|---|---|
| Player recall / precision | 0.972 / 0.980 |
| Team accuracy of matched players (goalkeepers included) | 0.998 |
| Frames with the ball within 20 px of ground truth | 0.885 (median error 1.1 px) |
| Frames with a ball detection | 0.876 (the rest are interpolated) |
| Player boxes per frame | 21.8 (ground truth 22) |
| Tracklets per clip | 143 (89–168), median length 32 frames |

Tracks fragment often, but v2 never needs identities:
- **Kick detector:** it re-selects the players nearest the ball in every frame.
- **Rule:** it looks at a single frame.
- **Team:** the class vote gets it right even on short tracklets.

## 3. Kick detector

### Per-frame features (52)

**Coordinates and normalisation:**
- Positions are 4K pixels (1 px ≈ 2.7 cm when the pitch fills the frame width).
- Every column is standardised with train-clip statistics.

**Learned tracks:**
- Players absent in a frame are never chosen as nearest.
- Velocities and distance changes are zero on the first frame of a tracklet.

| Group | Count | Content |
|---|---|---|
| Ball state | 11 | position x/3840, y/2160 · velocity x, y · speed · acceleration magnitude · 5-frame moving averages of speed and acceleration · cosine between this and the previous velocity (direction change) · ball detected in this frame · frames since the last detection (capped at 30) |
| 5 players nearest the ball | 5 × 7 = 35 | for the 1st–5th nearest: position relative to the ball (dx, dy) · distance · distance change per frame · velocity relative to the ball (x, y) · same team as the nearest player |
| Summary | 6 | distances of the 1st and 2nd nearest · change of the 1st distance · players within 50 px · players within 100 px · speed of the nearest player |

There is no attacking direction and no pitch coordinate in the input, so the meaning of the features survives the x/y mirror augmentation.

### Temporal convolutional network

| Layer | Shape | Parameters |
|---|---|---|
| Input | T × 52 | – |
| 1×1 conv | 52 → 64 | 3,392 |
| 6 residual blocks, dilation 1, 2, 4, 8, 16, 32 | 64 → 64 | 16,512 each, 99,072 total |
| 1×1 conv head | 64 → 2 (kick logit, offset) | 130 |
| **Total** | | **102,594** |

**Residual block:**
- Formula: `y = x + Conv1x1(Dropout_0.2(ReLU(Conv_k3,dilation d(x))))`, with padding d on both sides.
- The network is acausal: a frame sees the ball's motion after the kick.

**Receptive field:**
- It grows to ±1, ±3, ±7, ±15, ±31 and ±63 frames after blocks 1–6.
- So one output frame sees 127 frames (±2.1 s).

### Offset head and targets

The offset head is the displacement head of T-DEED. Each frame regresses the signed number of frames to the nearest kick.

In v2 it is **only an auxiliary training signal**:
- Kick frames are decoded from the probability alone.
- Refining peaks by the offset raised kick F1@±1 (ensemble 0.758 → 0.803) but did not improve offside.

Targets around one kick (Δ = frame − kick frame; "–" = masked out of the loss):

| Δ | −6 | −5 | −4 | −3 | −2 | −1 | 0 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kick target (BCE) | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| offset target (SmoothL1) | – | – | +4 | +3 | +2 | +1 | 0 | −1 | −2 | −3 | −4 | – | – |

Loss = BCE (positive weight 5) + 0.5 × masked-mean SmoothL1 on the offset.

### Training (identical for all 5 seeds)

| Setting | Value |
|---|---|
| Input tracks | learned tracks (the YOLO + ByteTrack output above) for both train and val clips. A detector trained on ground-truth tracks reached only 0.68 kick F1@±2 on learned tracks |
| Windows | random 256-frame windows (8.5 s), 8 per clip per epoch, batch 32 |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4, gradient-norm clip 5, 60 epochs |
| Augmentation | x mirror 0.5 · y mirror 0.5 · player jitter σ 2 px · ball jitter σ ~ U(0, 6) px per clip · with p 0.5, 5–30 frames of ball observations removed and re-interpolated · with p 0.4, all labels shifted by ±1 frame |
| Selection | every 3 epochs, val kick F1@±2; the best epoch's weights and threshold are kept |
| Per seed (0–4) | best epoch 54 / 51 / 51 / 60 / 45; threshold 0.625 / 0.9 / 0.75 / 0.575 / 0.7; val kick F1@±2 0.865 / 0.877 / 0.913 / 0.876 / 0.870 |

### Ensemble and decoding

1. Average the 5 per-frame kick probabilities.
2. Kick frames are the peaks of that mean that reach 0.575 and are at least 5 frames apart.
3. The 0.575 threshold was re-tuned on the ensemble probability (val kick F1@±2). The mean of the member thresholds (0.71) is worse, because the seeds are calibrated differently.

## 4. Pitch homography and the offside rule

### Homography H(t)

The homography is estimated from the painted lines only:
1. **Line mask:** inside the grass, the bright low-saturation pixels form the line mask, on a half-resolution keyframe every 10 frames.
2. **Candidate lines:** probabilistic Hough finds long straight segments. Collinear segments are grouped and refitted by least squares.
3. **Choosing the lines:** every combination of top/bottom touchline, left/right goal line and halfway line is tried. Each combination gives 6 intersections (4 corners + the halfway line on both touchlines) and a homography to a 105 × 68 m pitch. The full pitch model (penalty and goal areas, centre circle) is projected into the image, and the combination whose model lands most on white pixels wins.
4. **Rejecting keyframes:** a keyframe is rejected if the 6-point reprojection error exceeds 0.5 m, if the paint score is below 0.5, or if it is more than 40 px from the median of its 5 neighbouring keyframes.
5. **Between keyframes:** the 6 reference points are interpolated linearly, and the homography is recomputed for every frame. The drone rotates by up to about 5° within a clip.

### Rule (not learned)

1. At kick frame t, map the four corners of every player box, and the interpolated ball, to pitch metres with H(t) (x = 0 at the left goal line).
2. **Kicker:** the player closest to the ball on the pitch. The kicker's team attacks. Team 0 attacks right and team 1 attacks left.
3. **Goal-side extreme:** for each player, the largest x of the four corners in the attacking direction.
4. **Offside line:** sort the opponents by how close they are to their own goal. The goal-side extreme of the second one is the line; the first is usually the goalkeeper.
5. **Output:** attacking players other than the kicker whose goal-side extreme is beyond the line (margin 0 m).
6. **Drawing:** the two ends of the line (on both touchlines) are mapped back with the inverse homography. The line therefore looks slanted in the image but is parallel to the goal line on the pitch.

With ground-truth tracks and ground-truth kicks this rule scores player F1 0.909 on train+val and 0.941 on val. A vertical pixel line scored 0.893 and 0.914. Almost all of the full pipeline's error comes from kick timing and tracking, not from the rule.

## Evaluation

**Kick F1@±k (k = 0, 1, 2):**
- Predictions are visited in descending score order.
- Each is matched one-to-one to the nearest unmatched label within k frames.
- ±2 frames is ±67 ms.

**Offside player F1, full pipeline:**
- **Matched kicks:** a predicted kick matched within ±2 frames to a labelled kick is scored by comparing its predicted player set to the labelled set.
- **Naming players:** predicted players are named by Hungarian matching of box centres to ground-truth boxes in that frame (≤ 30 px).
- **Unmatched predictions:** every player of a predicted kick without a match is a false positive.
- **Missed kicks:** every labelled player of a missed kick is a false negative.

**Cross-validated comparison:**
- **Why:** val has only 16 offside players.
- **Folds:** the 51 train+val clips are split into 5 time-ordered blocks. The held-out predictions of the 5 folds are pooled (82 offside players, ground-truth tracks).
- **Intervals:** 95% intervals come from a 2,000-sample clip-level bootstrap.

## Is v2 better than v1?

| Comparison | v1 (TCN, 3 seeds) | v2 (TCN + offset head, 5 seeds) | Verdict |
|---|---|---|---|
| val kick F1@±1, seed mean | 0.717 | 0.766 | better |
| val kick F1@±2, ensemble | 0.876 | 0.897 | better |
| val offside player F1, ensemble | 0.857 | 0.882 | same or slightly better (1 player of 16) |
| CV offside player F1 (82 players, GT tracks) | 0.711 | 0.760 | +0.049, 95% [−0.004, +0.108]: leaning better, interval touches 0 |
| CV kick F1@±2 | 0.853 | 0.852 | same; the offset head changes ±0–1-frame accuracy, not counts within ±2 |

- **Kick timing:** v2 is clearly better.
- **Offside:** v2 leans better but is not statistically settled with this data.
- **The val numbers are optimistic,** because val selected all of the following:
  - the YOLO checkpoint
  - the kick-detector epochs and thresholds
  - the ensemble threshold
  - v2 itself

  The sealed test split (20 offside players) is the clean estimate.

## Known limitations

- **One match.** All 60 clips come from one half of one match, so the team classes are this match's kits. Another match needs relabelling or fine-tuning.
- **Train tracks are cleaner than val tracks.** The detector was trained on frames of the train clips, so the learned tracks the kick detector trains on are likely cleaner there than on val. Producing train tracks with fold-wise detectors would remove this gap; this was not done.
- **Occluded or airborne ball.** 12.4% of val frames have no ball detection and are interpolated, which can shift kick timing.
- **No re-identification.** Tracklets are not linked into full identities.
