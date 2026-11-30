# CSE610 · Kicks and offside from video only (`HangyoCho/yolo-bytetrack`)

This branch does the same job as `HangyoCho/gt-tracks`, but with **tracks built from the video** instead of the ground-truth tracks.

```
4K frame -> six native-resolution 1280x1280 tiles -> YOLO11s (team0 / team1 / ball, 3 classes) -> merge with NMS
        -> ByteTrack (tracklet team = majority vote of per-frame classes) -> homography from the painted lines (pitch coordinates)
        -> TCN kick detector (trained on learned tracks, 3-seed ensemble) -> pitch-coordinate geometric rule at each kick frame
```

**What is shared and what is added:**
- The ground-truth-track side (cells ① and ②), the kick detector and the rule are the same code as on the gt-tracks branch.
- This branch adds detection, tracking and the learned-track evaluation (cells ③ and ④).

**Evaluation set:** every number below is on the 9 val clips, which the detector never saw in training. The test clips stay sealed.

![demo](docs/demo.gif)

*Full pipeline from video only, val clip 1320–1350, first 6 s:*
- *Boxes, teams and the ball come from the 3-class YOLO11s + ByteTrack.*
- *The kick probability comes from the TCN trained on learned tracks.*
- *The offside line comes from the pitch homography.*
- *Only the green ticks (human labels) use ground truth, for comparison.*
- *Full 20 s video: [`docs/auto-demo-1320.mp4`](docs/auto-demo-1320.mp4).*

## Results (val)

**Quality of the learned tracks** (every 10th frame, 30 px centre matching)

| | 2-class YOLO + reference shirt colour | 3-class YOLO |
|---|---|---|
| Detection mAP50 / mAP50-95 | 0.779 / 0.311 | 0.772 / 0.293 |
| Player recall / precision | 0.949 / 0.976 | 0.972 / 0.980 |
| Team accuracy | 0.901 (fails on goalkeepers) | **0.998** |
| Ball within 20 px of ground truth | 69% | 88.5% (median error 1.1 px) |

The TeamTrack paper reports a fine-tuned mAP50-95 of 0.235 on soccer_top. We attribute the gain to training on native-resolution tiles instead of downscaled 4K frames.

**2×2 decomposition: offside player F1** (pitch-coordinate rule)

| | Ground-truth tracks | Learned tracks (3-class) |
|---|---|---|
| Labelled kick frames | ① 0.941 | ③ 0.909 |
| Predicted kick frames | ② 0.799 | ④ **0.882** |

**What the kick detector is trained on** (evaluated on learned tracks)

| Training input | Kick F1@±2 (seed mean) | Seed ensemble | ④ Offside F1 (ensemble) |
|---|---|---|---|
| Ground-truth tracks | 0.678 | 0.703 | 0.765 |
| Learned tracks | 0.842 ± 0.011 | 0.864 | **0.882** |
| Ground-truth + learned tracks | 0.892 ± 0.021 | 0.896 | 0.727 |

- **The team-colour failure:** with the 2-class detector and colour-cluster team assignment, cell ③ was only 0.232. A single goalkeeper assigned to the wrong team flips the kicking team and the attack direction (`docs/learned-tracks-failure.jpg`). Learning the team as a detector class fixed this.
- **Small sample:** val has only 16 labelled offside players, so 2–3 true positives move F1 by 0.1–0.15. The choice of kick detector should be confirmed on test.
- **No cross-validation on learned tracks:** the learned tracks of the train clips come from frames the detector was trained on, so they are cleaner than the val tracks.

![learned tracks failure (2-class)](docs/learned-tracks-failure.jpg)

## Inside the kick detector

Hidden states of the TCN trained on learned tracks (left) on all 8,100 val frames, reduced to 2-D with PCA and coloured by the distance to the nearest labelled kick. The first principal component alone separates kick frames from frames far from any kick (AUC 0.994). BiMamba (right, from the `HangyoCho/mamba` branch) spreads the same information over more directions.

![latent space](docs/latent.png)

## Running

Data setup and the ground-truth-track commands are the same as on the gt-tracks branch. One GPU is enough: detector training takes 30 epochs, and tracking takes about a minute per clip.

```bash
pip install -r requirements.txt

python -m offside.yolo_data yolo_tiles                         # native-resolution tiles + YOLO labels (player / ball)
python -m offside.yolo_relabel yolo_tiles yolo3                # the same tiles relabelled as team0 / team1 / ball
python -m offside.yolo_train yolo3/data.yaml runs/yolo --model yolo11s.pt --epochs 30

python -m offside.track_pipeline runs/yolo/<exp>/weights/best.pt val   runs/tracks_val3
python -m offside.track_pipeline runs/yolo/<exp>/weights/best.pt train runs/tracks_train3

cp results/pitch_keyframes.json runs/                          # homography keyframes (or: python -m offside.pitch)
python -m offside.tcn --r 2 --ball_jitter 6 --drop_ball 0.5 --seeds 0 1 2 \
    --tracks runs/tracks_train3 runs/tracks_val3 --tracks_mode learned --name ckpt_tcn_r2_learned
python -m offside.eval_learned runs/tracks_val3 val --pitch --kick_runs runs/ckpt_tcn_r2_learned
python -m offside.make_video 1320_1350 60 660 auto.mp4 --run runs/ckpt_tcn_r2_learned --tracks runs/tracks_val3
python -m offside.latent_viz figs_latent --tracks runs/tracks_val3 --tcn runs/ckpt_tcn_r2_learned/model_seed0.pt   # hidden-state PCA
```

With the 2-class detector, first build the reference shirt colours from the train ground truth, then pass them to the evaluation:

```bash
python -m offside.team_ref runs/team_ref.json
python -m offside.eval_learned runs/tracks_val val --team_ref runs/team_ref.json
```

## Files added on this branch

| File | Contents |
|---|---|
| `offside/yolo_data.py`, `offside/yolo_relabel.py`, `offside/yolo_train.py` | 4K → 1280 tile dataset, 3-class labels, ultralytics training |
| `offside/track_pipeline.py` | Tiled inference + per-class NMS, ByteTrack, ball selection (highest score near the previous position), tracklet team vote |
| `offside/team_ref.py` | Reference shirt colours for the 2-class detector (Lab, grass excluded) |
| `offside/eval_learned.py` | Cells ③ and ④: predicted players are matched to ground truth (Hungarian, for scoring only), seed ensembles |
| `offside/diag_learned.py`, `offside/vis_learned.py` | Diagnostics such as kicking-team accuracy, failure-case figure |
| `offside/tcn.py` | `--tracks` (train/evaluate on learned tracks), `--tracks_mode both` |
| `offside/make_video.py` | `--tracks` (full-pipeline demo) |
| `results/learned_tracks/` | val evaluation logs (pixel and pitch rule), summaries of the retrained kick detectors |
| `results/yolo_2class/`, `results/yolo_3class/` | Detector training curves and settings |
