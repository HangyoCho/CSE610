# CSE610 · BiMamba as the temporal model for kick detection (`HangyoCho/mamba`)

This branch adds a **bidirectional Mamba** temporal head to `HangyoCho/gt-tracks` (ground-truth tracks, kick detection and the pitch-coordinate offside rule). The rest of the code and the data setup are the same as on gt-tracks.

- **`BiMamba` in `offside/tcn.py`:** two Mamba blocks running forward and two running backward in time, concatenated into an acausal head. It uses the same 52-d frame features, the same ±2 targets and the same ball-noise training as the TCN and the BiGRU.
- **Pure-PyTorch selective scan, no custom CUDA kernels:**
  - It uses a log-space cumulative sum inside short chunks of length 4.
  - The per-step log decay is clamped at −20 (exp(−20) ≈ 2e-9, effectively a state reset). Without the clamp, float32 overflowed and F1 dropped to 0.
  - The largest difference from a sequential scan is 5.7e-6.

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

## Running

```bash
python -m offside.tcn --arch mamba --offset --r 2 --ball_jitter 6 --drop_ball 0.5 --fold 0 --name cv_mamba_off   # folds 0..4
python -m offside.tcn --arch mamba --offset --r 2 --ball_jitter 6 --drop_ball 0.5 --seeds 0 1 2 --name ckpt_mamba
```

One fold takes about a minute on a GPU and tens of minutes on a CPU. Results are in `results/runs/cv_mamba_off_fold*.json`.
