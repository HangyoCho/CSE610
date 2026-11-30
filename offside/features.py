"""Per-frame features for kick detection: ball state + the K players nearest the ball.

All positions are 4K pixels (1 px ~ 2.7 cm if the pitch fills the frame width).
Computed from raw arrays so the same code serves augmentation (flips, jitter) at train time.
"""
import numpy as np

from .data import W, H

K = 5
SCALE = 100.0  # px


def _fill_nan(x):
    """Linear interpolation over time for each column of (T, N, D); constant at the ends."""
    x = x.copy()
    t = np.arange(x.shape[0])
    for n in range(x.shape[1]):
        ok = ~np.isnan(x[:, n, 0])
        if ok.all() or not ok.any():
            continue
        for d in range(x.shape[2]):
            x[:, n, d] = np.interp(t, t[ok], x[ok, n, d])
    return x


def _diff(x):
    d = np.zeros_like(x)
    d[1:] = x[1:] - x[:-1]
    return d


def _smooth(x, w=5):
    if w <= 1:
        return x
    k = np.ones(w) / w
    pad = w // 2
    xp = np.pad(x, [(pad, pad)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, xp)


def ball_signals(ball):
    """speed and acceleration magnitude (px/frame, px/frame^2) of an interpolated ball track."""
    v = _diff(ball)
    speed = np.linalg.norm(v, axis=1)
    acc = np.linalg.norm(_diff(v), axis=1)
    return v, speed, acc


def frame_features(ball, seen, players, teams, fill=True):
    """ball (T,2) interpolated, seen (T,) bool, players (T,N,2) centres (may hold NaN), teams (N,) of 0/1.
    fill=True (ground truth): interpolate short gaps. fill=False (learned tracks with many short tracklets):
    absent players never count as nearest and their velocities / distance changes are 0. Returns (T, F) float32."""
    T = ball.shape[0]
    if fill:
        players = _fill_nan(players)
    else:
        return _frame_features_nan(ball, seen, players, teams)
    v, speed, acc = ball_signals(ball)
    prev_v = np.vstack([v[:1], v[:-1]])
    nv = np.linalg.norm(v, axis=1) * np.linalg.norm(prev_v, axis=1)
    cosd = np.where(nv > 1e-6, (v * prev_v).sum(1) / np.maximum(nv, 1e-6), 1.0)
    since = np.zeros(T)
    last = -999
    for t in range(T):
        if seen[t]:
            last = t
        since[t] = min(t - last, 30) / 30.0 if last >= 0 else 1.0

    rel = players - ball[:, None, :]                     # (T,22,2)
    dist = np.linalg.norm(rel, axis=2)                   # (T,22)
    pv = _diff(players)                                  # player velocity
    ddist = _diff(dist)
    order = np.argsort(dist, axis=1)[:, :K]              # nearest K per frame
    ti = np.arange(T)[:, None]
    near_team = teams[order[:, 0]]
    nk = []
    for j in range(K):
        idx = order[:, j]
        nk += [rel[np.arange(T), idx, 0] / SCALE, rel[np.arange(T), idx, 1] / SCALE,
               dist[np.arange(T), idx] / SCALE, ddist[np.arange(T), idx],
               (pv[np.arange(T), idx, 0] - v[:, 0]) / 10, (pv[np.arange(T), idx, 1] - v[:, 1]) / 10,
               (teams[idx] == near_team).astype(float)]
    d_sorted = np.take_along_axis(dist, order, axis=1)
    summary = [d_sorted[:, 0] / SCALE, d_sorted[:, 1] / SCALE, _diff(d_sorted[:, 0]),
               (dist < 50).sum(1) / 5.0, (dist < 100).sum(1) / 5.0,
               np.linalg.norm(pv[ti[:, 0], order[:, 0]], axis=1)]
    ballf = [ball[:, 0] / W, ball[:, 1] / H, v[:, 0] / 10, v[:, 1] / 10, speed / 10, acc / 10,
             _smooth(speed) / 10, _smooth(acc) / 10, cosd, seen.astype(float), since]
    return np.stack(ballf + nk + summary, axis=1).astype(np.float32)


def clip_arrays(clip):
    """Raw arrays of a Clip for frame_features (video frames only)."""
    from .data import ball_track
    T = min(clip.T, 900)
    ball, seen = ball_track(clip)
    players = clip.centers()[:T, :-1]
    teams = np.array([int(e[0]) for e in clip.ents[:-1]])
    return ball[:T], seen[:T], players, teams


def augment(ball, seen, players, rng, jitter=2.0, drop_ball=0.1, ball_jitter=1.0):
    """Random x / y mirror, positional jitter, and dropping a stretch of ball observations."""
    ball, players, seen = ball.copy(), players.copy(), seen.copy()
    if rng.random() < 0.5:
        ball[:, 0] = W - ball[:, 0]; players[..., 0] = W - players[..., 0]
    if rng.random() < 0.5:
        ball[:, 1] = H - ball[:, 1]; players[..., 1] = H - players[..., 1]
    players += rng.normal(0, jitter, players.shape)
    ball += rng.normal(0, rng.uniform(0, ball_jitter) if ball_jitter > 1.0 else ball_jitter, ball.shape)
    if rng.random() < drop_ball:
        T = len(seen); L = rng.integers(5, 30); s = rng.integers(0, T - L)
        seen[s:s + L] = False
        t = np.arange(T)
        for d in range(2):
            ball[:, d] = np.interp(t, t[seen], ball[seen, d])
    return ball, seen, players


def _frame_features_nan(ball, seen, players, teams):
    T, N = players.shape[:2]
    v, speed, acc = ball_signals(ball)
    prev_v = np.vstack([v[:1], v[:-1]])
    nv = np.linalg.norm(v, axis=1) * np.linalg.norm(prev_v, axis=1)
    cosd = np.where(nv > 1e-6, (v * prev_v).sum(1) / np.maximum(nv, 1e-6), 1.0)
    since = np.zeros(T); last = -999
    for t in range(T):
        if seen[t]:
            last = t
        since[t] = min(t - last, 30) / 30.0 if last >= 0 else 1.0
    absent = np.isnan(players[..., 0])
    rel = np.nan_to_num(players - ball[:, None, :])
    dist = np.where(absent, 1e9, np.linalg.norm(rel, axis=2))
    pv = np.nan_to_num(_diff(players)); pv[absent] = 0
    pv[1:][absent[:-1]] = 0                                  # first frame of a tracklet: no velocity
    ddist = _diff(dist); bad = absent.copy(); bad[1:] |= absent[:-1]; ddist[bad] = 0
    order = np.argsort(dist, axis=1)[:, :K]
    ar = np.arange(T)
    near_team = teams[order[:, 0]]
    nk = []
    for j in range(K):
        idx = order[:, j]
        ok = dist[ar, idx] < 1e8
        z = lambda a: np.where(ok, a, 0.0)
        nk += [z(rel[ar, idx, 0] / SCALE), z(rel[ar, idx, 1] / SCALE), z(dist[ar, idx] / SCALE), z(ddist[ar, idx]),
               z((pv[ar, idx, 0] - v[:, 0]) / 10), z((pv[ar, idx, 1] - v[:, 1]) / 10),
               z((teams[idx] == near_team).astype(float))]
    d_sorted = np.take_along_axis(dist, order, axis=1)
    d1 = np.where(d_sorted[:, 0] < 1e8, d_sorted[:, 0], 1000.0); d2 = np.where(d_sorted[:, 1] < 1e8, d_sorted[:, 1], 1000.0)
    summary = [d1 / SCALE, d2 / SCALE, _diff(d1), (dist < 50).sum(1) / 5.0, (dist < 100).sum(1) / 5.0,
               np.linalg.norm(pv[ar, order[:, 0]], axis=1)]
    ballf = [ball[:, 0] / W, ball[:, 1] / H, v[:, 0] / 10, v[:, 1] / 10, speed / 10, acc / 10,
             _smooth(speed) / 10, _smooth(acc) / 10, cosd, seen.astype(float), since]
    return np.stack(ballf + nk + summary, axis=1).astype(np.float32)
