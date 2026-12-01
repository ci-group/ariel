"""Tail averaging of PPO actor snapshots (numpy only; shared by eval and analysis).

Each snapshot's actor acts on observations normalised with *that snapshot's* running
statistics. Before averaging, every snapshot's first layer is re-expressed exactly in the
final snapshot's normaliser coordinates:

    ((x - m_t) / s_t) W + b  =  u W' + b',   u = (x - m_f) / s_f
    W' = diag(s_f / s_t) W,   b' = b + ((m_f - m_t) / s_t) W

so the averaged actor is used with the final normaliser. Constant inputs (std <= 1e-4,
always normalised to ~0) are left untouched.
"""

import numpy as np

CONST_STD = 1e-4
WINDOWS = {"final": None, "avg25": 0.75, "avg50": 0.5}  # fraction of training where the window starts


def norm_stats(norm):
    return (np.asarray(norm.mean["state"], np.float64), np.asarray(norm.std["state"], np.float64))


def reexpress(policy, norm_t, norm_f):
    m_t, s_t = norm_stats(norm_t)
    m_f, s_f = norm_stats(norm_f)
    const = s_f <= CONST_STD
    ratio = np.where(const, 1.0, s_f / s_t)
    shift = np.where(const, 0.0, (m_f - m_t) / s_t)
    p = {k: {kk: np.asarray(vv, np.float64) for kk, vv in v.items()} for k, v in policy["params"].items()}
    W, b = p["hidden_0"]["kernel"], p["hidden_0"]["bias"]
    p["hidden_0"] = {"kernel": W * ratio[:, None], "bias": b + shift @ W}
    return p


def window_policy(snaps, variant):
    """snaps: list of (step, (normaliser, policy, value)), already truncated to the 200M grid.

    Returns (final normaliser, policy params dict {'params': ...} as float32 numpy)."""
    norm_f = snaps[-1][1][0]
    frac = WINDOWS[variant]
    steps = np.array([s for s, _ in snaps], float)
    idx = [len(snaps) - 1] if frac is None else list(np.flatnonzero(steps >= frac * steps[-1]))
    ps = [reexpress(snaps[i][1][1], snaps[i][1][0], norm_f) for i in idx]
    avg = {k: {kk: np.mean([p[k][kk] for p in ps], axis=0).astype(np.float32) for kk in ps[0][k]}
           for k in ps[0]}
    return norm_f, {"params": avg}, len(idx)
