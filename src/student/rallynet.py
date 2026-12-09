"""The student's shared pieces (the model itself is src/student/rallyphys.py): its inputs from 2D detections (camera
rays, rally_obs) and the transformer block it is built from.

Tokens: per frame, one per player slot, one for the shuttle, one per racket box. Players enter as their keypoint
rays cut by the vertical plane through their feet (a view-independent first guess of the body, in the court
frame); the shuttle and rackets as rays. Blocks alternate attention over time (per token slot) and over the
entities of a frame, so a player can look at the shuttle at contact and the shuttle at both hitters.

featurize: rally_obs arrays -> model inputs; racket_hand: each player's racket hand; fix_head: face joints placed on
the head; constants shared with the model (slots, gravity + drag with terminal velocity 6.4 m/s, racket length).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from court import L, W

P, R, J = 4, 4, 17
G = 9.81
V_TERM = 6.4
K_DRAG = G / V_TERM ** 2
ANKLE_H = 0.12  # m, as players.foot_point (chosen on DroneData dev BD12-14)
GRIP_TO_HEAD = 0.47  # m, hand to racket-head centre (675 mm racket, head 290 mm, grip 80 mm)
SCALE = 5.0  # m, network coordinate unit
CENTRE = np.array([W / 2, L / 2, 0.0], np.float32)


# ------------------------------------------------------------------ features
def _fill_smooth(v, sigma=3.0, max_gap=30):
    from tracks import _fill, _smooth
    return _smooth(_fill(np.arange(len(v)), v, max_gap=max_gap, hold=10), sigma)


def featurize(o):
    """rally_obs arrays -> model inputs (numpy, float32). Body first guess X0: each keypoint ray cut by the vertical
    plane through the player's (smoothed) foot point, facing the camera."""
    C = o["C"].astype(np.float32)
    T = len(C)
    kd, kc = o["kp_dir"], o["kp_conf"]
    root = np.full((T, P, 2), np.nan, np.float32)
    X0 = np.zeros((T, P, J, 3), np.float32)
    view = np.zeros((T, P, 3), np.float32)
    present = np.zeros((T, P), np.float32)
    for p in range(P):
        f = o["foot"][:, p].astype(float)
        if np.isfinite(f[:, 0]).sum() < 5:
            continue
        f = _fill_smooth(f)
        root[:, p] = f
        ok_t = np.isfinite(f[:, 0]) & np.isfinite(C[:, 0])
        present[:, p] = ok_t & (kc[:, p].max(1) > 0)
        n = np.c_[f - C[:, :2], np.zeros(T)]
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        foot3 = np.c_[f, np.zeros(T)]
        num = ((foot3 - C) * n).sum(1)  # (T,)
        d = kd[:, p]  # (T,J,3)
        den = (d * n[:, None]).sum(2)
        lam = num[:, None] / np.where(np.abs(den) < 1e-6, np.nan, den)
        X = C[:, None] + lam[..., None] * d
        rel = X - foot3[:, None]
        rel[kc[:, p] <= 0] = np.nan
        from tracks import _fill
        for j in range(J):  # short gaps: interpolate the joint's offset from the feet
            rel[:, j] = _fill(np.arange(T), rel[:, j], max_gap=30, hold=10)
        X0[:, p] = np.nan_to_num(rel, nan=0.0)
        h = foot3 - C
        view[:, p] = np.nan_to_num(h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-9))
    root = np.nan_to_num(root)
    sd = o["sh_dir"].astype(np.float32)
    dprev = np.zeros_like(sd); dnext = np.zeros_like(sd)
    dprev[1:] = sd[1:] - sd[:-1]; dnext[:-1] = sd[1:] - sd[:-1]
    sh_mot = np.nan_to_num(np.concatenate([dprev, dnext], 1) * 30.0)
    return {"sh_mot": np.clip(sh_mot, -3, 3), "C": np.nan_to_num(C), "cam_ok": np.isfinite(o["C"][:, 0]).astype(np.float32),
            "kp_dir": np.nan_to_num(kd).astype(np.float32), "kp_conf": kc.astype(np.float32),
            "X0": np.clip(X0, -3, 3), "root": root, "view": view, "present": present,
            "sh_dir": np.nan_to_num(o["sh_dir"]).astype(np.float32), "sh_vis": o["sh_vis"].astype(np.float32),
            "rk_dir": np.nan_to_num(o["rk_dir"]).astype(np.float32), "rk_size": o["rk_size"].astype(np.float32),
            "rk_conf": o["rk_conf"].astype(np.float32), "dt": np.float32(1.0 / float(o["fps"]))}


# ------------------------------------------------------------------ model
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.ta = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ea = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, tmask, emask):
        B, T, E, D = x.shape
        h = self.n1(x).permute(0, 2, 1, 3).reshape(B * E, T, D)  # over time, per slot
        km = ~tmask.permute(0, 2, 1).reshape(B * E, T)
        km[km.all(1)] = False  # an empty slot attends to itself (output masked out later)
        a = self.ta(h, h, h, key_padding_mask=km, need_weights=False)[0]
        x = x + a.reshape(B, E, T, D).permute(0, 2, 1, 3)
        h = self.n2(x).reshape(B * T, E, D)  # over entities, per frame
        km = ~emask.reshape(B * T, E)
        km[km.all(1)] = False
        a = self.ea(h, h, h, key_padding_mask=km, need_weights=False)[0]
        x = x + a.reshape(B, T, E, D)
        return x + self.ff(self.n3(x))


def time_enc(T, d, device):
    t = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    k = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(1e4) / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(t * k), torch.cos(t * k)
    return pe


def fix_head(Jt):
    """Face joints (COCO 0-4) are rarely seen from behind and no loss shapes them: place them at head height above
    the neck (nose 0.22 m up, 6 cm forward of the shoulder line; eyes and ears around it). Numpy, (...,17,3)."""
    J = Jt.copy()
    ls, rs = J[..., 5, :], J[..., 6, :]
    neck = 0.5 * (ls + rs)
    side = rs - ls
    side[..., 2] = 0
    side /= np.linalg.norm(side, axis=-1, keepdims=True) + 1e-9
    fwd = np.stack([-side[..., 1], side[..., 0], np.zeros_like(side[..., 0])], -1)  # left->right x up = facing
    up = np.array([0, 0, 1.0])
    head = neck + 0.22 * up
    J[..., 0, :] = head + 0.06 * fwd
    J[..., 1, :] = head + 0.03 * fwd - 0.03 * side + 0.03 * up
    J[..., 2, :] = head + 0.03 * fwd + 0.03 * side + 0.03 * up
    J[..., 3, :] = head - 0.07 * side
    J[..., 4, :] = head + 0.07 * side
    return J


# ------------------------------------------------------------------ geometry
def _angle_px(X, C, d):
    v = F.normalize(X - C, dim=-1)
    return (v - d).norm(dim=-1) * 1000.0  # ~ px at f = 1000


def racket_hand(joints, f, return_vote=False):
    """One racket hand per player slot for the whole rally (numpy): 0 = left wrist, 1 = right. Each frame votes for
    the wrist whose camera ray passes closest to a detected racket box (within ~0.1 rad); without racket votes, the
    wrist held further from the hips. -> (P,) int"""
    C = f["C"][:, None]
    lw, rw = joints[..., 9, :], joints[..., 10, :]
    mid = 0.5 * (joints[..., 11, :] + joints[..., 12, :])
    pres = f["present"] > 0
    rk = f["rk_dir"] * (f["rk_conf"] > 0)[..., None]  # (T,R,3), zero = no box

    def gap(w):  # (T,P) angle (rad) from the wrist's ray to the nearest racket ray
        d = w - C
        d = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9)
        a = np.linalg.norm(d[:, :, None] - rk[:, None], axis=-1)
        a[np.broadcast_to((f["rk_conf"] <= 0)[:, None], a.shape)] = np.inf
        return a.min(-1)
    gl, gr = gap(lw), gap(rw)
    near = pres & (np.fmin(gl, gr) < 0.1)
    reach = np.linalg.norm(rw - mid, axis=-1) - np.linalg.norm(lw - mid, axis=-1)
    hand = np.ones(joints.shape[1], int)
    vote = np.full(joints.shape[1], 0.5, np.float32)  # share of racket votes for the right hand (0.5: none)
    for q in range(joints.shape[1]):
        v = near[:, q]
        if v.sum() >= 5:
            vote[q] = (gr[v, q] < gl[v, q]).mean()
            hand[q] = int(vote[q] >= 0.5)
        elif np.isfinite(reach[pres[:, q], q]).any():
            hand[q] = int(np.nanmedian(reach[pres[:, q], q]) >= 0)
    return (hand, vote) if return_vote else hand
