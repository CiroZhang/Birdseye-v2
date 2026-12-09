"""The student network (RallyPhys): one broadcast rally's detections as camera rays in -> 3D players, rackets,
shuttle and hits out. Library module; trained and evaluated by src/student/train.py.

Inputs (featurize, from the rally_obs arrays of src/student/rays.py): per frame the camera centre and unit rays
through each player's 17 keypoints, the shuttle detection and the racket boxes -- never pixels. A player's rays are
cut by the vertical plane through their (smoothed) foot point: a view-independent first-guess body X0 in the court frame.

Tokens: per frame one token per player slot (P=4: X0, keypoint scores, foot point, viewing direction, camera centre,
racket-hand vote), one for the shuttle (camera centre, ray, visibility, motion) and one per racket box (R=4: ray,
size, score), each with a learned kind embedding and a sinusoidal time encoding.

Transformer (Block, depth 6, d 256): each block attends over time within each token slot (track attention), then
over the tokens of one frame (frame attention), so a player can look at the shuttle at contact and the shuttle at
both hitters; then a feed-forward layer.

Heads, decoded to 3D in the court frame:
  player   per frame a pelvis shift, 12 bone directions (corrections to X0's) and face offsets; bone lengths per player
           pooled over the window -> forward kinematics -> 17 COCO joints; a racket direction in each forearm's frame
           and the racket hand (one per player) -> racket grip and head (GRIP_TO_HEAD); a hit logit; with BODY24 the
           24 SMPL joints (TRAM format) as bounded offsets from the network's own skeleton.
  shuttle  per frame a depth along the shuttle ray when seen, else a position (FREE_S: always a free position), and
           a velocity; the contact point (knot) if the frame is a hit.

Training energy (losses): every entity moves under gravity and any other force must come from a contact --
  shuttle  between hits its velocity changes only by gravity and a learned aerodynamic force (Aero); an unexplained
           change is free only where a hit is placed (impulse-sparse dynamics).
  player   bone lengths fixed per player; the pelvis needs support, which exists only while a foot is on the floor;
           joints move with little effort (robust acceleration cost).
  racket   a rigid stick in one hand, held in the forearm's frame.
plus the detections on their rays, hit labels where a dataset has them, the second-view terms (XSIDE, XVIEW,
RACKET_TOP) and the teacher terms (shuttle, TRAM bodies, rackets, hits); weights from env (see the constants below).

Outputs (forward): joints (T,P,17,3), racket_u, hit logit (T,P), shuttle (T,3), joints24 (BODY24), the hit frames
used, and the intermediate terms the losses need.
Also here: racket_hand (each player's racket hand from the racket detections), fix_head (face joints placed on the
head) and the shared constants (slots, gravity + drag with terminal velocity 6.4 m/s, racket length).
"""
import sys
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

from detection.court import L, W


# ---- model, forward pass and losses --------------------------------------------------------------
# skeleton: bone directions predicted per frame, lengths per player (m, for a 1.75 m adult; Winter's proportions)
#  0 hip axis (pelvis->left hip; right = -)   1 l thigh  2 l shin  3 r thigh  4 r shin   5 trunk (pelvis->neck)
#  6 shoulder axis (neck->left shoulder)      7 l upper arm  8 l forearm  9 r upper arm  10 r forearm  11 head
NB = 12
LEN0 = [0.167, 0.43, 0.43, 0.50, 0.227, 0.326, 0.256, 0.22]  # hip half, thigh, shin, trunk, shoulder half, upper, fore, head
BONE_LEN = [0, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 7]  # which length each bone uses (left = right by construction)
# the first-guess direction of each bone from the flat body X0: (from, to) joints, or None
_X0_BONES = [(12, 11), (11, 13), (13, 15), (12, 14), (14, 16), None, (6, 5), (5, 7), (7, 9), (6, 8), (8, 10), None]
_DOWN = [1, 2, 3, 4, 7, 8, 9, 10]
HIT_THR = 0.5
VTEACH = float(os.environ.get("VTEACH", "0"))  # VIMO bone-direction teacher weight (student.train.vimo_teacher)
S3D_W = float(os.environ.get("SHUTTLE3D", "0"))  # two-view 3D shuttle supervision weight (DroneData training matches)
CON3D_W = float(os.environ.get("CONTACT3D", "0"))  # physical contact points: the hitter's racket head is there at a hit
COCO_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]  # COCO left <-> right
XSIDE_W = float(os.environ.get("XSIDE", "0"))  # side camera keypoints + racket boxes (Eq. 11 in both views), relative to the TV terms
XVIEW_W = 0.05  # second fixed camera (CCTV side view): the 3D shuttle on its rays
TCON_W = float(os.environ.get("TCON", "0"))  # the teacher's hits: the student's racket head meets the teacher's shuttle
RTOP_W = float(os.environ.get("RACKET_TOP", "0"))  # second-view rackets: the racket's middle is on a top-drone racket ray
TEACH_W = 10.0  # weight of the two-view teacher's dense 3D (src/teacher/base_teacher.py)
TMOT_W = float(os.environ.get("TMOT", "0"))  # teacher shuttle velocity + acceleration matching
# TRAM-format bodies from the same network (24 SMPL joints), trained on the multi-camera teacher's TRAM bodies
BODY24_W = float(os.environ.get("BODY24", "0"))
# student shuttle as a free 3D position every frame (the TV ray is a loss, not a constraint): detector pixel noise is
# not copied into 3D, so the network can follow a smooth flight through noisy detections
FREE_S = os.environ.get("FREE_S", "0") == "1"
FOOTV_W = float(os.environ.get("FOOTV", "0"))  # teacher-velocity matching of the TRAM body's pelvis, ankles and feet
RKT_W = 100.0  # the teacher's racket direction (multi-camera racket, where a body label exists)
B24_SHAPE = float(os.environ.get("B24_SHAPE", "0"))  # extra weight (x BODY24) on the TRAM body's shape and limb angles
_SMPL_PAR = [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]  # SMPL parent of joint 1..23
_SMPL_KID = list(range(1, 24))
# SMPL joints built on the network's own skeleton: the COCO joint each one starts from (the rest: smpl24)
_SMPL_FROM = {1: 11, 2: 12, 4: 13, 5: 14, 7: 15, 8: 16, 16: 5, 17: 6, 18: 7, 19: 8, 20: 9, 21: 10}
RK_MID = 0.38  # m, hand to the racket box centre (median of the two-drone triangulated rackets, tools/triangulate_rackets.py)


def _unit(v, eps=1e-6):
    return v / (v.norm(dim=-1, keepdim=True) + eps)


class Aero(nn.Module):
    """The shuttle's aerodynamic acceleration a(v), one law shared by every rally: drag along -v with a learned
    coefficient plus learned corrections along -v and up, functions of the speed and the climb angle only (no
    preferred horizontal direction). Starts as quadratic drag with terminal velocity V_TERM."""

    def __init__(self):
        super().__init__()
        self.logk = nn.Parameter(torch.tensor(math.log(K_DRAG)))
        self.mlp = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, v):
        s = v.norm(dim=-1, keepdim=True)
        u = v / (s + 1e-6)
        a = -torch.exp(self.logk) * s * v
        c = self.mlp(torch.cat([s / 30.0, u[..., 2:3]], -1)) * 5.0  # m/s^2
        return a - c[..., :1] * u + c[..., 1:2] * torch.tensor([0, 0, 1.0], device=v.device)


class RallyPhys(nn.Module):
    def __init__(self, d=256, depth=6, heads=8):
        super().__init__()
        self.d = d
        self.p_in = nn.Sequential(nn.Linear(J * 3 + J + 2 + 3 + 3 + 1, d), nn.GELU(), nn.Linear(d, d))
        self.s_in = nn.Sequential(nn.Linear(3 + 3 + 1 + 6, d), nn.GELU(), nn.Linear(d, d))
        self.r_in = nn.Sequential(nn.Linear(3 + 3 + 2, d), nn.GELU(), nn.Linear(d, d))
        self.kind = nn.Parameter(torch.randn(3, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        # per player and frame: pelvis shift (3), bone directions (NB*3), face offsets (4*3), racket dir in each forearm's frame (2*3)
        self.p_out = nn.Linear(d, 3 + NB * 3 + 12 + 6 + 1)
        self.len_out = nn.Linear(d, len(LEN0))  # per player, pooled over time
        self.hand_out = nn.Linear(d, 1)
        # shuttle, per frame: the contact point if this frame is a hit -- depth along the ray (1), offset when unseen (3)
        self.s_out = nn.Linear(d, 4)
        for m in (self.p_out, self.len_out, self.hand_out, self.s_out):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # the shuttle, per frame: depth along the ray (1), position when unseen (3), velocity (3)
        self.f_out = nn.Linear(d, 7)
        nn.init.zeros_(self.f_out.weight); nn.init.zeros_(self.f_out.bias)
        self.aero = Aero()
        if BODY24_W > 0:  # per player and frame: offset of each of the 24 SMPL joints from its skeleton anchor
            self.b_out = nn.Linear(d, 24 * 3)
            nn.init.zeros_(self.b_out.weight); nn.init.zeros_(self.b_out.bias)

    def smpl24(self, xp, joints, pel):
        """TRAM-format body (B,T,P,24,3): each SMPL joint starts at the matching joint of the network's own skeleton
        (spine and neck along pelvis -> neck, collars between neck and shoulders, hands past the wrists), plus a
        learned offset of at most 0.3 m. Limbs, hands and the racket share one skeleton."""
        B, T = joints.shape[:2]
        jt = lambda i: joints[..., i, :]
        neck = 0.5 * (jt(5) + jt(6))
        up = _unit(neck - pel)
        base = [None] * 24
        for s, c in _SMPL_FROM.items():
            base[s] = jt(c)
        base[0] = pel
        for s, a in ((3, 0.25), (6, 0.5), (9, 0.75)):
            base[s] = pel + a * (neck - pel)
        base[10], base[11] = jt(15), jt(16)
        base[12] = neck + 0.08 * up
        base[13], base[14] = 0.5 * (neck + jt(5)), 0.5 * (neck + jt(6))
        base[15] = jt(0)
        base[22] = jt(9) + 0.08 * _unit(jt(9) - jt(7))
        base[23] = jt(10) + 0.08 * _unit(jt(10) - jt(8))
        return torch.stack(base, -2) + 0.3 * torch.tanh(self.b_out(xp).reshape(B, T, P, 24, 3))

    def encode(self, b):
        B, T = b["C"].shape[:2]
        dev = b["C"].device
        Cn = (b["C"] - torch.as_tensor(CENTRE, device=dev)) / SCALE
        pin = torch.cat([b["X0"].flatten(3), b["kp_conf"], b["root"] / SCALE - torch.as_tensor(CENTRE[:2], device=dev) / SCALE,
                         b["view"], Cn[:, :, None].expand(B, T, P, 3), b["hand"][..., None]], -1)
        sin = torch.cat([Cn, b["sh_dir"], b["sh_vis"][..., None], b["sh_mot"]], -1)[:, :, None]
        rin = torch.cat([Cn[:, :, None].expand(B, T, R, 3), b["rk_dir"], b["rk_size"][..., None] * 20, b["rk_conf"][..., None]], -1)
        x = torch.cat([self.p_in(pin) + self.kind[0], self.s_in(sin) + self.kind[1], self.r_in(rin) + self.kind[2]], 2)
        x = x + time_enc(T, self.d, dev)[None, :, None]
        pm = b["present"] > 0
        sm = (b["cam_ok"] > 0)[..., None]
        rm = b["rk_conf"] > 0
        emask = torch.cat([pm, sm, rm], 2)
        tmask = torch.cat([pm | sm, sm, rm | sm], 2)
        for blk in self.blocks:
            x = blk(x, tmask, emask)
        return x

    # -------------------------------------------------------------- players
    def body(self, b, xp):
        B, T = b["C"].shape[:2]
        dev = b["C"].device
        po = self.p_out(xp)  # (B,T,P,.)
        X0, kc = b["X0"], b["kp_conf"]
        up = torch.tensor([0, 0, 1.0], device=dev)
        side = torch.stack([-b["view"][..., 1], b["view"][..., 0], torch.zeros_like(b["view"][..., 0])], -1)
        side = _unit(side)
        seen = kc > 0
        both = lambda a, c: (seen[..., a] & seen[..., c])[..., None]
        hip0 = 0.5 * (X0[..., 11, :] + X0[..., 12, :])
        sho0 = 0.5 * (X0[..., 5, :] + X0[..., 6, :])
        d0 = []
        for i, bc in enumerate(_X0_BONES):
            dflt = -up if i in _DOWN else (side if i in (0, 6) else up)
            dflt = dflt.expand(B, T, P, 3)
            if bc is not None:
                v, ok = X0[..., bc[1], :] - X0[..., bc[0], :], both(*bc)
            elif i == 5:
                v, ok = sho0 - hip0, both(11, 12) & both(5, 6)
            else:
                v, ok = X0[..., 0, :] - sho0, both(5, 6) & seen[..., 0:1]
            ok = ok & (v.norm(dim=-1, keepdim=True) > 0.05)
            d0.append(torch.where(ok, _unit(v), dflt))
        d0 = torch.stack(d0, -2)  # (B,T,P,NB,3)
        D = _unit(d0 + po[..., 3:3 + NB * 3].reshape(B, T, P, NB, 3))
        # one set of bone lengths per player for the window
        pm = b["present"][..., None]
        pooled = (xp * pm).sum(1) / (pm.sum(1) + 1e-6)  # (B,P,d)
        Lp = torch.tensor(LEN0, device=dev) * torch.exp(0.3 * torch.tanh(self.len_out(pooled)))  # (B,P,8)
        Lb = Lp[:, None, :, BONE_LEN, None]  # (B,1,P,NB,1)
        V = D * Lb
        root3 = torch.cat([b["root"], torch.zeros_like(b["root"][..., :1])], -1)
        pel0 = torch.where(both(11, 12), hip0, torch.tensor([0, 0, 0.95], device=dev).expand_as(hip0))
        pel = root3 + pel0 + po[..., :3]
        lhip, rhip = pel + V[..., 0, :], pel - V[..., 0, :]
        lkn, rkn = lhip + V[..., 1, :], rhip + V[..., 3, :]
        lan, ran = lkn + V[..., 2, :], rkn + V[..., 4, :]
        neck = pel + V[..., 5, :]
        lsh, rsh = neck + V[..., 6, :], neck - V[..., 6, :]
        lel, rel = lsh + V[..., 7, :], rsh + V[..., 9, :]
        lwr, rwr = lel + V[..., 8, :], rel + V[..., 10, :]
        nose = neck + V[..., 11, :]
        face = nose[..., None, :] + 0.1 * torch.tanh(po[..., 3 + NB * 3:3 + NB * 3 + 12].reshape(B, T, P, 4, 3))
        joints = torch.stack([nose, face[..., 0, :], face[..., 1, :], face[..., 2, :], face[..., 3, :], lsh, rsh, lel, rel,
                              lwr, rwr, lhip, rhip, lkn, rkn, lan, ran], -2)
        # racket: a rigid stick in one hand, its direction given in that forearm's frame (a: along the forearm,
        # n: elbow-plane normal). Which hand is the network's call, one per player for the window (pi = P(right)).
        us, ws, urs = [], [], []
        for k, (el, wr, sh) in enumerate([(lel, lwr, lsh), (rel, rwr, rsh)]):
            a = _unit(wr - el)
            ref = _unit(sh - el) + 0.3 * D[..., 6, :]
            n = _unit(torch.cross(a, ref, dim=-1))
            c = torch.cross(n, a, dim=-1)
            ul = po[..., -7 + 3 * k:po.shape[-1] - 4 + 3 * k] + torch.tensor([1.0, 0, 0], device=dev)
            us.append(_unit(ul[..., :1] * a + ul[..., 1:2] * n + ul[..., 2:3] * c))
            ws.append(wr)
            # the same racket in a frozen forearm frame: what the racket terms train
            urs.append(_unit(ul[..., :1] * a.detach() + ul[..., 1:2] * n.detach() + ul[..., 2:3] * c.detach()))
        u2, w2 = torch.stack(us, -2), torch.stack(ws, -2)  # (B,T,P,2,3)
        self._u2r = torch.stack(urs, -2)
        pi = torch.sigmoid(self.hand_out(pooled)[..., 0] + 4.0 * (b["hand"][:, 0] - 0.5))  # (B,P)
        return joints, u2, w2, pi, Lp, pel, po[..., -1] - 4.0  # hit logit per player (prior: hits are rare)

    # -------------------------------------------------------------- shuttle
    def knots(self, b, xs, racket):
        """Where the shuttle is at every frame IF that frame is a contact (hit) or a window edge: on the shuttle's
        ray at about the hitter's racket depth when it is seen, else near the racket head. (B,T,3)"""
        so = self.s_out(xs)
        lam = (racket - b["C"]).norm(dim=-1, keepdim=True).clamp(min=1.0) * torch.exp(torch.tanh(so[..., :1]))
        on_ray = b["C"] + lam * b["sh_dir"]
        return torch.where((b["sh_vis"] > 0)[..., None], on_ray, racket + 0.5 * torch.tanh(so[..., 1:4]))

    def forward(self, b, hits=None, has=None):
        """hits: (B,T) bool hit frames (out["hits"]; training: the labels, for the rallies has (B,) marks); otherwise
        the network's own (peaks of its hit probability)."""
        x = self.encode(b)
        joints, u2, w2, pi, Lp, pel, hl = self.body(b, x[:, :, :P])
        right = (pi > 0.5)[:, None, :, None].expand_as(u2[..., 0, :])
        u, wr = torch.where(right, u2[..., 1, :], u2[..., 0, :]), torch.where(right, w2[..., 1, :], w2[..., 0, :])
        head = wr + GRIP_TO_HEAD * u
        pres = b["present"] > 0
        hl = torch.where(pres, hl, torch.full_like(hl, -20.0))
        gate = 1 - torch.prod(1 - torch.sigmoid(hl), -1)  # P(some player hits at t)
        g = gate.detach()
        own = (g > HIT_THR) & (g >= F.max_pool1d(g[:, None], 13, stride=1, padding=6)[:, 0])
        hits = own if hits is None else torch.where(has[:, None], hits > 0, own)
        # the hitter's racket head: the most likely player's (straight-through), body not moved by the shuttle
        soft = torch.softmax(hl, -1)
        resp = (F.one_hot(soft.argmax(-1), P).float() + soft - soft.detach())[..., None]
        racket = ((wr.detach() + GRIP_TO_HEAD * u) * resp).sum(2)
        K = self.knots(b, x[:, :, P], racket)
        # the shuttle is the network's own per-frame state; its dynamics are scored in losses()
        fo = self.f_out(x[:, :, P])
        ctr = torch.as_tensor(CENTRE, device=b["C"].device) + torch.tensor([0, 0, 1.5], device=b["C"].device)
        lam = (ctr - b["C"]).norm(dim=-1, keepdim=True) * torch.exp(torch.tanh(fo[..., :1]))
        half = torch.tensor([4.0, 9.0, 4.0], device=b["C"].device)
        if FREE_S:
            S = ctr + half * torch.tanh(fo[..., 1:4])
        else:
            S = torch.where((b["sh_vis"] > 0)[..., None], b["C"] + lam * b["sh_dir"], ctr + half * torch.tanh(fo[..., 1:4]))
        Vel = 10.0 * fo[..., 4:7]
        gv = torch.tensor([0, 0, -G], device=S.device)
        dtt = b["dt"][:, None, None]
        extra = {"svel": Vel, "dv": (Vel[:, 1:] - Vel[:, :-1]) - (gv + self.aero(Vel[:, :-1])) * dtt,  # unexplained velocity change (m/s)
                 "dx": (S[:, 1:] - S[:, :-1]) - 0.5 * (Vel[:, 1:] + Vel[:, :-1]) * dtt}  # position vs velocity (m)
        if BODY24_W > 0:
            extra["joints24"] = self.smpl24(x[:, :, :P], joints, pel)
        return {**extra, "joints": joints, "racket_u": u, "hit": hl, "shuttle": S, "knot": K, "racket": racket,
                "hits": hits.float(), "gate": gate, "len": Lp, "pel": pel, "head": head, "u2": u2, "w2": w2, "u2r": self._u2r, "pi": pi,
                "hand_p": pi[:, None].expand(-1, S.shape[1], -1)}


def _phuber(x, c):
    return torch.sqrt(x ** 2 + c ** 2) - c


def losses(out, b, w=None):
    w = w or {}
    dev = b["C"].device
    dt = b["dt"][:, None]
    pres = b["present"]
    J3 = out["joints"]
    # ---- E_obs: detections on their rays
    e = _angle_px(J3, b["C"][:, :, None, None], b["kp_dir"])
    cw = b["kp_conf"] * pres[..., None]
    l_rep = (F.huber_loss(e, torch.zeros_like(e), delta=5.0, reduction="none") * cw).sum() / (cw.sum() + 1e-6)
    S = out["shuttle"]
    sv = b["sh_vis"]
    l_srep = (F.huber_loss(_angle_px(S, b["C"], b["sh_dir"]), torch.zeros_like(sv), delta=3.0, reduction="none") * sv).sum() / (sv.sum() + 1e-6)
    # racket: each hand's racket head against the detected boxes, weighted by how likely that hand holds it
    pi2 = torch.stack([1 - out["pi"], out["pi"]], -1)[:, None]  # (B,1,P,2)
    heads2 = out["w2"] + GRIP_TO_HEAD * out["u2"]  # (B,T,P,2,3)
    rw2 = out["w2"].detach()  # the hand the racket terms see: they move the racket, not the arm (the pose terms own it)
    ru2 = out.get("u2r", out["u2"])
    rheads2 = rw2 + GRIP_TO_HEAD * ru2
    def rk_term(C, rk_dir, rk_size, rk_conf, kp_dir, kp_conf, pres_):
        ang = _angle_px(rheads2[..., None, :], C[:, :, None, None, None], rk_dir[:, :, None, None])  # (B,T,P,2,R)
        tol = rk_size[:, :, None, None] * 1000.0
        valid = (rk_conf[:, :, None, None] > 0.25) & (ang < 2 * tol + 30)
        # a box is that hand's only if it is in reach of the detected wrist: otherwise the arm gets dragged onto another
        # player's racket (the head-only test above lets the model move its head to whichever box it likes)
        kw = kp_dir[..., [9, 10], :]  # (B,T,P,2,3)
        reach = (kw[..., None, :] - rk_dir[:, :, None, None]).norm(dim=-1) * 1000.0  # (B,T,P,2,R)
        seen = (kp_conf[..., [9, 10]] > 0.3)[..., None]
        valid = valid & (~seen | (reach < tol + 20))
        best = torch.where(valid, ang, torch.full_like(ang, 1e4)).min(-1).values  # (B,T,P,2)
        has = (best < 1e4).float() * pres_[..., None]
        lr = F.huber_loss(best.clamp(max=500), torch.zeros_like(best), delta=10.0, reduction="none")
        lr = torch.where(has > 0, lr, torch.full_like(lr, 60.0))  # a hand with no box near it scores as a miss
        anyb = (has.sum(-1) > 0).float()
        return ((lr * pi2).sum(-1) * anyb).sum() / (anyb.sum() + 1e-6) * 0.1
    l_rk = rk_term(b["C"], b["rk_dir"], b["rk_size"], b["rk_conf"], b["kp_dir"], b["kp_conf"], pres)
    # side view (CCTV training rallies): the same keypoint and racket terms through the fixed side camera
    l_xrep = l_xrk = torch.zeros((), device=dev)
    if XSIDE_W > 0 and "ks_conf" in b and b["ks_conf"].sum() > 0:
        Cs = b["Ks_C"]
        es = _angle_px(J3, Cs[:, :, None, None], b["ks_dir"])
        cws = b["ks_conf"] * pres[..., None]
        hs = F.huber_loss(es, torch.zeros_like(es), delta=5.0, reduction="none") * cws
        if "ks_flip" in b and b["ks_flip"].sum() > 0:  # top drone: the better of the two left/right labelings
            esf = _angle_px(J3[:, :, :, COCO_FLIP], Cs[:, :, None, None], b["ks_dir"])
            hf = F.huber_loss(esf, torch.zeros_like(esf), delta=5.0, reduction="none") * cws
            use = (b["ks_flip"][:, :, None] > 0) & (hf.sum(-1) < hs.sum(-1))
            hs = torch.where(use[..., None], hf, hs)
        l_xrep = hs.sum() / (cws.sum() + 1e-6)
        ps = pres * (b["ks_conf"].max(-1).values > 0).float()
        l_xrk = rk_term(Cs, b["rs_dir"], b["rs_size"], b["rs_conf"], b["ks_dir"], b["ks_conf"], ps)
    # ---- E_force
    # shuttle: flights are exact between contacts; a contact happens at the hitter's racket head (robust: the racket
    # head is only roughly known), and the shuttle stays above the floor
    ok = b["cam_ok"]
    hk = out["hits"] * ok
    con = (out["knot"] - out["racket"]).norm(dim=-1)
    l_con = (F.huber_loss(con, torch.zeros_like(con), delta=0.3, reduction="none") * hk).sum() / (hk.sum() + 1.0)
    l_sfloor = F.relu(-S[..., 2]).mean()
    # players: the pelvis is held up only while a foot is on the floor (else it falls)
    pel = out["pel"]
    acc = (pel[:, 2:] - 2 * pel[:, 1:-1] + pel[:, :-2]) / dt[:, :, None, None] ** 2
    f = acc - torch.tensor([0, 0, -G], device=dev)  # force per unit mass the body must get from somewhere
    zf = torch.minimum(J3[..., 15, 2], J3[..., 16, 2])[:, 1:-1]
    air = torch.sigmoid((zf - ANKLE_H - 0.08) / 0.03)
    p3 = pres[:, 2:] * pres[:, 1:-1] * pres[:, :-2]
    l_sup = ((_phuber(f.norm(dim=-1), 2.0) * air + 0.02 * _phuber(f.norm(dim=-1), 20.0)) * p3).sum() / (p3.sum() + 1e-6)
    # the floor is solid
    z = J3[..., 2]
    l_floor = ((F.relu(ANKLE_H - z[..., 15:17]).sum(-1) + F.relu(-z).sum(-1)) * pres).sum() / (pres.sum() + 1e-6)
    # effort: joints accelerate little (robust: swings are allowed)
    ja = (J3[:, 2:] - 2 * J3[:, 1:-1] + J3[:, :-2]).norm(dim=-1) / dt[:, :, None, None] ** 2
    l_eff = (_phuber(ja, 5.0) * p3[..., None]).sum() / (p3.sum() * J + 1e-6)
    u = out["u2"]
    ua = (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]).norm(dim=-1) / dt[:, :, None, None] ** 2  # rad/s^2
    l_rks = ((_phuber(ua, 20.0) * pi2).sum(-1) * p3).sum() / (p3.sum() + 1e-6)
    # ---- E_prior: triangulated joints and hit labels where a dataset has them
    zero = torch.zeros((), device=dev)  # terms of the log kept at 0 (pose prior, CCTV two-view contacts, free-fall control)
    l_j3d = torch.zeros((), device=dev)
    if "J3d_mask" in b:
        jm = b["J3d_mask"]
        l_j3d = (F.huber_loss(J3, b["J3d"], delta=0.1, reduction="none").sum(-1) * jm).sum() / (jm.sum() + 1e-6)
    # VIMO teacher (training only): bone directions where VIMO agrees with the keypoints -- depth of each bone
    l_vt = torch.zeros((), device=dev)
    if "Vd_mask" in b:
        P_ = lambda i: J3[..., i, :]
        ends = [(P_(12), P_(11)), (P_(11), P_(13)), (P_(13), P_(15)), (P_(12), P_(14)), (P_(14), P_(16)),
                (0.5 * (P_(11) + P_(12)), 0.5 * (P_(5) + P_(6))), (P_(6), P_(5)), (P_(5), P_(7)), (P_(7), P_(9)),
                (P_(6), P_(8)), (P_(8), P_(10))]
        Dm = torch.stack([_unit(c - a) for a, c in ends], -2)  # (B,T,P,11,3)
        vm = b["Vd_mask"] * pres[..., None]
        l_vt = ((1 - (Dm * b["Vd"]).sum(-1)) * vm).sum() / (vm.sum() + 1e-6)
    # two-view 3D shuttle where a training rally has it (DroneData training matches): the flights chained through the
    # network's contact points must follow it -- this is what teaches the contacts their depth
    l_s3d = torch.zeros((), device=dev)
    if S3D_W > 0 and "S3d_mask" in b:
        rows = torch.where(b["S3d_mask"].sum(1) > 10)[0]
        if len(rows):
            Sa = out["shuttle"][rows]
            m3 = b["S3d_mask"][rows]
            l_s3d = (F.huber_loss(Sa, b["S3d"][rows], delta=0.3, reduction="none").sum(-1) * m3).sum() / (m3.sum() + 1e-6)
    # physical contacts (DroneData training matches): at a labelled hit the nearest player's racket head (racket hand
    # by the network's hand belief) is at the contact point recovered from the two-view shuttle's flight after it
    l_c3d = torch.zeros((), device=dev)
    if CON3D_W > 0 and "Con3d_mask" in b and b["Con3d_mask"].sum() > 0:
        hd = (heads2 * pi2[..., None]).sum(-2)  # (B,T,P,3)
        dd = (hd - b["Con3d"][:, :, None]).norm(dim=-1)
        dd = torch.where(pres > 0, dd, torch.full_like(dd, 1e3)).min(-1).values  # (B,T)
        cm = b["Con3d_mask"]
        l_c3d = (F.huber_loss(dd.clamp(max=5.0), torch.zeros_like(dd), delta=0.3, reduction="none") * cm).sum() / (cm.sum() + 1e-6)
    # teacher contacts (CCTV training rallies): at each of the multi-camera teacher's hits the hitter's racket head (by the
    # network's hand belief; the hit may pull the arm) is at the teacher's shuttle, within +-1 frame of the teacher's timing
    l_tcon = torch.zeros((), device=dev)
    if TCON_W > 0 and "Tch_mask" in b and b["Tch_mask"].sum() > 0:
        hd = (heads2 * pi2[..., None]).sum(-2)  # (B,T,P,3)
        dd = (hd - b["Tch"][:, :, None]).norm(dim=-1)
        dd = torch.where(pres > 0, dd, torch.full_like(dd, 1e3)).min(-1).values.clamp(max=5.0)  # (B,T)
        dd = -F.max_pool1d(-dd[:, None], 3, stride=1, padding=1)[:, 0]
        cm = b["hit_any"] * b["Tch_mask"] * (b["hit_any_m"] if "hit_any_m" in b else 1.0)
        l_tcon = (F.huber_loss(dd, torch.zeros_like(dd), delta=0.3, reduction="none") * cm).sum() / (cm.sum() + 1e-6)
    # second fixed camera (CCTV rallies, unlabelled): the shuttle the network builds from the TV view alone must also lie
    # on the side camera's rays through its own detections -- the other view is the label, every frame it saw the shuttle
    l_xv = torch.zeros((), device=dev)
    if XVIEW_W > 0 and "Xs_vis" in b and b["Xs_vis"].sum() > 0:
        xv = b["Xs_vis"]
        l_xv = (F.huber_loss(_angle_px(S, b["Xs_C"], b["Xs_dir"]), torch.zeros_like(xv), delta=3.0, reduction="none") * xv).sum() / (xv.sum() + 1e-6)
    # second view (DroneData training matches): the top drone's racket boxes. The middle of each hand's racket must lie
    # on a top-view ray through a box centre that passes within reach of that hand -- the back view alone cannot tell
    # a racket held up from one pointing away, the top view can
    l_rtop = torch.zeros((), device=dev)
    if RTOP_W > 0 and "Tk_m" in b and b["Tk_m"].sum() > 0:
        Ct, Dt, tm = b["Tk_C"][:, :, None, None, None], b["Tk_dir"][:, :, None, None], b["Tk_m"][:, :, None, None] > 0

        def rdist(X):  # (B,T,P,2,3) -> distance to each top ray (B,T,P,2,RT)
            v = X[..., None, :] - Ct
            return (v - (v * Dt).sum(-1, keepdim=True) * Dt).norm(dim=-1)
        near = tm & (rdist(rw2) < 0.45)
        dm = torch.where(near, rdist(rw2 + RK_MID * ru2), torch.full_like(near, 1e3, dtype=heads2.dtype)).min(-1).values
        has = near.any(-1) & (pres[..., None] > 0)  # (B,T,P,2)
        wt = pi2.expand_as(dm) * has
        l_rtop = (F.huber_loss(dm.clamp(max=2.0), torch.zeros_like(dm), delta=0.1, reduction="none") * wt).sum() / (wt.sum() + 1e-6)
    # shuttle: impulse-sparse dynamics -- between hits the shuttle's velocity changes only by gravity + the learned
    # aerodynamic force; an unexplained change is free only where the network itself says a hit happens, and hits
    # are rare (on rallies without hit labels the gate pays for itself)
    l_tch = l_tmot = torch.zeros((), device=dev)
    okp = b["cam_ok"][:, 1:] * b["cam_ok"][:, :-1]
    gp = torch.maximum(out["gate"][:, 1:], out["gate"][:, :-1])
    l_dyn = (_phuber(out["dv"].norm(dim=-1), 0.3) * (1 - gp) * okp).sum() / (okp.sum() + 1e-6)
    l_kin = (_phuber(out["dx"].norm(dim=-1), 0.02) * (1 - 0.9 * gp) * okp).sum() / (okp.sum() + 1e-6)
    unl = (1 - torch.maximum(b["hit_has"], b["hit_any_has"]))[:, None] * b["cam_ok"]
    l_sp = (out["gate"] * unl).sum() / (unl.sum() + 1e-6)
    l_fl = (F.relu(-out["shuttle"][..., 2]) * b["cam_ok"]).sum() / (b["cam_ok"].sum() + 1e-6)
    if "Tch_mask" in b:
        tm = b["Tch_mask"]
        l_tch = (F.huber_loss(out["shuttle"], b["Tch"], delta=0.3, reduction="none").sum(-1) * tm).sum() / (tm.sum() + 1e-6)
        if TMOT_W > 0:
            Ss, St = out["shuttle"], b["Tch"]
            v, vt, m1 = Ss[:, 1:] - Ss[:, :-1], St[:, 1:] - St[:, :-1], tm[:, 1:] * tm[:, :-1]
            a, at, m2 = v[:, 1:] - v[:, :-1], vt[:, 1:] - vt[:, :-1], m1[:, 1:] * m1[:, :-1]
            l_tmot = ((F.huber_loss(v, vt, delta=0.05, reduction="none").sum(-1) * m1).sum() / (m1.sum() + 1e-6)
                      + (F.huber_loss(a, at, delta=0.05, reduction="none").sum(-1) * m2).sum() / (m2.sum() + 1e-6))
    # TRAM-format bodies: the teacher's multi-camera TRAM bodies (CCTV training rallies, frames >= 2 cameras saw the
    # player), plus the same low-effort motion as the skeleton (no frame-to-frame jitter in the offsets)
    l_b24 = torch.zeros((), device=dev)
    if BODY24_W > 0 and "joints24" in out:
        J24 = out["joints24"]
        if "B24_mask" in b:
            bm = b["B24_mask"] * pres
            l_b24 = (F.huber_loss(J24, b["B24"], delta=0.1, reduction="none").sum(-1).mean(-1) * bm).sum() / (bm.sum() + 1e-6)
            if B24_SHAPE > 0:  # the body's own shape, apart from where it stands: pelvis-relative joints, bone
                # directions (the limb angles) and bone lengths of the teacher's TRAM body, at full strength
                rel, rt = J24 - J24[..., :1, :], b["B24"] - b["B24"][..., :1, :]
                l_rel = ((rel - rt).pow(2).sum(-1) + 1e-6).sqrt().mean(-1)  # pelvis-relative MPJPE (m)
                bs, bt = J24[..., _SMPL_KID, :] - J24[..., _SMPL_PAR, :], b["B24"][..., _SMPL_KID, :] - b["B24"][..., _SMPL_PAR, :]
                ls, lt = bs.norm(dim=-1), bt.norm(dim=-1)
                l_dir = (1 - (bs * bt).sum(-1) / (ls * lt + 1e-6)).mean(-1)  # limb angles
                l_len = (ls - lt).abs().mean(-1)  # bone lengths (m)
                l_b24 = l_b24 + B24_SHAPE * ((l_rel + l_dir + l_len) * bm).sum() / (bm.sum() + 1e-6)
        if FOOTV_W > 0 and "B24_mask" in b:  # step like the teacher: pelvis, ankle and foot velocities (m/s) follow the
            # teacher's TRAM body, so a planted teacher foot stays planted while the body still travels at its speed
            jv = [0, 7, 8, 10, 11]
            vs = (J24[:, 1:, :, jv] - J24[:, :-1, :, jv]) / dt[:, :, None, None, None]
            vt = (b["B24"][:, 1:, :, jv] - b["B24"][:, :-1, :, jv]) / dt[:, :, None, None, None]
            mv = b["B24_mask"][:, 1:] * b["B24_mask"][:, :-1] * pres[:, 1:] * pres[:, :-1]
            lv = F.huber_loss(vs, vt, delta=0.5, reduction="none").sum(-1).mean(-1)
            l_b24 = l_b24 + FOOTV_W / BODY24_W * (lv * mv).sum() / (mv.sum() + 1e-6)
        if "Rk_mask" in b:  # racket direction of the teacher's racket hand (forearm frame frozen, as the racket terms)
            ur = out.get("u2r", out["u2"])  # (B,T,P,2,3)
            us = torch.gather(ur, 3, b["Rk_hand"].long().clamp(0, 1)[..., None, None].expand(*b["Rk_hand"].shape, 1, 3)).squeeze(3)
            cs = (us * b["Rk_u"]).sum(-1) / (us.norm(dim=-1) * b["Rk_u"].norm(dim=-1) + 1e-6)
            rm = b["Rk_mask"] * pres
            l_b24 = l_b24 + RKT_W / BODY24_W * ((1 - cs) * rm).sum() / (rm.sum() + 1e-6)
        ja24 = (J24[:, 2:] - 2 * J24[:, 1:-1] + J24[:, :-2]).norm(dim=-1) / dt[:, :, None, None] ** 2
        l_b24 = l_b24 + 0.01 * (_phuber(ja24, 5.0) * p3[..., None]).sum() / (p3.sum() * 24 + 1e-6)
    l_hit = torch.zeros((), device=dev)
    if "hit_lbl" in b:  # which player hits when (BFMD train matches, FineBadminton-20K)
        lbl = F.max_pool1d(b["hit_lbl"].permute(0, 2, 1), 3, stride=1, padding=1).permute(0, 2, 1)
        hm = b["hit_has"][:, None, None] * pres
        bce = F.binary_cross_entropy_with_logits(out["hit"], lbl, pos_weight=torch.tensor(10.0, device=dev), reduction="none")
        l_hit = (bce * hm).sum() / (hm.sum() + 1e-6)
    if "hit_any" in b:  # when, not who (DroneData dev matches)
        la = F.max_pool1d(b["hit_any"][:, None], 3, stride=1, padding=1)[:, 0]
        ha = b["hit_any_has"][:, None] * ok
        if "hit_any_m" in b:
            ha = ha * b["hit_any_m"]
        pa = out["gate"].clamp(1e-5, 1 - 1e-5)
        l_hit = l_hit + (-(10.0 * la * torch.log(pa) + (1 - la) * torch.log(1 - pa)) * ha).sum() / (ha.sum() + 1e-6)
    parts = {"rep": l_rep, "srep": l_srep, "rk": l_rk,
             "con": l_con * 5.0, "sfloor": l_sfloor * 10.0, "sup": l_sup * 0.5, "floor": l_floor * 50, "eff": l_eff * 0.2, "rks": l_rks * 0.01,
             "prior": zero, "j3d": l_j3d * 20, "hit": l_hit * 5, "vt": l_vt * VTEACH, "s3d": l_s3d * S3D_W,
             "c3d": l_c3d * CON3D_W, "rtop": l_rtop * RTOP_W, "c3c": zero, "tcon": l_tcon * TCON_W,"xv": l_xv * XVIEW_W, "xrep": l_xrep * XSIDE_W, "xrk": l_xrk * XSIDE_W,
             "dyn": l_dyn, "kin": l_kin * 10, "sp": l_sp, "tch": l_tch * TEACH_W, "tmot": l_tmot * TMOT_W, "tsm": zero, "sfl": l_fl * 50,
             "b24": l_b24 * BODY24_W}
    for k in ("con", "sfloor"):  # the knots' contact and floor terms train nothing: the shuttle is the network's own
        parts[k] = parts[k] * 0.0
    parts = {k: v * w.get(k, 1.0) for k, v in parts.items()}
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}


# ---- shared constants, input features, transformer block, geometry helpers --------------------------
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
    from detection.tracks import _fill, _smooth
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
        from detection.tracks import _fill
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
