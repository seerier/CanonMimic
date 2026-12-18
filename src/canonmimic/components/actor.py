"""The joint-query actor on PartyMimic's Policy interface.

One query token per canonical slot reads a compact motion latent. Per body, the 27-number slot descriptions
(interface.description) pass through an MLP and a transformer layer whose attention is restricted to the body's
mapped slots and biased by their distance in the kinematic tree; the result is the body's set of joint tokens. Per
step, an encoder turns the goal (10 future reference frames), the 0.2 s observation history and the key-point errors
into a tanh-bounded latent, read as 4 memory tokens plus one history token. Each joint token, plus a projection of its
own joint's history and goal values, attends to that memory; a small head gives the joint's action. Empty slots output
0. The reference skip adds (first goal frame's joint angles - default pose) / action scale per body, so a zero network
output tracks the reference.

The goal encoder and the constructor's layout follow SuperMimic's MultiEncoderAE (src/supermimic/models.py,
HybridRobotics/supermimic at abc124c, Apache-2.0): an MLP Linear -> LayerNorm -> GELU per hidden layer, built for the
motion task (and, as there, for a velocity task and a decoder that this actor drops; they are built so that a given
seed gives the trained recipe's initial weights).

PartyMimic's inputs are reordered into the actor's columns:
  history step  PartyMimic obs [q - dq0, qd, R^T w, g, last target, rel, kp (27), body] -> [g, R^T w, q - dq0, qd,
                last target, rel]; the key points of the newest step; the body index last
  goal          PartyMimic frame-major [dp, rot, v, w, q, 0.1 qd] x 10 -> term-major [q, 0.1 qd] x 10 | [dp, rot, v, w]
                x 10
Normalizers are PartyMimic's RunningNorm, updated by the trainer's obs_norm.update / goal_norm.update with the newest
observation and goal of every collection step. For the Muon optimizer, enc / dec expose every nn.Linear of the actor
and each MultiheadAttention in_proj_weight as one matrix; they are views, not registered modules."""

from __future__ import annotations

import copy

import torch
from torch import nn

from canonmimic.trainer.networks import RunningNorm

J = 29                  # canonical slots
K = 10                  # goal frames
ROOT = 15               # dp, rot (6D), v, w per goal frame
KP = 27                 # key-point block of the observation
STEP = 3 * J + 12       # one observation step without key points and body index: q, qd, w, g, last target, rel (99)
DESC = 27               # numbers per slot of the body description
TREE_BINS = 32          # tree-distance embedding entries (distances >= 31 share the last one)
HEAD_SCALE = 0.01       # PartyMimic's policy head scale (networks.py)


def build_mlp(input_dim: int, hidden_dims, output_dim: int) -> nn.Sequential:
    """SuperMimic's MLP: input -> (Linear -> LayerNorm -> GELU)* -> Linear(output)."""
    layers: list[nn.Module] = []
    curr = input_dim
    for h in hidden_dims:
        layers += [nn.Linear(curr, h), nn.LayerNorm(h), nn.GELU()]
        curr = h
    layers.append(nn.Linear(curr, output_dim))
    return nn.Sequential(*layers)


def pad_rows(x, n):
    if x.shape[0] > n:
        raise ValueError(f"{x.shape[0]} bodies exceed the actor's body table ({n})")
    return torch.cat((x, x[:1].expand(n - x.shape[0], *x.shape[1:])), 0)


class JointQueryActor(nn.Module):
    def __init__(self, desc_table, slot_mask, tree_dist, q0, scale, *, latent_dim=32, hidden_dims=(2048, 1024, 512, 256),
                 history_length=10, d=128, tokens=4):
        """desc_table [n, 29, 27], slot_mask [n, 29], tree_dist [n, 29, 29], q0 / scale [n, 29] (canonical default pose
        and action scale of each body row; scale 1 on empty slots)."""
        super().__init__()
        if d <= 0 or d % 4 or tokens <= 0:
            raise ValueError("needs a positive width divisible by four and positive tokens")
        self.history_length, self.n_frames, self.d, self.tokens = history_length, K, d, tokens
        goal_dim = K * (2 * J + ROOT)
        history_dim = STEP * history_length
        # SuperMimic's MultiEncoderAE layout, in its order: motion encoder, velocity encoder, decoder (the last two are
        # dropped; building them keeps the random stream of the trained recipe's initialization)
        self.encoders = nn.ModuleDict({"motion": build_mlp(goal_dim, hidden_dims, latent_dim)})
        build_mlp(3, hidden_dims, latent_dim)
        build_mlp(latent_dim + history_length * STEP, hidden_dims, J)
        # the motion encoder also reads the history and the key points
        old = self.encoders["motion"][0]
        self.encoders["motion"][0] = nn.Linear(old.in_features + history_dim + KP, old.out_features)
        self.latent_in = nn.Linear(latent_dim, tokens * d)
        self.latent_tokens = nn.Embedding(tokens, d)
        nn.init.normal_(self.latent_tokens.weight, std=0.02)
        self.history_in = nn.Linear(history_dim, d)
        self.joint_in = nn.Sequential(nn.Linear(DESC, d), nn.ELU(), nn.Linear(d, d))
        self.tree_bias = nn.Embedding(TREE_BINS, 1)
        nn.init.zeros_(self.tree_bias.weight)
        self.body_encoder = nn.TransformerEncoderLayer(d, 4, 256, dropout=0.0, activation="gelu", batch_first=True,
                                                       norm_first=True)
        self.set_body(desc_table, slot_mask, tree_dist)
        self.joint_obs_in = nn.Linear(3 * history_length + 2 * self.n_frames, d)
        self.query_norm = nn.LayerNorm(d)
        self.memory_norm = nn.LayerNorm(d)
        self.cross_attention = nn.MultiheadAttention(d, 4, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * d, 128), nn.ELU(), nn.Linear(128, 1))
        with torch.no_grad():
            self.head[-1].weight.mul_(HEAD_SCALE)
            self.head[-1].bias.zero_()
        self.obs_normalizer = RunningNorm(STEP)
        self.goal_normalizers = nn.ModuleDict({"motion": RunningNorm(goal_dim)})
        self.pm_kp_normalizer = RunningNorm(KP)
        self.register_buffer("skip_q0", q0.detach().clone().float(), persistent=False)
        self.register_buffer("skip_scale", scale.detach().clone().float(), persistent=False)
        self.bf16 = False

    def set_body(self, desc_table, slot_mask, tree_dist) -> None:
        """Install the description, slot mask and tree distances of every body row."""
        if desc_table.ndim != 3 or desc_table.shape[0] == 0 or desc_table.shape[1:] != (J, DESC):
            raise ValueError(f"expected [n_bodies, {J}, {DESC}] descriptions, got {tuple(desc_table.shape)}")
        if slot_mask.shape != desc_table.shape[:2] or tree_dist.shape != (*desc_table.shape[:2], J):
            raise ValueError("needs a slot mask and tree distances for each body")
        weight = self.joint_in[0].weight
        mask = torch.as_tensor(slot_mask, dtype=torch.bool, device=weight.device)
        # empty keys are masked, except the empty query's own diagonal to keep its attention row finite
        allowed = mask.unsqueeze(-2) | torch.eye(J, dtype=torch.bool, device=weight.device)
        self.register_buffer("desc_table", torch.as_tensor(desc_table, dtype=weight.dtype, device=weight.device)
                             .detach().clone(), persistent=False)
        self.register_buffer("slot_maskf", mask.to(weight.dtype), persistent=False)
        self.register_buffer("attn_block", weight.new_zeros(allowed.shape).masked_fill(~allowed, float("-inf")),
                             persistent=False)
        # an integer table: a plain attribute (PartyMimic's weight averaging lerps every buffer)
        self.tree_idx = torch.as_tensor(tree_dist, dtype=torch.long, device=weight.device).clamp(0, TREE_BINS - 1)

    def _apply(self, fn, *a, **k):
        out = super()._apply(fn, *a, **k)
        self.tree_idx = self.tree_idx.to(self.desc_table.device)  # the plain attribute follows the module's device
        return out

    def train(self, mode: bool = True):
        """The attention layers always stay in training mode: in eval mode under no_grad PyTorch takes the attention
        fast path, which returns NaN with this float mask (-inf on empty keys plus the tree bias). Dropout is 0, so
        training mode is the same math."""
        super().train(mode)
        self.body_encoder.train(True)
        self.cross_attention.train(True)
        return self

    def joint_queries(self) -> torch.Tensor:
        mask = self.tree_bias(self.tree_idx).squeeze(-1) + self.attn_block
        mask = mask.repeat_interleave(self.body_encoder.self_attn.num_heads, dim=0)  # one mask per batch row and head
        return self.body_encoder(self.joint_in(self.desc_table), src_mask=mask, is_causal=False)

    def forward(self, history, goal_motion, kp, body, body_tokens=None) -> torch.Tensor:
        """history [B, H, 99], goal_motion [B, 730] (term-major), kp [B, 27], body [B] -> canonical actions [B, 29].
        body_tokens: joint_queries() computed beforehand (the same values; one evaluation for many calls)."""
        body = body.reshape(-1).long()
        goal = self.goal_normalizers["motion"](goal_motion)
        hist = self.obs_normalizer(history)
        kpn = self.pm_kp_normalizer(kp)
        if self.bf16:
            with torch.autocast(goal.device.type, dtype=torch.bfloat16):
                out = self._core(goal, hist, body, kpn, body_tokens).float()
        else:
            out = self._core(goal, hist, body, kpn, body_tokens)
        mask = self.slot_maskf.index_select(0, body)
        skip = (goal_motion[..., :J] - self.skip_q0[body]) / self.skip_scale[body]
        return out + torch.where(mask > 0, skip, torch.zeros_like(skip))

    def body_tokens(self) -> torch.Tensor:
        """joint_queries() as forward computes it (under bf16 autocast when bf16 is on)."""
        if self.bf16:
            with torch.autocast(self.desc_table.device.type, dtype=torch.bfloat16):
                return self.joint_queries()
        return self.joint_queries()

    def _core(self, goal, history, body, kp, body_tokens=None) -> torch.Tensor:
        batch, hist, frames = goal.shape[0], self.history_length, self.n_frames
        flat_history = history.flatten(start_dim=1)
        latent = self.encoders["motion"](torch.cat((goal, flat_history, kp), dim=-1)).tanh()
        motion = self.latent_in(latent).reshape(batch, self.tokens, self.d)
        motion = motion + self.latent_tokens.weight.to(motion.dtype)
        memory = self.memory_norm(torch.cat((motion, self.history_in(flat_history).unsqueeze(1)), dim=1))
        joint_tokens = (self.joint_queries() if body_tokens is None else body_tokens).index_select(0, body)
        hj = history[..., 6:6 + 3 * J].reshape(batch, hist, 3, J).permute(0, 3, 1, 2).flatten(2)
        gj = goal[:, :frames * 2 * J].reshape(batch, frames, 2, J).permute(0, 3, 1, 2).flatten(2)
        query = joint_tokens + self.joint_obs_in(torch.cat((hj, gj), dim=-1))
        read, _ = self.cross_attention(self.query_norm(query), memory, memory, need_weights=False)
        actions = self.head(torch.cat((query + read, joint_tokens), dim=-1)).squeeze(-1)
        m = self.slot_maskf.index_select(0, body)
        return actions * m * m  # the slot mask, then the action mask (the same table)


class _InProj(nn.Linear):
    """A Linear view of a MultiheadAttention's packed in_proj_weight (the Muon optimizer groups nn.Linear weights)."""

    def __init__(self, weight):
        nn.Module.__init__(self)
        self.weight = weight
        self.bias = None


class _Norms:
    """The trainer's pi.obs_norm / pi.goal_norm: update the actor's normalizers in its own columns."""

    def __init__(self, owner, kind):
        self.owner, self.kind = owner, kind

    @torch.no_grad()
    def update(self, x):
        a = self.owner.actor
        if self.kind == "obs":
            hist, kp = self.owner.split_obs(x)
            a.obs_normalizer.update(hist)
            a.pm_kp_normalizer.update(kp)
        else:
            a.goal_normalizers["motion"].update(self.owner.term_major(x))


class Actor(nn.Module):
    """PartyMimic's Policy interface (forward(obs_hist, goal), encode, obs_norm, goal_norm) over JointQueryActor."""

    def __init__(self, obs_dim, goal_dim, act_dim, *, hist=10, catalog, body_capacity=256, body_tokens_once=False,
                 **kw):
        """body_capacity: rows of the actor's body tables (canonmimic.components.recipe.BODY_CAPACITY, 256); rows
        past the catalog repeat its first body. The tables are not saved with the weights. body_tokens_once (set by
        canonmimic.components.recipe): the trainer computes the body encoder's joint tokens once per imagined rollout
        instead of once per step (the same values; the gradients summed in another order). The network runs in bf16
        when the trainer's --amp is bf16."""
        super().__init__()
        if act_dim != J or goal_dim != K * (2 * J + ROOT) or obs_dim != STEP + KP + 1 or hist != 10 or kw.get("obs_err") != KP:
            raise ValueError(f"joint-query actor: obs {obs_dim}, goal {goal_dim}, actions {act_dim}, hist {hist}, "
                             f"obs_err {kw.get('obs_err')} (needs --obs_err kp, --goal_frames 10, --hist 10)")
        dev = catalog.mask.device
        n = max(int(body_capacity), len(catalog.desc))
        desc, mask, tree = (pad_rows(t.cpu(), n) for t in (catalog.desc, catalog.mask, catalog.tree))
        q0 = pad_rows(catalog.q0.cpu(), n)
        scale = pad_rows(torch.where(catalog.mask, catalog.alpha, 1.0).cpu(), n)
        self.actor = JointQueryActor(desc, mask, tree, q0, scale, history_length=hist).to(dev)
        from canonmimic.trainer import networks

        self.actor.bf16 = networks.AMP_DTYPE is torch.bfloat16
        self.body_tokens_once = bool(body_tokens_once)
        self._views()

    def _views(self):
        a = self.actor
        object.__setattr__(self, "obs_norm", _Norms(self, "obs"))
        object.__setattr__(self, "goal_norm", _Norms(self, "goal"))
        dec = [m for name, m in a.named_children() if name not in ("encoders", "obs_normalizer", "goal_normalizers",
                                                                     "pm_kp_normalizer")]
        dec += [_InProj(m.in_proj_weight) for m in a.modules() if isinstance(m, nn.MultiheadAttention)]
        object.__setattr__(self, "enc", nn.ModuleList([a.encoders["motion"]]))
        object.__setattr__(self, "dec", nn.ModuleList(dec))

    def __deepcopy__(self, memo):  # weight averaging: the views must point into the copy
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            if k not in ("obs_norm", "goal_norm", "enc", "dec"):
                new.__dict__[k] = copy.deepcopy(v, memo)
        new._views()
        return new

    # ---------------- column maps
    @staticmethod
    def split_obs(o):
        """PartyMimic obs (..., 99 + 27 + 1) -> history step (..., 99), key points (..., 27)."""
        q, qd, w, g, a, rel, kp = (o[..., :J], o[..., J:2 * J], o[..., 2 * J:2 * J + 3], o[..., 2 * J + 3:2 * J + 6],
                                   o[..., 2 * J + 6:3 * J + 6], o[..., 3 * J + 6:3 * J + 12], o[..., STEP:STEP + KP])
        return torch.cat((g, w, q, qd, a, rel), -1), kp

    @staticmethod
    def term_major(g):
        f = g.reshape(*g.shape[:-1], K, 2 * J + ROOT)
        return torch.cat((f[..., ROOT:].flatten(-2), f[..., :ROOT].flatten(-2)), -1)

    # ---------------- PartyMimic Policy interface
    def forward(self, obs_hist, goal, z=None):
        """z: the trainer's motion latent (encode's placeholder, unused), or body_tokens() (a 3-dimensional tensor)
        in an imagined rollout with body_tokens_once."""
        hist, kp = self.split_obs(obs_hist)
        tokens = z if z is not None and z.ndim == 3 else None
        return self.actor(hist, self.term_major(goal), kp[:, -1], obs_hist[:, -1, -1].long(), tokens)

    def body_tokens(self):
        return self.actor.body_tokens()

    def encode(self, goal):
        """The trainer batch-encodes imagined goals; this actor's latent also reads the history, so it is formed in
        forward and the 'latent' handed back is a placeholder."""
        return goal[..., :1]

    def latent(self, obs_hist, goal):
        raise NotImplementedError("--kp_aux needs PartyMimic's MLP policy")
