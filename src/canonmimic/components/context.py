"""Simulation context of a batch of many bodies: the stored context vector xi carries a body index, the networks never
see it.

Stored xi (environment, replay buffer) = PartyMimic's layout (friction, 29 joint offsets, centre of mass, wrist
payload), the recipe's further randomized parameters (components.randomize), one column with the body index.
normalize(xi) = these slices normalized as in PartyMimic, followed by the body's 154-number morphology vector
(components.family); the index is dropped. The world model keeps PartyMimic's input normalization over the part before
the index and appends the morphology after it, not normalized. The critic reads the normalized xi through its own running
normalization, which therefore also covers the morphology."""

import torch
from torch import nn

from canonmimic.trainer.dr import XiLayout as PartyMimicLayout
from canonmimic.trainer.mirror import Mirror as PartyMimicMirror
from canonmimic.trainer.networks import WorldModel as PartyMimicWorldModel, mlp, run_mlp

from .randomize import PER_JOINT

PRESENCE = slice(125, 154)  # morphology block: 1 on the body's mapped canonical slots (checked in Catalog)


class XiLayout(PartyMimicLayout):
    def __init__(self, robot, device, *, catalog, foot_torsion=None):
        super().__init__(robot, device)
        if foot_torsion:  # the one drawn value PartyMimic's layout has no slice for
            lo, hi = foot_torsion
            self.slices["foot_torsion"] = slice(self.dim, self.dim + 1)
            self.dim += 1
            self.center = torch.cat((self.center, self.center.new_tensor([(lo + hi) / 2])))
            self.scale = torch.cat((self.scale, self.scale.new_tensor([max((hi - lo) / 2, 1e-6)])))
        self.pm_dim = self.dim
        self.slices["body"] = slice(self.dim, self.dim + 1)
        self.dim += 1
        self.morph = catalog.morph.to(device)
        self.norm_dim = self.pm_dim + self.morph.shape[-1]

    def body(self, xi):
        return xi[..., self.pm_dim].long()

    def normalize(self, xi):
        pm = (xi[..., : self.pm_dim] - self.center) / self.scale
        return torch.cat((pm, self.morph[self.body(xi)]), -1)


class Mirror(PartyMimicMirror):
    """PartyMimic's left-right mirror on the canonical slots, the body index kept; the randomized factors of the joints
    change sides without a sign. A body can be mirrored only when its joint map, default pose, action scale and
    morphology are left-right symmetric (Catalog.mirror_rejections). With every body eligible, PartyMimic's own mirror
    share applies unchanged; a body that is not eligible raises instead of being silently left out."""

    def __init__(self, robot, slices, device, *, catalog):
        same = {"body", "solref", "foot_torsion"}  # equal on both sides
        super().__init__(robot, {k: v for k, v in slices.items() if k not in same and k not in PER_JOINT}, device)
        self.per_joint = [slices[k] for k in PER_JOINT if k in slices]
        bad = catalog.mirror_rejections(self.perm.cpu(), self.sign.cpu())
        if bad:
            raise ValueError(f"--wm_mirror: bodies without a left-right mirror: {bad}")

    def xi(self, xi):
        out = super().xi(xi)
        for sl in self.per_joint:
            out[..., sl] = xi[..., sl][..., self.perm]
        return out


class WorldModel(PartyMimicWorldModel):
    """PartyMimic's world model on the PartyMimic part of the normalized xi, with the morphology appended after the
    input normalization; the predicted joint state of a body's empty slots is set to zero after the integration."""

    def __init__(self, num_j, xi_dim, *, hidden=(2048, 2048, 2048), catalog, **kw):
        morph = catalog.morph.shape[-1]
        self.pm_xi = xi_dim - 1
        super().__init__(num_j, self.pm_xi, hidden=hidden, **kw)
        self.morph_dim = morph
        self.net = mlp(self.in_dim + morph, list(hidden), self.out_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def inputs(self, S, a, a_prev, xi_n):
        return super().inputs(S, a, a_prev, xi_n[..., : self.pm_xi])

    def step_c(self, S, a, a_prev, xi_n):
        morph = xi_n[..., self.pm_xi:]
        x = torch.cat((self.in_norm(self.inputs(S, a, a_prev, xi_n)), morph), -1)
        y = run_mlp(self.net, x)
        *root, q, qd = self.integrate(S, y * self.out_norm.std() + self.out_norm.mean)
        keep = morph[..., PRESENCE]
        return (*root, q * keep, qd * keep), None
