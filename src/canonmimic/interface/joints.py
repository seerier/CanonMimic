"""Canonical joints: one shared joint layout for every robot.

Every robot's joints are placed in 29 slots, the joint order of the Unitree G1 (six per leg, three for the
waist, seven per arm). A robot maps each slot to one of its own hinge joints, or to nothing when it has no
such joint (an empty slot). Each mapped slot also has a sign and an offset, so that

    q_canonical = sign * (q_robot - offset)

means the same posture on every robot: zero is the G1's zero pose and positive angles turn the same way.
Velocities and action offsets take the sign only. Empty slots read zero and are never sent to the robot;
robot joints that no slot names (heads, grippers) are held at their default position.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
WAIST = ("waist_yaw", "waist_roll", "waist_pitch")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")

SLOTS: tuple[str, ...] = (
    *(f"left_{j}_joint" for j in LEG),
    *(f"right_{j}_joint" for j in LEG),
    *(f"{j}_joint" for j in WAIST),
    *(f"left_{j}_joint" for j in ARM),
    *(f"right_{j}_joint" for j in ARM),
)
assert len(SLOTS) == 29


@dataclass(frozen=True)
class JointMap:
    """How one robot's joints fill the slots.

    ``joints`` names the robot joint of a slot, or None for an empty slot; a slot it does not mention is
    the robot joint of the same name when the robot has one, and empty otherwise (so a robot whose joints have the
    G1's names, directions and zero pose needs no entries). A joint it names must exist. ``sign`` (1 or -1) and
    ``offset`` (radians) default to 1 and 0.
    """

    joints: dict[str, str | None] = field(default_factory=dict)
    sign: dict[str, float] = field(default_factory=dict)
    offset: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if unknown := sorted({*self.joints, *self.sign, *self.offset} - set(SLOTS)):
            raise ValueError(f"joint map: {unknown} are not canonical slots; a slot is named as {SLOTS[0]}")
        if wrong := {s: x for s, x in self.sign.items() if x not in (1, -1)}:
            raise ValueError(f"joint map: signs other than 1 and -1: {wrong}")

    def joint(self, slot: str) -> str | None:
        return self.joints.get(slot, slot)

    @classmethod
    def from_rows(cls, rows: list[dict]) -> "JointMap":
        """A generated body's map, from its rows ``{"slot", "joint", "sign", "offset"}`` (a row whose slot is None is
        a locked joint; locked joints and joints without a row, such as head joints, are held). Every slot without a
        row is empty: a generated body never falls back to a joint of the slot's name, which may be locked or held
        there."""
        joints: dict[str, str | None] = {s: None for s in SLOTS}
        sign, offset = {}, {}
        for r in rows:
            slot = r["slot"]
            if slot is None:
                continue
            if slot not in joints:
                raise ValueError(f"slot {slot!r} is not a canonical slot")
            if r["joint"] is None:
                raise ValueError(f"slot {slot} has a row without a joint")
            if joints[slot] is not None:
                raise ValueError(f"slot {slot} played by {joints[slot]} and {r['joint']}")
            joints[slot] = r["joint"]
            sign[slot], offset[slot] = float(r["sign"]), float(r["offset"])
        return cls(joints=joints, sign=sign, offset=offset)


class Translator(torch.nn.Module):
    """Converts joint quantities between a robot's own joint order and the canonical slots."""

    def __init__(self, joint_map: JointMap, robot_joints: list[str] | tuple[str, ...], device: str = "cpu"):
        super().__init__()
        names = list(robot_joints)
        index, present = [], []
        for slot in SLOTS:
            joint = joint_map.joint(slot)
            if slot in joint_map.joints and joint is not None and joint not in names:
                raise ValueError(f"slot {slot}: joint {joint!r} named in the joint map is not a joint of the model")
            present.append(joint is not None and joint in names)
            index.append(names.index(joint) if present[-1] else 0)
        filled = [names[i] for i, p in zip(index, present) if p]
        twice = {n for n in filled if filled.count(n) > 1}
        if twice:
            raise ValueError(f"joints {sorted(twice)} fill more than one slot")
        sign = [float(joint_map.sign.get(s, 1.0)) for s in SLOTS]
        offset = [float(joint_map.offset.get(s, 0.0)) for s in SLOTS]
        used = {names[i] for i, p in zip(index, present) if p}
        self.held = [n for n in names if n not in used]
        """Robot joints that no slot drives; they stay at their default position."""
        self.num_robot_joints = len(names)
        self.register_buffer("index", torch.tensor(index, dtype=torch.long, device=device))
        self.register_buffer("mask", torch.tensor(present, dtype=torch.bool, device=device))
        self.register_buffer("sign", torch.tensor(sign, device=device))
        self.register_buffer("offset", torch.tensor(offset, device=device))
        # Fixed index lists instead of boolean masks: the update runs inside a captured CUDA graph, which
        # does not allow data-dependent indexing.
        mapped = [i for i, p in enumerate(present) if p]
        self.register_buffer("slot_idx", torch.tensor(mapped, dtype=torch.long, device=device))
        self.register_buffer("robot_idx", torch.tensor([index[i] for i in mapped], dtype=torch.long, device=device))
        slot_of, driven = torch.zeros(len(names), dtype=torch.long), torch.zeros(len(names), dtype=torch.bool)
        for i in mapped:
            slot_of[index[i]], driven[index[i]] = i, True
        self.register_buffer("slot_of", slot_of.to(device))  # per robot joint: the slot that drives it
        self.register_buffer("driven", driven.to(device))

    def q_to_canonical(self, q: torch.Tensor) -> torch.Tensor:
        return torch.where(self.mask, self.sign * (q[..., self.index] - self.offset), 0.0)

    def v_to_canonical(self, v: torch.Tensor) -> torch.Tensor:
        return torch.where(self.mask, self.sign * v[..., self.index], 0.0)

    def q_to_robot(self, q_canonical: torch.Tensor, q_default: torch.Tensor) -> torch.Tensor:
        """Robot joint positions: mapped joints from the slots, every other joint at ``q_default``."""
        return torch.where(self.driven, (q_canonical * self.sign + self.offset)[..., self.slot_of], q_default)

    def v_to_robot(self, v_canonical: torch.Tensor) -> torch.Tensor:
        """Robot joint velocities (or action offsets); joints no slot drives get zero."""
        return torch.where(self.driven, (v_canonical * self.sign)[..., self.slot_of], 0.0)


class Translators:
    """The translators of several bodies whose joints have the same names, in one batch: every method takes ``body``
    (each row's body) with the shape of the leading dimensions of its input."""

    def __init__(self, trs, device):
        self.n = trs[0].num_robot_joints
        if any(t.num_robot_joints != self.n for t in trs):
            raise ValueError("bodies with different joint counts")
        self.index = torch.stack([t.index for t in trs]).to(device)
        self.mask = torch.stack([t.mask for t in trs]).to(device)
        self.sign = torch.stack([t.sign for t in trs]).to(device)
        self.offset = torch.stack([t.offset for t in trs]).to(device)
        self.target = torch.where(self.mask, self.index, self.n)  # scatter target per slot; column n for an empty slot

    def q_to_canonical(self, q, body):
        idx = self.index[body]
        return torch.where(self.mask[body], self.sign[body] * (torch.gather(q, -1, idx) - self.offset[body]), 0.0)

    def v_to_canonical(self, v, body):
        return torch.where(self.mask[body], self.sign[body] * torch.gather(v, -1, self.index[body]), 0.0)

    def q_to_robot(self, q_canonical, q_default, body):
        out = q_default.expand(*q_canonical.shape[:-1], self.n)
        out = torch.cat((out, out.new_zeros(*out.shape[:-1], 1)), -1)
        vals = q_canonical * self.sign[body] + self.offset[body]
        return out.scatter(-1, self.target[body], torch.where(self.mask[body], vals, 0.0))[..., :self.n]

    def v_to_robot(self, v_canonical, body):
        out = v_canonical.new_zeros(*v_canonical.shape[:-1], self.n + 1)
        vals = torch.where(self.mask[body], v_canonical * self.sign[body], 0.0)
        return out.scatter(-1, self.target[body], vals)[..., :self.n]

    def check(self, trs, device, n=64):
        """Each body's rows through the stack equal its own Translator, bit for bit (random q)."""
        g = torch.Generator(device="cpu").manual_seed(0)
        for b, t in enumerate(trs):
            q = torch.randn(n, self.n, generator=g).to(device)
            qc = torch.randn(n, 29, generator=g).to(device)
            d = torch.randn(self.n, generator=g).to(device)
            body = torch.full((n,), b, dtype=torch.long, device=device)
            t = t.to(device)
            pairs = ((self.q_to_canonical(q, body), t.q_to_canonical(q)),
                     (self.v_to_canonical(q, body), t.v_to_canonical(q)),
                     (self.q_to_robot(qc, d, body), t.q_to_robot(qc, d)), (self.v_to_robot(qc, body), t.v_to_robot(qc)))
            for k, (x, y) in enumerate(pairs):
                if not torch.equal(x, y):
                    raise RuntimeError(f"Translators differs from body {b}'s Translator in operation {k}")
