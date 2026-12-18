"""The canonical interface stands alone, and gives what the trained policy reads.

  uv run --with pytest pytest tests"""

import ast
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

import canonmimic.interface
from canonmimic.components import build_catalog, canonical_spec
from canonmimic.components.fk import BodyFK
from canonmimic.components.library import Library
from canonmimic.export import WINDOW, Observer
from canonmimic.interface import JointMap
from canonmimic.robots.download import downloaded
from canonmimic.trainer.motion import sparse5_bodies

FOLDER = Path(canonmimic.interface.__file__).parent


def g1_file() -> str:
    import mjlab.asset_zoo.robots.unitree_g1 as g1

    return str(Path(g1.__file__).parent / "xmls" / "g1.xml")


def test_imports():
    """The folder uses torch, numpy, mujoco, the standard library and itself."""
    allowed = {"torch", "numpy", "mujoco", *sys.stdlib_module_names}
    for file in FOLDER.glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.Import):
                assert {a.name.split(".")[0] for a in node.names} <= allowed, file.name
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 1 or (node.level == 0 and node.module.split(".")[0] in allowed), file.name


def test_copied_folder(tmp_path):
    """A copy of the folder works without the rest of this package."""
    shutil.copytree(FOLDER, tmp_path / "canonmimic" / "interface", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "canonmimic" / "__init__.py").touch()
    script = Path(__file__).with_name("interface_alone.py")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    subprocess.run([sys.executable, str(script), g1_file()], check=True, env=env)


def test_joint_map():
    """A misspelt slot and a sign that is none are errors."""
    for wrong in ({"joints": {"left_knee": "knee"}}, {"sign": {"left_knee": -1}}, {"sign": {"left_knee_joint": 0}}):
        try:
            JointMap(**wrong)
        except ValueError:
            continue
        raise AssertionError(f"accepted: {wrong}")


def test_same_as_trainer_g1(tmp_path):
    same_as_trainer(tmp_path, "g1")


def test_same_as_trainer_t1(tmp_path):
    """The T1 has reversed joints, offsets and empty slots, the G1 none."""
    models = Path(os.environ.get("CANONMIMIC_DATA", "data")).resolve() / "robots"
    if not downloaded("t1", models):
        raise unittest.SkipTest("get the model with python -m canonmimic.robots.download t1")  # a skip for pytest
    (tmp_path / "robots").symlink_to(models)
    same_as_trainer(tmp_path, "t1")


def same_as_trainer(tmp_path, robot):
    """From link poses that MuJoCo computes, an Interface gives the pelvis frame, the observation and the goal that the
    trainer computes with its own kinematics."""
    catalog, first = build_catalog({"robots": [robot], "bodies_per_robot": 1}, "cpu", tmp_path)
    spec, family, face = canonical_spec(first, (1, 1)), catalog.families[0], catalog.families[0].faces[0]
    key_points = list(sparse5_bodies(tuple(spec.tracked_bodies)))
    observer = Observer(catalog, BodyFK(catalog.families, "cpu"), key_points)
    assert torch.allclose(observer.pelvis_C[0], face.C, atol=1e-5)
    assert torch.allclose(observer.pelvis_d[0], face.d, atol=1e-5)

    model, generator = family.cfg0.build().compile(), torch.Generator().manual_seed(0)
    links = [model.body(family.tracked[i]).id for i in (0, *[k for k in key_points if k])]

    def states(n):
        """n random states: root p, R, v, w in the world, joints q, qd; pose and velocities of the links."""
        quat = torch.tensor([1.0, 0, 0, 0]) + 0.3 * torch.randn(n, 4, generator=generator)
        quat = quat / quat.norm(dim=-1, keepdim=True)
        p, v, w = torch.randn(3, n, 3, generator=generator)
        q, qd = 0.4 * torch.randn(2, n, len(face.joints), generator=generator)
        out, data = [], mujoco.MjData(model)
        for i in range(n):
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, quat[i].double().numpy())
            data.qpos[:] = np.concatenate((p[i], quat[i], q[i]))
            data.qvel[:] = np.concatenate((v[i], R.reshape(3, 3).T @ w[i].numpy(), qd[i]))
            mujoco.mj_forward(model, data)
            velocity = np.zeros((len(links), 6))
            for k, b in enumerate(links):
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, b, velocity[k], 0)
            turns = data.xmat[links].reshape(-1, 3, 3)
            out.append([torch.tensor(np.array(x), dtype=torch.float32)
                        for x in (R.reshape(3, 3), data.xpos[links], turns, velocity[:, 3:], velocity[:, :3])])
        R, *poses = (torch.stack(x) for x in zip(*out))
        return (p, R, v, w, q, qd), poses

    (p, R, v, w, q, qd), (P, Rs, _, Ws) = states(8)
    (mp, mR, mv, mw, mq, mqd), (mP, mRs, mV, mW) = states(8 + WINDOW)
    motion, frames = observer.motion, torch.arange(8)
    motion.root_p, motion.root_R, motion.root_v, motion.root_w = mp, mR, mv, mw
    motion.q, motion.qd = face.to_canonical(mq), face.velocity_to_canonical(mqd)
    motion.frame_body = torch.zeros(len(mp), dtype=torch.long)

    action = torch.randn(8, 29, generator=generator)
    state = (p, R, v, w, face.to_canonical(q), face.velocity_to_canonical(qd))
    want = observer.obs(state, action, torch.zeros(8, 30), frames)[:, :-1]  # without the body index
    got = face.observation(q, qd, Ws[:, 0], action, P, Rs, mP[frames], mRs[frames])
    assert got.shape == (8, 126) and torch.allclose(got, want, atol=1e-4)

    now_and_next = frames[:, None] + torch.arange(WINDOW - 1)
    want = Library.goal(motion, frames, WINDOW - 2)
    got = face.goal(*(x[now_and_next] for x in (mP[:, 0], mRs[:, 0], mV[:, 0], mW[:, 0], mq, mqd)))
    assert got.shape == (8, 730) and torch.allclose(got, want, atol=1e-4)
