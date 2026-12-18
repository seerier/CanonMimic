"""The foot level switch: canonmimic.retarget.calibration (pitch, refusal of a stale soma_calib.json),
the references' switch from the named recipe, and the names of the reference folders.
Run with: uv run --with pytest pytest tests"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from canonmimic.retarget import calibration as C


def raises(kind, f, *args):
    """f(*args) raises kind (pytest is not a package dependency)."""
    try:
        f(*args)
    except kind:
        return
    raise AssertionError(f"{kind.__name__} not raised")


def test_foot_pitch():
    assert C.foot_pitch_deg(True) == C.FOOT_REST_PITCH_DEG and C.foot_pitch_deg(False) == 0.0


def test_standing_foot_maps_to_flat_link():
    rng = np.random.default_rng(0)
    th = C.FOOT_REST_PITCH_DEG
    for _ in range(20):
        R_rest = Rotation.random(random_state=rng.integers(1 << 30))
        R_link0 = Rotation.random(random_state=rng.integers(1 << 30))
        heading = Rotation.from_euler("z", rng.uniform(-180, 180), degrees=True)
        # a standing foot: the rest pitched toes-up
        stand = heading * Rotation.from_euler("y", -th, degrees=True) * R_rest
        old = R_rest.inv() * R_link0
        new = C.level_foot(R_rest, th).inv() * R_link0
        assert np.allclose((stand * new).as_matrix(), (heading * R_link0).as_matrix(), atol=1e-9)
        # without the switch the link (forward = its x at the zero pose) inherits the toes-up pitch
        fwd = (heading.inv() * stand * old * R_link0.inv()).apply([1.0, 0.0, 0.0])
        assert np.isclose(np.degrees(np.arcsin(fwd[2])), th)


def test_stale_calibration_refused():
    raises(SystemExit, C.check_foot_level, {}, "test", True)
    C.check_foot_level({"foot_rest_pitch_deg": C.FOOT_REST_PITCH_DEG}, "test", True)
    C.check_foot_level({}, "test", False)
    raises(SystemExit, C.check_foot_level, {"foot_rest_pitch_deg": C.FOOT_REST_PITCH_DEG}, "test", False)


def test_sole_pitch_of_a_model_foot():
    """sole_pitch_deg: a box sole 5 deg toes up, a level one, a toe link that lifts the front, a colliding sphere."""
    import mujoco

    def pitch(feet: str) -> float:
        m = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody><body name='foot'>{feet}</body></worldbody></mujoco>")
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        return C.sole_pitch_deg(m, d, "foot")

    box = "<geom type='box' size='0.1 0.04 0.01' euler='0 {} 0'/>"
    assert abs(pitch(box.format(-5)) - 5.0) < 0.1 and abs(pitch(box.format(0))) < 1e-9
    toe = "<body name='toe' pos='0.2 0 0.02'><geom type='box' size='0.02 0.04 0.01'/></body>"  # front quarter: toe only
    assert pitch(box.format(0) + toe) > 3.0  # the toe link counts as part of the sole
    seen = "<geom type='box' size='0.1 0.04 0.01' contype='0' conaffinity='0'/><geom type='sphere' size='0.02'/>"
    assert abs(pitch(seen)) < 1e-9  # only the colliding sphere: symmetric, level


def test_references_follow_the_recipe(tmp_path, monkeypatch):
    import json

    from canonmimic.retarget import references as R

    on, off = tmp_path / "on.json", tmp_path / "off.json"
    on.write_text(json.dumps({"retarget": {"corrections": True}}))
    off.write_text(json.dumps({"retarget": {"corrections": False}, "bodies": str(tmp_path)}))
    asked = []
    monkeypatch.setattr(R, "make", lambda bodies, clips, corrections, data, folder: asked.append(
        (bodies, corrections, folder and Path(folder).resolve())) or {})
    R.main(["--robots", "g1"])
    R.main(["--robots", "g1", "--recipe", str(off)])
    R.main(["--robots", "g1", "--recipe", str(on)])
    assert asked == [(["g1"], True, None), (["g1"], False, tmp_path.resolve()), (["g1"], True, None)]


def test_reference_folders_are_named_by_what_made_them(tmp_path, monkeypatch):
    from canonmimic.retarget import references as R

    monkeypatch.setattr(R, "fingerprint", lambda robot, robots_dir, bodies: f"robot {robot}")
    folder = lambda body, corrections, names: R.folder(body, R.record(body, corrections, names, tmp_path), tmp_path)
    a = folder("t2", True, ["x", "y"])
    assert a == folder("t2", True, ["x", "y"]) and a.parent == tmp_path / "references" and a.name.startswith("t2-")
    others = {folder("t2", False, ["x", "y"]), folder("t2", True, ["x"]), folder("k1", True, ["x", "y"])}
    assert a not in others and len(others) == 3
