"""One simulator model for all bodies of a robot.

All bodies of a robot share one kinematic tree (same body, joint, actuator and site names in order, checked by
`check_tree`). They differ in numbers (per-world fields in MuJoCo Warp) and in the collision geoms of the foot and hand
links (donor feet and hands). The union model is the robot's REAL body's spec with, on every link where some body's
colliding geoms differ in count or types from the real body's, one extra GROUP of colliding geoms per distinct (link,
geom types) signature, copied from the first body that has it. A body whose geoms on a link have the real body's
signature uses the real body's geoms there. Meshes of every body are added under their own names (scaled meshes are
per body; geom_dataid is per world).

Per world (body k): every per-world field takes body k's own compiled value (bodies, joints, dofs, actuators, sites,
tendons, equalities by identical index; colliding geoms through the map built here, geom_dataid through mesh names); the
union's colliding geoms body k does not use are PARKED. In MuJoCo Warp (collision_core.py write_contact: active =
dist < margin, detected = dist < margin + gap, margin and gap = SUM over the two geoms; collision_driver.py broadphase:
sphere / AABB / plane filters with margin + gap) a parked geom gets geom_margin = PARK_MARGIN (-1e6) and geom_gap 0, so
the broadphase rejects every pair with it and no contact can be active. (rbound must stay positive: rbound 0 marks a
plane in the broadphase.) MuJoCo C mixes margins by max, so the CPU path emulates parking by contype = conaffinity = 0
on the parked geoms of its single-world copy (write_cpu). Masses never come from geoms (bodies have explicit inertia;
checked). Nothing is deleted from the real body's spec.

API: u = Union([real_spec_fn, body1_spec_fn, ...], scene=fn); u.model (compiled union); u.world_arrays() -> field ->
[n_bodies, ...] values for writing per world; u.write_cpu(model_copy, k) writes body k into a CPU MjModel copy;
u.shared_differences(k) lists fields that are NOT per world in MuJoCo Warp and differ between body k and the union."""
from __future__ import annotations

import re
from pathlib import Path

import mujoco
import numpy as np

PARK_MARGIN = -1.0e6
GEOM_SPEC_ATTRS = ("type", "size", "pos", "quat", "fromto", "contype", "conaffinity", "condim", "priority", "friction",
                   "solref", "solimp", "solmix", "margin", "gap", "group", "rgba", "fluid_ellipsoid", "fluid_coefs")
MESH_SPEC_ATTRS = ("uservert", "userface", "usernormal", "usertexcoord", "userfacenormal", "userfacetexcoord", "scale",
                   "refpos", "refquat", "inertia", "maxhullvert", "smoothnormal", "file", "content_type")


def per_world_fields() -> set[str]:
    """Model fields MuJoCo Warp stores per world (array("*", ...) in mujoco_warp/_src/types.py class Model)."""
    import mujoco_warp

    src = (Path(mujoco_warp.__file__).parent / "_src" / "types.py").read_text()
    body = src[src.index("class Model"):]
    return {f for f, t in re.findall(r'^\s{2}(\w+): (array\([^)]*\))', body, re.M) if t.startswith('array("*"')}


def colliding(m, g) -> bool:
    return bool(m.geom_contype[g] or m.geom_conaffinity[g])


def names(m, kind, n):
    return [getattr(m, kind)(i).name for i in range(n)]


def check_tree(models) -> None:
    """Same bodies, joints (and types), actuators, sites in the same order; same nq, nv, nu."""
    m0 = models[0]
    for k, m in enumerate(models[1:], 1):
        for kind, n in (("body", "nbody"), ("joint", "njnt"), ("actuator", "nu"), ("site", "nsite")):
            if names(m, kind, getattr(m, n)) != names(m0, kind, getattr(m0, n)):
                raise ValueError(f"body {k}: {kind} names differ from the real body's")
        if not np.array_equal(m.jnt_type, m0.jnt_type) or (m.nq, m.nv, m.nu) != (m0.nq, m0.nv, m0.nu):
            raise ValueError(f"body {k}: joint types or nq / nv / nu differ")
        for b in range(m.nbody):
            if m.body_mass[b] > 0 and not np.isfinite(m.body_inertia[b]).all():
                raise ValueError(f"body {k}: bad inertia on {m.body(b).name}")


def link_signature(m, b):
    gs = [g for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]) if colliding(m, g)]
    return tuple(int(m.geom_type[g]) for g in gs), gs


class Union:
    def __init__(self, xmls, scene=None):
        """xmls: per body, a model.xml path or a callable returning a fresh MjSpec (body_generator.build.build_spec; a
        model.xml written by MjSpec.to_xml is rounded to ~1e-6). Body 0 is the real body."""
        self.sources = list(xmls)
        self.xmls = [x if callable(x) else str(x) for x in xmls]
        self.scene = scene or (lambda spec: spec.compile())
        specs = [self._load(x) for x in self.xmls]
        self.models = [self.scene(self._load(x)) for x in self.xmls]
        check_tree(self.models)
        m0 = self.models[0]
        u = self._load(self.xmls[0])
        have_mesh = {ms.name for ms in u.meshes}
        # meshes of every body: same name and same vertices -> one union mesh; a name already used with different
        # vertices (generic names such as "mesh31" can repeat across bodies) -> "<name>__b<k>". self.mesh_name[k] maps
        # body k's mesh names to union mesh names.
        mesh_src = {ms.name: ms for ms in u.meshes}
        self._mesh_adds = []  # (union mesh name, source mesh spec), added by extend()
        self._specs = specs   # keeps the source mesh / geom spec objects alive
        self.mesh_name = []
        for k, s in enumerate(specs):
            ren = {}
            for ms in s.meshes:
                nm_ = ms.name
                if nm_ in mesh_src and not (np.array_equal(np.asarray(mesh_src[nm_].uservert), np.asarray(ms.uservert))
                                            and np.array_equal(np.asarray(mesh_src[nm_].userface), np.asarray(ms.userface))
                                            and np.array_equal(np.asarray(mesh_src[nm_].scale), np.asarray(ms.scale))):
                    nm_ = f"{ms.name}__b{k}"
                ren[ms.name] = nm_
                if nm_ not in mesh_src:
                    self._mesh_adds.append((nm_, ms))
                    mesh_src[nm_] = ms
            self.mesh_name.append(ren)
        # groups: (link name, signature) -> (creator body k, list of the creator's spec geoms)
        self.groups = {}
        order = []
        for k, m in enumerate(self.models[1:], 1):
            s = specs[k]
            for b in range(1, m.nbody):
                sig_k, _ = link_signature(m, b)
                sig_0, _ = link_signature(m0, b)
                if sig_k == sig_0:
                    continue
                key = (m.body(b).name, sig_k)
                if key not in self.groups:
                    sb = s.body(m.body(b).name)
                    gspec = [g for g in sb.geoms if g.contype or g.conaffinity]
                    if tuple(int(g.type) for g in gspec) != sig_k:
                        raise ValueError(f"body {k} link {m.body(b).name}: spec geoms do not match the compiled ones")
                    self.groups[key] = (k, gspec, dict(self.mesh_name[k]))
                    order.append(key)
        self.group_order = order
        # the extra geoms go on the REAL body's spec (u, and the trainer's entity spec of the same robot): a link that
        # receives them must not take its inertia from its geoms (only those links are checked: e1's right_hand_point
        # takes its inertia from geoms but never gets extra geoms)
        if u.compiler.inertiafromgeom != mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE:
            bad = sorted({link for link, _ in order if not u.body(link).explicitinertial})
            if bad:
                raise ValueError(f"links {bad} take inertia from geoms; the union's extra geoms would change it")
        self.extend(u)
        self.model = self.scene(u)
        self._map()
        self._snapshot_and_drop_specs()

    def _snapshot_and_drop_specs(self):
        """Replace the source spec objects that extend() reads (meshes to add, extra geoms) by plain copies of the
        attributes it sets, check that extend() with the copies builds a union whose compiled arrays are bitwise the
        union built from the spec objects, then drop the bodies' specs (10 bodies of e1 held 8.6 GB of specs; the
        specs of all robots do not fit in memory next to the trainer)."""
        import copy
        import types

        def cp(v):
            if v is None or isinstance(v, (str, int, float, bool)):
                return v
            if isinstance(v, np.ndarray):
                return v.copy()
            try:
                return copy.deepcopy(v)
            except TypeError:  # mujoco._specs.MjFloatVec / MjIntVec: not picklable
                return np.array(v)

        def snap(obj, attrs, extra=()):
            d = {a: cp(getattr(obj, a)) for a in attrs if hasattr(obj, a)}
            d.update({a: getattr(obj, a) for a in extra})
            return types.SimpleNamespace(**d)

        self._mesh_adds = [(n, snap(ms, MESH_SPEC_ATTRS)) for n, ms in self._mesh_adds]
        self.groups = {key: (k, [snap(g, GEOM_SPEC_ATTRS, ("meshname",)) for g in gspec], ren)
                       for key, (k, gspec, ren) in self.groups.items()}
        u2 = self._load(self.xmls[0])
        self.extend(u2)
        m2 = self.scene(u2)
        diff = []
        for f in dir(self.model):
            a, b = getattr(self.model, f, None), getattr(m2, f, None)
            if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                if a.shape != b.shape or not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
                    diff.append(f)
        if diff or self.model.nbuffer != m2.nbuffer:
            raise RuntimeError(f"union rebuilt from attribute copies differs from the original in {diff[:8]}")
        self._specs = None
        del u2, m2

    def extend(self, spec, prefix=""):
        """Add the union's extra meshes and geom groups to `spec`, a spec of the REAL body (the real body's build, or
        the trainer's mjlab Entity spec of the same robot after its editors and actuators; element names may carry
        `prefix`). Same order as the union model's construction, so the compiled result is the union."""
        for nm_, ms in self._mesh_adds:
            nm = spec.add_mesh()
            for a in MESH_SPEC_ATTRS:
                if hasattr(ms, a):
                    setattr(nm, a, getattr(ms, a))
            nm.name = prefix + nm_
        for li, (link, sig) in enumerate(self.group_order):
            ub = spec.body(prefix + link)
            k, gspec, ren = self.groups[(link, sig)]
            for j, g in enumerate(gspec):
                ng = ub.add_geom()
                for a in GEOM_SPEC_ATTRS:
                    if hasattr(g, a):
                        setattr(ng, a, getattr(g, a))
                mn = ren.get(g.meshname, g.meshname)
                ng.meshname = (prefix + mn) if mn else mn
                ng.name = f"{prefix}union_{li}_{j}_{link}"
        return spec

    @staticmethod
    def _load(x):
        return x() if callable(x) else mujoco.MjSpec.from_file(x)

    def _map(self):
        U, m0 = self.model, self.models[0]
        if names(U, "body", U.nbody)[:m0.nbody] != names(m0, "body", m0.nbody):
            raise ValueError("union body order differs from the real body's")
        self.real_geom = {}  # real geom index -> union geom index
        for b in range(m0.nbody):
            for j in range(m0.body_geomnum[b]):
                self.real_geom[m0.body_geomadr[b] + j] = U.body_geomadr[b] + j
        # union indices of each group's geoms
        self.group_geoms = {}
        for li, key in enumerate(self.group_order):
            link = key[0]
            self.group_geoms[key] = [U.geom(f"union_{li}_{j}_{link}").id for j in range(len(key[1]))]
        self.union_colliding = [g for g in range(U.ngeom) if colliding(U, g) and U.geom(g).name != "lossless_floor"]
        self.maps = []
        for k, m in enumerate(self.models):
            gm = {}
            for b in range(1, m.nbody):
                sig_k, gk = link_signature(m, b)
                sig_0, g0 = link_signature(m0, b)
                tgt = [self.real_geom[g] for g in g0] if sig_k == sig_0 else self.group_geoms[(m.body(b).name, sig_k)]
                gm.update(zip(gk, tgt))
            for g in range(m.ngeom):  # world-body geoms (floor) map by name
                if m.geom_bodyid[g] == 0 and m.geom(g).name:
                    gm[g] = U.geom(m.geom(g).name).id
            self.maps.append(gm)

    def write_cpu(self, M, k, per_world=None):
        """Write body k's values into the CPU MjModel M (a copy of self.model): every per-world field (MuJoCo Warp's
        list) plus the CPU-only same-frame flags; parked geoms as in the module docstring."""
        per_world = per_world or per_world_fields()
        src, gm = self.models[k], self.maps[k]
        ks = np.array(sorted(gm), dtype=int)
        us = np.array([gm[g] for g in ks], dtype=int)
        mesh_u = {i: M.mesh(self.mesh_name[k][src.mesh(i).name]).id for i in range(src.nmesh)}
        for f in sorted(per_world):
            if not hasattr(M, f) or not hasattr(src, f):
                continue
            a, b = getattr(M, f), getattr(src, f)
            if not isinstance(a, np.ndarray) or a.size == 0:
                continue
            if f.startswith("geom_"):
                if f == "geom_dataid":
                    a[us] = [mesh_u[int(x)] if x >= 0 else -1 for x in b[ks]]
                else:
                    a[us] = b[ks]
            elif f.startswith(("mat_", "light_", "cam_", "tex", "skybox", "mesh_", "flex_", "ray", "rgb_", "depth_",
                               "seg_", "enabled_geom", "lower", "upper", "group")):
                continue
            else:
                if a.shape != b.shape:
                    raise ValueError(f"{f}: shape {a.shape} vs body {k} {b.shape}")
                a[...] = b
        for f in ("body_sameframe", "site_sameframe"):
            if hasattr(M, f):
                getattr(M, f)[...] = getattr(src, f)
        if hasattr(M, "geom_sameframe"):
            M.geom_sameframe[us] = src.geom_sameframe[ks]
        M.stat.meaninertia = src.stat.meaninertia
        parked = [g for g in self.union_colliding if g not in set(us.tolist())]
        M.geom_contype[parked] = 0  # CPU stand-in for Warp's margin parking (module docstring)
        M.geom_conaffinity[parked] = 0
        return parked

    def world_arrays(self, per_world=None):
        """{field: array [n_bodies, ...]} of every per-world field of the union, world k = body k (as write_cpu, with
        Warp parking: geom_margin PARK_MARGIN, geom_gap 0 on the parked geoms), plus "stat_meaninertia" [n_bodies]."""
        per_world = per_world or per_world_fields()
        out = {}
        parked_all = []
        for k in range(len(self.models)):
            M = __import__("copy").deepcopy(self.model)
            parked = self.write_cpu(M, k, per_world)
            M.geom_contype[parked] = self.model.geom_contype[parked]  # undo the CPU stand-in
            M.geom_conaffinity[parked] = self.model.geom_conaffinity[parked]
            M.geom_margin[parked] = PARK_MARGIN
            M.geom_gap[parked] = 0.0
            parked_all.append(parked)
            for f in per_world:
                a = getattr(M, f, None)
                if isinstance(a, np.ndarray) and a.size:
                    out.setdefault(f, []).append(np.array(a))
            out.setdefault("stat_meaninertia", []).append(float(M.stat.meaninertia))
        self.parked = parked_all
        return {f: np.stack(v) for f, v in out.items()}

    def shared_differences(self, k, per_world=None):
        """Fields NOT per world in MuJoCo Warp whose values differ between body k and the union (by identical index for
        body / joint / dof / actuator / site arrays; through the geom map for geom arrays). Must be empty for a valid
        union (else the union cannot represent body k)."""
        per_world = per_world or per_world_fields()
        U, src, gm = self.model, self.models[k], self.maps[k]
        ks = np.array(sorted(gm), dtype=int)
        us = np.array([gm[g] for g in ks], dtype=int)
        out = []
        for f in dir(src):
            if f in per_world or f.startswith("_") or not f.split("_")[0] in ("body", "jnt", "dof", "actuator", "site",
                                                                               "geom", "tendon", "eq"):
                continue
            a, b = getattr(U, f, None), getattr(src, f)
            if not isinstance(b, np.ndarray) or not isinstance(a, np.ndarray):
                continue
            if f.startswith("geom_"):
                if f in ("geom_bodyid",):
                    continue
                x, y = a[us], b[ks]
            elif f in ("body_geomnum", "body_geomadr", "body_contype", "body_conaffinity", "body_bvhadr", "body_bvhnum",
                       "body_sameframe", "site_sameframe", "dof_length", "dof_M0"):
                # union structure (more geoms per body); CPU-only flags written per world in tests; dof_length is used
                # only by MuJoCo Warp's sleeping (sleep.py) and dof_M0 is not a Warp model field (set_const computes it
                # per world, io.py _compute_dof_M0); both differ with geometry
                continue
            else:
                if a.shape != b.shape:
                    out.append((f, "shape", a.shape, b.shape))
                    continue
                x, y = a, b
            if not np.array_equal(x, y):
                out.append((f, int(np.sum(np.asarray(x) != np.asarray(y)))))
        return out
