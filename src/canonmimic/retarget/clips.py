"""Human clips straight from BONES-SEED's SOMA Proportional BVHs: the metadata table lists every clip; only clips whose
BVH (or .bvh.gz) is on disk are drawn, in the table's row order (those that appear later come last). Decodes can be kept
in a cache folder ($CANONMIMIC_DECODE_CACHE): one file per clip, <key>.<rule>.npz, the key a sha256 of the clip name,
the size of its source file and the decoder's code (key()), so that another dataset file or decoder never takes an old
decode; a file also records the human joints and height it was decoded for and is decoded again for others. The cache
changes only the time a draw takes, never what is drawn. The stores of one process (one per body) share the list of the
clips, 80 MB for BONES-SEED, and the threads that decode."""

from __future__ import annotations

import csv
import functools
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from canonmimic.retarget.soma import CLEARANCE, Soma, seed_root

METADATA = "metadata/seed_metadata_v004.csv"


def on_disk(listed):
    """(the clips whose BVH, plain or .gz, is on disk, with that file; the others), in order."""
    rows, todo = [], []
    for name, p in listed:
        hit = next((c for c in (p, p.with_name(p.name + ".gz")) if c.exists()), None)
        (todo if hit is None else rows).append((name, hit or p))
    return tuple(rows), tuple(todo)


@functools.lru_cache(maxsize=1)
def clip_list(root: Path, names: tuple | None):
    """on_disk of the metadata table's clips (names: only these), and the names of those on disk."""
    keep = None if names is None else set(names)
    with open(root / METADATA) as table:
        rows, todo = on_disk([(r["filename"], root / r["move_soma_proportional_path"]) for r in csv.DictReader(table)
                              if keep is None or r["filename"] in keep])
    return rows, todo, tuple(n for n, _ in rows)


@functools.cache
def decoder() -> str:
    """sha256 of the decoder's code."""
    return hashlib.sha256(b"".join((Path(__file__).parent / f).read_bytes() for f in ("bvh.py", "soma.py"))).hexdigest()


def key(name: str, size: int) -> str:
    """Name of a clip's decode in the cache, without the rule: sha256 of the clip name, its source file's size in bytes
    and decoder()."""
    return hashlib.sha256(f"{name}\n{size}\n{decoder()}".encode()).hexdigest()


@functools.lru_cache(maxsize=1)
def decoders(threads: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(threads)


class ClipStore:
    def __init__(self, joint_names, height_assumption: float, root: Path | None = None, names=None,
                 cache: Path | None = None, threads: int = 8, body_clearance: bool = False):
        self.root = Path(root or seed_root())
        self.rows, self.todo, self.names = clip_list(self.root, None if names is None else tuple(names))
        self.bad: set[str] = set()
        self.refresh()
        self.soma = Soma(joint_names, height_assumption, self.root, body_clearance)
        self.rule = CLEARANCE[bool(body_clearance)]
        self.made_for = (list(joint_names), float(height_assumption))
        cache = cache or os.environ.get("CANONMIMIC_DECODE_CACHE")
        self.cache = Path(cache) if cache else None
        self.pool = decoders(threads)

    def refresh(self) -> int:
        """Take in BVHs that appeared on disk since the last scan (the archive may still be extracting)."""
        new, self.todo = on_disk(self.todo)
        if new:
            self.rows, self.names = self.rows + new, self.names + tuple(n for n, _ in new)
        return len(new)

    def exclude(self, held) -> None:
        """Leave out the clips held and their mirrored copies (a mirrored clip ends in _M)."""
        held = {n.removesuffix("_M") for n in held}
        self.todo = tuple(r for r in self.todo if r[0].removesuffix("_M") not in held)
        self.rows = tuple(r for r in self.rows if r[0].removesuffix("_M") not in held)
        self.names = tuple(n for n, _ in self.rows)

    def __len__(self):
        return len(self.rows)

    def _cache_file(self, name, path) -> Path:
        return self.cache / f"{key(name, Path(path).stat().st_size)}.{self.rule}.npz"

    def _cached(self, name, path):
        if self.cache is None or not self._cache_file(name, path).is_file():
            return False, None
        with np.load(self._cache_file(name, path)) as data:
            if "joints" in data and (list(data["joints"]), float(data["human_height"])) != self.made_for:
                return False, None
            if "T" not in data:
                return True, None  # a rejected clip
            return True, dict(name=name, **{k: v for k, v in data.items() if k not in ("joints", "human_height")})

    def _store(self, name, path, result):
        if self.cache is None:
            return
        self.cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.cache, delete=False) as stream:
            np.savez(stream, **{k: v for k, v in (result or {}).items() if k != "name"},
                     joints=np.array(self.made_for[0]), human_height=self.made_for[1])
        Path(stream.name).replace(self._cache_file(name, path))

    def clip(self, i: int) -> dict | None:
        """None for a clip with non-finite source frames; its name is kept in self.bad."""
        name, path = self.rows[i]
        hit, out = self._cached(name, path)
        if not hit:
            decoded = self.soma(path)
            out = None if decoded is None else {"name": name, **decoded}
            self._store(name, path, out)
        if out is None:
            self.bad.add(name)
        return out

    def clips(self, idx) -> list[dict | None]:
        return list(self.pool.map(self.clip, [int(i) for i in idx]))
