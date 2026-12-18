"""Download the makers' robot models.

Each robot card names a file in a public repository at a fixed commit. Only the folders the model needs are fetched
(a shallow, sparse checkout of that one commit; git checks every tracked file against the commit). Files the
repository keeps in Git LFS are pulled explicitly (git-lfs must be installed when a robot needs it: A3). After the
checkout, the folders must hold no LFS pointer file and no tracked file changed against the commit, and the card's
model file must have the sha256 the card records. Needs git 2.25 or newer (tested with 2.34). Nothing here is
redistributed: the files come from the makers' repositories, under their licenses.

Generated bodies borrow feet and hands from other robots, so asking for a robot also downloads the robots its bodies
borrow from (most of the 15), unless --no-donors is given. All 15: about 0.95 GB of files, plus the git data.

    python -m canonmimic.robots.download [--dir data/robots] [--no-donors] [ROBOT ...]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath

from canonmimic.robots import ROBOTS, cards, get
from canonmimic.robots.robot import Robot, Source, maker_file

BODIES = Path(__file__).resolve().parent.parent / "body_generator" / "bodies"
DONE = ".canonmimic_fetched"
LFS_POINTER = b"version https://git-lfs.github.com/spec/"


def _git(cwd: Path, *args: str, out: bool = False, stdin: str | None = None) -> str:
    run = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, input=stdin)
    if run.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}:\n{run.stderr.strip()}")
    return run.stdout if out else ""


def git_version() -> tuple[int, ...]:
    text = subprocess.run(["git", "--version"], capture_output=True, text=True, check=True).stdout
    return tuple(int(x) for x in re.search(r"(\d+)\.(\d+)", text).groups())


def folders_of(source: Source) -> set[str]:
    return set(source.folders) or {str(PurePosixPath(source.path).parent)}


def fetched(source: Source, robots_dir: Path) -> tuple[str | None, set[str]]:
    """(commit, folders) of a finished checkout of ``source``'s repository, from the file written at its end."""
    done = robots_dir / source.folder / DONE
    if not done.is_file():
        return None, set()
    commit, *folders = done.read_text().split()
    return commit, set(folders)


def repositories(robot: Robot) -> list[Source]:
    """What the card asks to download: nothing for a model that comes with mjlab or lies on this computer."""
    return [s for s in (robot.source, *robot.more_sources) if s is not None and s.repo]


def downloaded(name: str, robots_dir: Path) -> bool:
    return all(fetched(s, robots_dir)[0] == s.commit and folders_of(s) <= fetched(s, robots_dir)[1]
               for s in repositories(get(name)))


def fetch(source: Source, robots_dir: Path) -> Path:
    """Check out ``source.folders`` of ``source.repo`` at ``source.commit`` into ``robots_dir/source.folder``.

    Robots that share a repository and commit share one checkout; each call adds its folders to it."""
    dest = robots_dir / source.folder
    wanted = folders_of(source)
    commit, have = fetched(source, robots_dir)
    if commit is not None:
        if commit != source.commit:
            raise ValueError(f"{dest} holds commit {commit}, not {source.commit}")
        if wanted <= have:
            return dest
    if git_version() < (2, 25):
        raise RuntimeError("git 2.25 or newer is needed (sparse checkout)")
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").is_dir():
        _git(dest, "init", "-q")
    if "origin" not in _git(dest, "remote", out=True).split():  # also after an earlier, interrupted init
        _git(dest, "remote", "add", "origin", source.repo)
    elif _git(dest, "remote", "get-url", "origin", out=True).strip() != source.repo:
        _git(dest, "remote", "set-url", "origin", source.repo)
    folders = sorted(have | wanted)
    patterns = [f"/{f.strip('/')}/" for f in folders]
    # git 2.25-2.34 read sparse patterns in non-cone mode by default and do not know --no-cone
    _git(dest, "sparse-checkout", "set", *(["--no-cone"] if git_version() >= (2, 35) else []), *patterns)
    _git(dest, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", source.commit)
    _git(dest, "-c", "filter.lfs.smudge=", "-c", "filter.lfs.process=", "-c", "filter.lfs.required=false",
         "checkout", "-q", "FETCH_HEAD")
    files = _git(dest, "ls-files", "--", *(f.strip("/") for f in folders), out=True)
    lfs = [line for line in _git(dest, "check-attr", "--stdin", "filter", out=True, stdin=files).splitlines()
           if line.endswith(": filter: lfs")]
    if lfs:
        if shutil.which("git-lfs") is None:
            raise RuntimeError(f"{source.repo} keeps {len(lfs)} model files in Git LFS: install git-lfs "
                               "(https://git-lfs.com) and run the download again")
        _git(dest, "lfs", "install", "--local")  # this checkout only: git status then compares LFS files correctly
        _git(dest, "lfs", "pull", "--include", ",".join(f"{f.strip('/')}/**" for f in folders))
    check_checkout(dest, folders)
    part = dest / f"{DONE}.part"
    part.write_text(" ".join([source.commit, *folders]) + "\n")
    part.replace(dest / DONE)
    return dest


def check_checkout(dest: Path, folders: list[str]) -> None:
    """The checked-out folders hold the commit's files: no LFS pointer left, no tracked file changed (files the
    robot cards write beside a maker's file are untracked and allowed)."""
    for folder in folders:
        for path in (dest / folder.strip("/")).rglob("*"):
            if path.is_file() and path.stat().st_size < 1024 and path.read_bytes().startswith(LFS_POINTER):
                raise RuntimeError(f"{path} is a Git LFS pointer, not the file: git lfs pull failed")
    status = _git(dest, "status", "--porcelain", "--untracked-files=no", "--", *(f.strip("/") for f in folders),
                  out=True).strip()
    if status:
        raise RuntimeError(f"{dest} differs from the commit:\n{status}")


def with_donors(names: list[str], bodies=None) -> list[str]:
    """The robots asked for and every robot their generated bodies (in the folder bodies, see
    body_generator.build.table) borrow feet or hands from."""
    known = cards()
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"unknown robots {unknown}; the robots are: {', '.join(known)}")
    out = list(dict.fromkeys(names))
    for name in names:
        path = Path(bodies or BODIES) / f"{name}.json"
        if path.is_file():
            for body in json.loads(path.read_text())["bodies"]:
                for donor in (body.get("donors") or {}).values():  # {"feet": robot, "hands": robot}
                    if donor not in known:
                        raise ValueError(f"{name}: body {body['name']} borrows from {donor!r}, not a known robot")
                    if donor not in out:
                        out.append(donor)
    return [r for r in known if r in out]


def download(names: list[str], robots_dir: Path, donors: bool = True, bodies=None) -> None:
    """Fetch the robots' models; with ``donors`` also those that their generated bodies (in the folder bodies) need."""
    for name in with_donors(names, bodies) if donors else dict.fromkeys(names):
        robot = get(name)
        for source in repositories(robot):
            fetch(source, robots_dir)
        if robot.source is not None:
            try:
                maker_file(robot, robots_dir)
            except ValueError:
                if robot.source.repo:
                    (robots_dir / robot.source.folder / DONE).unlink()  # so that the next start looks at it again
                raise
        print(f"{name}: ok", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=Path(os.environ.get("CANONMIMIC_DATA", "data")) / "robots",
                        help="where the repositories go (default: $CANONMIMIC_DATA/robots, else data/robots)")
    parser.add_argument("--no-donors", action="store_true", help="only the robots named here")
    parser.add_argument("--bodies", type=Path, help="folder of the generated bodies (a recipe's \"bodies\"; default: "
                        "canonmimic/body_generator/bodies)")
    parser.add_argument("robots", nargs="*", help=f"robots to download (default: all of {', '.join(ROBOTS)}); the "
                                                  "robots their generated bodies borrow from are added")
    args = parser.parse_args()
    download(args.robots or list(ROBOTS), args.dir, donors=not args.no_donors, bodies=args.bodies)


if __name__ == "__main__":
    main()
