#!/usr/bin/env python3
"""Run the pinned DuckEMW playground physics in an isolated Python process."""

import argparse
import base64
import hashlib
import json
import os
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "duckemw"
TASK = "Mjlab-Running-Flat-MicroDuck"
PLAYGROUND = ("Vottivott/microduck-playground", "80b3e8cfaf6fbebd929162cb3fba92e43e79a8a9")
BAM = ("Rhoban/bam", "62bd8ce12154340be97e06f7f41a0ca8f116d967")
VERSIONS = {
    "mjlab": "1.3.0",
    "mujoco": "3.10.0",
    "mujoco-warp": "3.8.1",
    "warp-lang": "1.12.0",
    "rsl-rl-lib": "5.0.1",
    "torch": "2.9.1",
}
HANNES_REVISION = "9f45af1f4b04252f3aa1f4c056fa7fa0d4b35e4c"
HANNES_SHA256 = "052f6df6683fdae83deb369b7f2c7d13e45f87ed2907adee6e23b1ebf9dfe973"


def download(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(data)
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def git_blob_id(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def install_source(source, prefix):
    repo, revision = source
    dest = CACHE / revision
    manifest = dest / "files.json"
    if manifest.exists():
        files = json.loads(manifest.read_text())
    else:
        tree = json.loads(download(f"https://api.github.com/repos/{repo}/git/trees/{revision}?recursive=1"))
        if tree["truncated"]:
            raise RuntimeError(f"Incomplete Git tree for {repo}@{revision}")
        files = {
            item["path"]: item["sha"]
            for item in tree["tree"]
            if item["type"] == "blob"
            and (item["path"].startswith(prefix) or item["path"].startswith(("LICENSE", "NOTICE")))
        }
        if not any(path.startswith(prefix) for path in files):
            raise RuntimeError(f"No {prefix} files for {repo}@{revision}")

    def install_one(item):
        relative, expected = item
        path = dest / relative
        if path.is_file() and git_blob_id(path.read_bytes()) == expected:
            return
        try:
            data = download(f"https://raw.githubusercontent.com/{repo}/{revision}/{quote(relative)}")
        except (URLError, IncompleteRead):
            blob = json.loads(download(f"https://api.github.com/repos/{repo}/git/blobs/{expected}"))
            data = base64.b64decode(blob["content"])
        if git_blob_id(data) != expected:
            raise RuntimeError(f"Git blob mismatch: {relative}")
        save(path, data)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(install_one, files.items()))
    save(manifest, json.dumps(files, indent=2).encode())
    print(f"{repo}@{revision}: verified {len(files)} files", flush=True)


def install_checkpoint():
    path = CACHE / "hannes-12195.pt"
    data = path.read_bytes() if path.is_file() else b""
    if hashlib.sha256(data).hexdigest() != HANNES_SHA256:
        data = download(f"https://huggingface.co/HannesVonEssen/microduck-running/resolve/{HANNES_REVISION}/checkpoint.pt")
        if hashlib.sha256(data).hexdigest() != HANNES_SHA256:
            raise RuntimeError("Hannes checkpoint SHA-256 mismatch")
        save(path, data)
    print(f"Hannes checkpoint: {path.relative_to(ROOT)}", flush=True)


def select_reference():
    for name, expected in VERSIONS.items():
        installed = version(name).split("+")[0]
        if installed != expected:
            raise SystemExit(f"{name}=={expected} required by the reference physics, installed {installed}")
    paths = (CACHE / PLAYGROUND[1] / "src", CACHE / BAM[1])
    for path in paths:
        if not (path.parent if path.name == "src" else path).joinpath("files.json").is_file():
            raise SystemExit("Run scripts/duckemw_running.py setup first.")
    sys.path[:0] = [str(path) for path in paths]
    # Defaults recorded for the DuckEMW 13,500-iteration run.
    for key, value in {
        "TARGET_MAX_SPEED": "2.5",
        "SPEED_CAP": "2.6",
        "HIGH_SPEED_STAGE_INTERVAL": "750",
        "FORWARD_PROGRESS_WEIGHT": "5.0",
        "ACTION_RATE_WEIGHT": "-0.10",
    }.items():
        os.environ.setdefault(f"MICRODUCK_RUNNING_{key}", value)


def inspect_model():
    import mujoco
    import numpy as np
    from mjlab.scene import Scene
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 1
    model = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(model)
    compiled = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=compiled)
    joints = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
        for index in range(model.njnt)
        if model.jnt_type[index] != mujoco.mjtJoint.mjJNT_FREE
    ]
    contact_frictions = {
        model.geom(index).name: model.geom_friction[index].tolist()
        for index in range(model.ngeom)
        if model.geom_bodyid[index] == 0
        or model.geom(index).name.endswith(("left_foot_collision", "right_foot_collision"))
    }
    print(json.dumps({
        "playground_revision": PLAYGROUND[1],
        "bam_revision": BAM[1],
        "joints": joints,
        "mass_kg": float(model.body_mass.sum()),
        "compiled_scene_sha256": hashlib.sha256(compiled).hexdigest(),
        "contact_frictions": contact_frictions,
        "physics_timestep_s": cfg.sim.mujoco.timestep,
        "control_decimation": cfg.decimation,
        "ground_friction_randomization": {
            name: event.params.get("ranges")
            for name, event in cfg.events.items()
            if "friction" in name and (event.params or {}).get("ranges") is not None
        },
    }, indent=2))


def main(configure_task=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("setup", "inspect", "train", "play", "bench"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    os.chdir(ROOT)
    if options.command == "setup":
        install_source(PLAYGROUND, "src/")
        install_source(BAM, "bam/")
        install_checkpoint()
        return
    select_reference()
    task = configure_task(TASK) if configure_task is not None else TASK
    if options.command == "inspect":
        inspect_model()
    elif options.command == "bench":
        script = ROOT / "scripts" / "basic_run_bench.py"
        sys.argv = [str(script), *options.args, "--task", task]
        runpy.run_path(str(script), run_name="__main__")
    else:
        sys.argv = [options.command, task, *options.args]
        runpy.run_module(f"mjlab.scripts.{options.command}", run_name="__main__")


if __name__ == "__main__":
    main()
