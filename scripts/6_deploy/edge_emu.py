"""Run a command on a desktop GPU limited like a Jetson Orin Nano (the edge platform of the report).

Graphics clock locked at 1005 MHz, 10 % of the SMs through CUDA MPS, 8 GB pinned memory, 6 CPU cores and 8 GB RAM in the
DeepStream image. Needs root (nvidia-smi -lgc, MPS daemon) and docker. Limits are always released on exit, also on error.

    sudo python scripts/6_deploy/edge_emu.py -- python3 scripts/6_deploy/bench_engine.py runs/deploy/engines/B_qat.engine

From Python:

    from edge_emu import edge_emu
    with edge_emu() as run:
        run(["python3", "scripts/6_deploy/bench_engine.py", "runs/deploy/engines/B_qat.engine"])

The repo is mounted at /work inside the container.

Output: the output of the wrapped command, then "limits released" once the clock, MPS and container limits are undone.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _mps(cmd: str, env: dict) -> None:
    subprocess.run(["nvidia-cuda-mps-control"], input=cmd + "\n", text=True, env=env, check=False)


def cleanup_gpu(mps_dir: Path | None = None) -> None:
    """Stop MPS and unlock the clocks (also useful after a killed run that left them locked)."""
    env = dict(os.environ)
    if mps_dir:
        env["CUDA_MPS_PIPE_DIRECTORY"] = str(mps_dir / "pipe")
    _mps("quit", env)
    subprocess.run(["nvidia-smi", "-rgc"], stdout=subprocess.DEVNULL, check=False)


@contextlib.contextmanager
def edge_emu(image: str = "edge-ds:dev", cpus: str = "8-13", sm_pct: int = 10, clock: int = 1005,
             mps_dir: Path = Path("/tmp/jetson_like_mps")):
    """Yield run(cmd) that executes cmd in the DeepStream image under the edge limits."""
    (mps_dir / "pipe").mkdir(parents=True, exist_ok=True)
    (mps_dir / "log").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=str(mps_dir / "pipe"), CUDA_MPS_LOG_DIRECTORY=str(mps_dir / "log"))
    try:
        subprocess.run(["nvidia-smi", "-lgc", f"{clock},{clock}"], stdout=subprocess.DEVNULL, check=True)
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True)
        _mps("set_default_device_pinned_mem_limit 0 8G", env)

        def run(cmd: list[str], **kw) -> int:
            docker = ["docker", "run", "--rm", "--gpus", "all", "--net", "host", "--ipc=host", f"--cpuset-cpus={cpus}",
                      "--memory=8g", "-v", f"{mps_dir / 'pipe'}:/mps", "-e", "CUDA_MPS_PIPE_DIRECTORY=/mps",
                      "-e", f"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE={sm_pct}", "-v", f"{ROOT}:/work", "-w", "/work",
                      image, *cmd]
            return subprocess.run(docker, **kw).returncode

        yield run
    finally:
        cleanup_gpu(mps_dir)
        print("limits released")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", default=os.environ.get("IMAGE", "edge-ds:dev"))
    p.add_argument("--cpus", default=os.environ.get("CPUS", "8-13"))
    p.add_argument("--cleanup", action="store_true", help="only stop MPS and unlock the clocks")
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="command after --")
    a = p.parse_args()
    if a.cleanup:
        cleanup_gpu(Path("/tmp/jetson_like_mps"))
        return 0
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        p.error("no command given")
    with edge_emu(a.image, a.cpus) as run:
        return run(cmd)


if __name__ == "__main__":
    sys.exit(main())
