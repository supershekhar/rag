"""Create a private CPU environment and replay the release from a fresh checkout."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=["replay", "refit", "site"], default="replay")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        print("Tested with Python 3.12. Use Python 3.12 if the pinned packages fail.", flush=True)
    if not PYTHON.exists():
        print("Setting up .venv in the project folder", flush=True)
        venv.EnvBuilder(with_pip=True).create(ENV)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1", MPLBACKEND="Agg",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="2",
               LOKY_MAX_CPU_COUNT="3")
    def execute(*cmd):
        subprocess.run([str(PYTHON), *cmd], cwd=ROOT, env=env, check=True)
    if args.task == "refit":
        execute("reproduce.py", "verify")
    execute("-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements.txt")
    execute("reproduce.py", args.task)
    if args.task != "refit":
        print("Open", ROOT / "build" / "index.html")
    else:
        print("Refit output", ROOT / "build" / "refit")


if __name__ == "__main__":
    main()
