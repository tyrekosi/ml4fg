"""qpAdm study, all three steps for one or more modules. Analysis only.

    python studies/qpadm/run.py               # every module in config.py
    python studies/qpadm/run.py neolithic     # just one

Needs the raw AADR files in data/aadr/ and R with admixtools (ADMIXTOOLS 2).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402


def main(names: list[str]) -> None:
    for name in names or list(C.MODULES):
        print(f"==> qpAdm module: {name} ({C.MODULES[name]['description']})", flush=True)
        for cmd in ([sys.executable, str(HERE / "extract.py"), name],
                    ["Rscript", str(HERE / "qpadm.R"), name],
                    [sys.executable, str(HERE / "compare.py"), name]):
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main(sys.argv[1:])
