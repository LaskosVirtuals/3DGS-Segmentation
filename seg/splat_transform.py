"""The command that runs PlayCanvas splat-transform (MIT, Node.js; installed by install.bat into
tools/splat-transform). Node.js is the copy install.bat unpacks to tools/node when no Node.js is
installed, else the node on PATH."""
from __future__ import annotations

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CLI = REPO / "tools" / "splat-transform" / "node_modules" / "@playcanvas" / "splat-transform" / "bin" / "cli.mjs"
NODE = REPO / "tools" / "node" / "node.exe"


def command() -> list[str]:
    """[node, cli.mjs]; raises SystemExit with what to do when either is missing."""
    node = str(NODE) if NODE.is_file() else shutil.which("node")
    if node is None:
        raise SystemExit("Node.js not found (it converts the splats for the 3D viewer): run install.bat "
                         "again and choose 1 at the Node.js question, or install Node.js LTS from https://nodejs.org/")
    if not CLI.is_file():
        raise SystemExit(f"splat-transform not found at {CLI}: run install.bat again "
                         "(or: npm install --prefix tools/splat-transform)")
    return [node, str(CLI)]
