# Project settings and paths.
from pathlib import Path

import yaml

# kod/ directory (two levels above this file)
ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# Path relative to kod/, e.g. project_path("results", "x.csv"); creates the folder if missing.
def project_path(*parts):
    p = ROOT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
