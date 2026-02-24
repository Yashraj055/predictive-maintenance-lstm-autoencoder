from pathlib import Path
from typing import Union

def ensure_dir(path: Union[str, Path]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def ensure_parent_dir(file_path: Union[str, Path]) -> Path:
    fp = Path(file_path)
    fp.parent.mkdir(parents=True, exist_ok=True)
    return fp

def assert_exists(path: Union[str, Path]) -> Path:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {p}")
    return p