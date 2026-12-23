"""Record the actual artifacts and dependency versions from the current run."""
import importlib.metadata
import platform
from pathlib import Path

from lab import HW

if __name__ == "__main__":
    print("Python", platform.python_version(), " CPU   单线程   hash seed=42")
    for package in ("numpy", "matplotlib", "jieba", "scikit-learn", "torch", "gensim"):
        print(f"{package:15s}", importlib.metadata.version(package))
    for name in ("models", "figures"):
        directory = HW / "results" / "outputs" / name
        print(directory.relative_to(Path.cwd()).as_posix(), "   bytes")
        for path in sorted(directory.iterdir()):
            if path.is_file():
                print(f"  {path.name:30s} {path.stat().st_size:8d}")
