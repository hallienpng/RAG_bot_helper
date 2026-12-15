"""Извлечение проверенной версии CSV из локального клона AI-for-Finance."""

import hashlib
import subprocess
import sys
from pathlib import Path

REVISION = "f20dca80b7daf108ce9ee89574ec6e7bf1a7f3ea"
SHA256 = "88959cc00d2a91335cbf02f268dba331e2d6868d6ed48e4bfdbea75add1f5e1d"


def prepare(repo: Path):
    target = Path("data/train_data.csv")
    if target.exists():
        data = target.read_bytes()
    else:
        data = subprocess.check_output(["git", "-C", str(repo), "show", f"{REVISION}:train_data.csv"])
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("CSV отличается от версии для оценки. Файл не перезаписан.")
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        target.write_bytes(data)
    print(f"{target} — SHA-256 подтверждён")


if __name__ == "__main__":
    prepare(Path(sys.argv[1] if len(sys.argv) > 1 else "../AI-for-Finance"))
