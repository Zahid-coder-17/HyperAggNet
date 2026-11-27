"""HyperAggNet Package Initialization."""

import os
from pathlib import Path

# Configure local workspace cache paths to prevent sandbox access violations to ~/.cache or ~/.unsloth
_repo_root = Path(__file__).resolve().parent
_cache_dir = _repo_root / ".cache"
_cache_dir.mkdir(parents=True, exist_ok=True)
(_cache_dir / "inductor").mkdir(exist_ok=True)
(_cache_dir / "torch").mkdir(exist_ok=True)
(_cache_dir / "tmp").mkdir(exist_ok=True)

os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(_cache_dir / "inductor")
os.environ["TORCH_HOME"] = str(_cache_dir / "torch")
os.environ["TMPDIR"] = str(_cache_dir / "tmp")
os.environ["TEMP"] = str(_cache_dir / "tmp")

__version__ = "0.1.0"
