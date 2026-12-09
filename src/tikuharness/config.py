"""Host settings, read from harness.toml (see harness.toml.example)."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HOST_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class HostConfig:
    port: str = "COM7"
    baud: int = 921600
    tiku_root: Path = HOST_ROOT.parent
    bash: Path = Path("C:/msys64/usr/bin/bash.exe")
    msystem: str = "MINGW64"
    stm32_cube: str = ""            # MSYS path; empty = the scripts' default
    scripts_dir: Path = HOST_ROOT / "scripts"
    build_dir: Path = HOST_ROOT / "build"
    timeouts: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "HostConfig":
        """Read path, or harness.toml in host/; defaults if neither exists."""
        p = Path(path) if path else HOST_ROOT / "harness.toml"
        cfg = cls()
        if not p.exists():
            if path:
                raise FileNotFoundError(p)
            return cfg
        with open(p, "rb") as f:
            d = tomllib.load(f)
        base = p.resolve().parent
        b = d.get("board", {})
        cfg.port = b.get("port", cfg.port)
        cfg.baud = int(b.get("baud", cfg.baud))
        paths = d.get("paths", {})
        for key in ("tiku_root", "bash", "scripts_dir", "build_dir"):
            if key in paths:
                setattr(cfg, key, (base / paths[key]).resolve())
        cfg.msystem = paths.get("msystem", cfg.msystem)
        cfg.stm32_cube = paths.get("stm32_cube", cfg.stm32_cube)
        cfg.timeouts = d.get("timeouts", {})
        return cfg
