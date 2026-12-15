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
    # Pipeline bench (edge_bench_plan.md): the bench firmware logs at its own
    # baud, and the AD2 lines are wired TRIG=DIO0, P1=DIO1, P2=DIO2.
    bench_baud: int = 115200
    ad2_trig: int = 0
    ad2_p1: int = 1
    ad2_p2: int = 2
    ad2_rate_hz: int = 100_000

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
        bn = d.get("bench", {})
        cfg.bench_baud = int(bn.get("baud", cfg.bench_baud))
        cfg.ad2_trig = int(bn.get("ad2_trig", cfg.ad2_trig))
        cfg.ad2_p1 = int(bn.get("ad2_p1", cfg.ad2_p1))
        cfg.ad2_p2 = int(bn.get("ad2_p2", cfg.ad2_p2))
        cfg.ad2_rate_hz = int(bn.get("ad2_rate_hz", cfg.ad2_rate_hz))
        return cfg
