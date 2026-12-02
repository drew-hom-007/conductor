"""Anatomy profiles: which vessels a run is about, and the thresholds it uses.

A profile is a small TOML file. The built-in ones live in conductor/profiles/ (`carotid_cca`, the
one all results so far used, and `arch_carotids`, the target scope); a path to your own file works too.

    from conductor.profile import load_profile
    p = load_profile("carotid_cca")
    p.expected_arteries, p.qc["dark_fraction"]
"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

BUILTIN = Path(__file__).parent / "profiles"
DEFAULT = "carotid_cca"

_QC_KEYS = {"dark_fraction", "local_mm", "stray_max_mm3", "max_side_drop_mm"}
_AGENT_KEYS = {"clear_ratio", "max_calls"}
_MESH_KEYS = {"inlet", "grid_mm", "sigma_mm", "cut_mm", "min_outlet_d_mm", "back_mm", "neck_radius_mm", "margin_mm",
              "smooth_iterations", "match_volume"}  # optional [mesh] table: core.surface.build_surface options


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    tree: list[str]
    expected_arteries: list[str]
    fault_targets: list[str]
    paired_top_branches: bool = True
    qc: dict = field(default_factory=dict)
    agent: dict = field(default_factory=dict)
    mesh: dict = field(default_factory=dict)
    sha: str = ""  # first 12 hex of the file's SHA-256, recorded in run configs and audit logs

    def qc_options(self, use_anatomy: bool) -> dict:
        """Keyword arguments for check_mask / repair_and_verify / CaseSession(qc_options=...)."""
        return {"expected_arteries": list(self.expected_arteries) if use_anatomy else [],
                "paired_top_branches": self.paired_top_branches, **self.qc}

    def record(self) -> dict:
        return {"name": self.name, "sha": self.sha}


def builtin_profiles() -> list[str]:
    return sorted(p.stem for p in BUILTIN.glob("*.toml"))


def load_profile(name_or_path: str | Path = DEFAULT) -> Profile:
    path = Path(name_or_path)
    if not path.suffix:
        path = BUILTIN / f"{name_or_path}.toml"
        if not path.exists():
            raise ValueError(f"no built-in profile {name_or_path!r}; built-in: {', '.join(builtin_profiles())}")
    raw = path.read_bytes()
    d = tomllib.loads(raw.decode())
    missing = [k for k in ("name", "tree", "expected_arteries", "fault_targets") if k not in d]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    qc, agent, mesh = d.get("qc", {}), d.get("agent", {}), d.get("mesh", {})
    unknown = (set(qc) - _QC_KEYS) | (set(agent) - _AGENT_KEYS) | (set(mesh) - _MESH_KEYS)
    if unknown:
        raise ValueError(f"{path}: unknown setting(s) {', '.join(sorted(unknown))}")
    outside = [n for n in list(d["expected_arteries"]) + list(d["fault_targets"]) if n not in d["tree"]]
    if outside:
        raise ValueError(f"{path}: not in the tree: {', '.join(outside)}")
    return Profile(name=d["name"], description=d.get("description", ""), tree=list(d["tree"]),
                   expected_arteries=list(d["expected_arteries"]), fault_targets=list(d["fault_targets"]),
                   paired_top_branches=bool(d.get("paired_top_branches", True)), qc=dict(qc), agent=dict(agent), mesh=dict(mesh),
                   sha=hashlib.sha256(raw).hexdigest()[:12])
