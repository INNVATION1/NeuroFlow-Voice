"""Storage conventions and zero-copy dataset resolution for Project_NeuroFlow_Voice."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class StoragePaths:
    """Isolated runtime asset directory tree with sibling raw-data fallback."""

    project_root: Path
    storage_root: Path

    @classmethod
    def resolve(cls, storage_root: Path | None = None) -> StoragePaths:
        proj = _default_project_root()
        env_override = os.environ.get("NEUROFLOW_STORAGE_ROOT", "").strip()
        root = storage_root or (Path(env_override).expanduser().resolve() if env_override else proj)
        return cls(project_root=proj, storage_root=root)

    @property
    def data_dir(self) -> Path:
        return self.storage_root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def models_dir(self) -> Path:
        return self.storage_root / "models"

    @property
    def checkpoints_dir(self) -> Path:
        return self.models_dir / "checkpoints"

    @property
    def hf_cache_dir(self) -> Path:
        return self.models_dir / "hf_cache"

    @property
    def outputs_dir(self) -> Path:
        return self.storage_root / "outputs"

    @property
    def sibling_neurovocal_root(self) -> Path:
        return self.project_root.parent / "Project_NeuroVocal_Stream"

    def resolve_b2t25_raw_dir(self) -> Path:
        """Resolve Brain-to-Text '25 raw HDF5 directory (local symlink or sibling project)."""
        local = self.raw_dir / "b2t25"
        if local.exists():
            return local
        sibling = self.sibling_neurovocal_root / "data" / "raw" / "b2t25"
        if sibling.exists():
            return sibling
        return local

    def resolve_dutch_ibids_raw_dir(self) -> Path:
        """Resolve SingleWordProductionDutch-iBIDS raw directory."""
        local = self.raw_dir / "dutch_ibids"
        if local.exists():
            return local
        sibling = self.sibling_neurovocal_root / "data" / "raw" / "dutch_ibids"
        if sibling.exists():
            return sibling
        return local

    def resolve_dutch_10sub_raw_dir(self) -> Path:
        """Resolve isolated 10-subject SingleWordProductionDutch-iBIDS raw directory."""
        local_10 = self.raw_dir / "dutch_ibids_10sub"
        if local_10.exists():
            return local_10
        return self.resolve_dutch_ibids_raw_dir()

    def resolve_piper_dir(self) -> Path:
        """Resolve local Piper reference voice directory for surrogate target synthesis."""
        local = self.models_dir / "piper"
        if (local / "en_US-lessac-low.onnx").exists():
            return local
        sibling = self.sibling_neurovocal_root / "models" / "piper"
        if (sibling / "en_US-lessac-low.onnx").exists():
            return sibling
        return local

    def ensure_dirs(self) -> StoragePaths:
        """Create isolated storage directories and zero-copy symlinks to sibling raw datasets."""
        for p in (
            self.raw_dir,
            self.processed_dir,
            self.checkpoints_dir,
            self.hf_cache_dir,
            self.outputs_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)

        sibling_raw = self.sibling_neurovocal_root / "data" / "raw"
        for ds_name in ("b2t25", "dutch_ibids"):
            dst = self.raw_dir / ds_name
            src = sibling_raw / ds_name
            if not dst.exists() and not dst.is_symlink() and src.exists():
                rel_src = os.path.relpath(src, start=self.raw_dir)
                dst.symlink_to(rel_src, target_is_directory=True)

        sibling_piper = self.sibling_neurovocal_root / "models" / "piper"
        dst_piper = self.models_dir / "piper"
        if not dst_piper.exists() and not dst_piper.is_symlink() and sibling_piper.exists():
            rel_piper = os.path.relpath(sibling_piper, start=self.models_dir)
            dst_piper.symlink_to(rel_piper, target_is_directory=True)

        return self
