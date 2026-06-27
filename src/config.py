"""Load and normalize config/models.yaml into ModelSpec objects."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ModelSpec:
    key: str
    model: str
    enabled: bool = True
    size_b: float = 0.0
    quantization: Optional[str] = None
    max_model_len: int = 16384
    gpu_memory_utilization: float = 0.90
    trust_remote_code: bool = False
    gated: bool = False
    limit_mm_image: int = 1
    extra_args: List[str] = field(default_factory=list)
    notes: str = ""

    def vllm_command(self, port: int) -> List[str]:
        """Build the full `vllm serve ...` argv for this model."""
        cmd: List[str] = [
            "vllm", "serve", self.model,
            "--served-model-name", self.key,
            "--port", str(port),
            "--max-model-len", str(self.max_model_len),
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--limit-mm-per-prompt", f"image={self.limit_mm_image}",
            "--disable-log-requests",
        ]
        if self.quantization:
            cmd += ["--quantization", self.quantization]
        if self.trust_remote_code:
            cmd += ["--trust-remote-code"]
        # extra_args win / extend (e.g. mistral format, --enforce-eager)
        cmd += list(self.extra_args)
        return cmd


def load_models(config_path: str | os.PathLike = REPO_ROOT / "config" / "models.yaml") -> List[ModelSpec]:
    with open(config_path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = yaml.safe_load(f)

    defaults: Dict[str, Any] = data.get("defaults", {}) or {}
    specs: List[ModelSpec] = []
    for raw in data.get("models", []):
        merged: Dict[str, Any] = {**defaults, **raw}
        specs.append(
            ModelSpec(
                key=merged["key"],
                model=merged["model"],
                enabled=bool(merged.get("enabled", True)),
                size_b=float(merged.get("size_b", 0.0)),
                quantization=merged.get("quantization") or None,
                max_model_len=int(merged.get("max_model_len", 16384)),
                gpu_memory_utilization=float(merged.get("gpu_memory_utilization", 0.90)),
                trust_remote_code=bool(merged.get("trust_remote_code", False)),
                gated=bool(merged.get("gated", False)),
                limit_mm_image=int(merged.get("limit_mm_image", 1)),
                extra_args=list(merged.get("extra_args", []) or []),
                notes=str(merged.get("notes", "")),
            )
        )
    return specs
