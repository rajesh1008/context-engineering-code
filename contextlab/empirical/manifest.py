"""Experiment manifests: everything needed to rerun an experiment, hashed."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelTarget:
    name: str                 # label used in reports
    adapter: str              # "openai-compatible" | "anthropic" | "replay"
    model: str                # pinned identifier, e.g. a dated snapshot, never an alias
    base_url: str = ""
    api_key_env: str = ""     # name of the environment variable, never the key itself
    window: int = 0           # declared context window, tokens
    price_in_per_mtok: float | None = None
    price_out_per_mtok: float | None = None
    price_cached_in_per_mtok: float | None = None
    request_options: dict = field(default_factory=dict)   # extra request fields, e.g. thinking disabled


@dataclass(frozen=True)
class ExperimentManifest:
    experiment_id: str
    question: str
    dataset: str              # path or registry name of the frozen evaluation set
    dataset_sha256: str       # hash of the serialised set the run must find
    conditions: list[dict]    # e.g. [{"padding": "neutral", "target": 8000, "position": "after"}]
    models: list[ModelTarget]
    trials: int = 3           # repeated calls per item, condition and model
    temperature: float | None = 0.0   # None: omit (for models that reject sampling parameters)
    max_output_tokens: int = 64
    seed: int | None = 2026   # passed where the API accepts one; not a determinism guarantee
    metric: str = "wrong_clause"
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def canonical(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical().encode()).hexdigest()

    def calls(self, items: int) -> int:
        return items * len(self.conditions) * len(self.models) * self.trials


def load_manifest(path: str | Path) -> ExperimentManifest:
    raw = json.loads(Path(path).read_text())
    raw["models"] = [ModelTarget(**m) for m in raw["models"]]
    if raw.get("trials", 1) < 1:
        raise ValueError("trials must be at least 1")
    for m in raw["models"]:
        if m.adapter != "replay" and m.model.endswith("latest"):
            raise ValueError(f"{m.name}: pin a dated model identifier, not an alias")
    return ExperimentManifest(**raw)
