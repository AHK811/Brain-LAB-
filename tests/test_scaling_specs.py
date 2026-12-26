from __future__ import annotations

import tomllib
from pathlib import Path

from brainlab.spec.config import ModelSpec


ROOT = Path(__file__).resolve().parents[1]


def _load_experiment(name: str) -> ModelSpec:
    path = ROOT / "spec" / "experiments" / name
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    spec = ModelSpec.from_dict(raw["model"])
    spec.validate()
    return spec


def test_dense_30b_target_uses_full_dense_mlp_and_expanded_gqa() -> None:
    spec = _load_experiment("brain2_dense_30b.toml")
    assert spec.n_experts == 1
    assert spec.n_heads == 48
    assert spec.n_kv_heads == 8
    assert spec.head_dim == 128
    assert spec.param_count == 30_017_427_456
    assert spec.param_count == spec.param_budget


def test_dense_70b_target_uses_full_dense_mlp_and_expanded_gqa() -> None:
    spec = _load_experiment("brain2_dense_70b.toml")
    assert spec.n_experts == 1
    assert spec.n_heads == 64
    assert spec.n_kv_heads == 8
    assert spec.head_dim == 128
    assert spec.param_count == 70_600_105_984
    assert spec.param_count == spec.param_budget


def test_active_640m_configuration_is_not_modified() -> None:
    with (ROOT / "spec" / "model_config.toml").open("rb") as handle:
        active = tomllib.load(handle)["model"]
    assert active["name"] == "brainlab-moe-640m"
    assert active["d_model"] == 1024
    assert active["n_layers"] == 16
    assert active["n_heads"] == 16
    assert active["n_experts"] == 8
