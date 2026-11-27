# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Verification tests for Flash megakernel advisor presets and physics.

Covers Query-Selected Sparse Attention (QSA), Compressed Sparse Attention (CSA),
Sliding Window Attention (SWA), Chunked Encoder-Decoder (CED), HyperConnection
(HC), Manifold-Constrained Hyper-Connections (mHC), Per-Layer Embedding (PLE),
and Engram host-table presets, tolerances, and scaling contracts.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pytest

from tests.megakernel.advisor_test_helpers import (
    BYTES_PER_GB,
    ROUND_HALF_UNIT_US,
    UNBOUNDED_RATE,
    load_hf_snapshot,
    load_hf_snapshot_config,
    scope_by_name,
)
from tests.megakernel.test_advisor_specs import RUNTIME_DTYPE_OVERRIDES
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import constants, models, roofline, verdict, vmem
from vllm_torchtpu.megakernel.core import errors

if TYPE_CHECKING:
    from collections.abc import Mapping

TP_EP_8 = 8
DCP_4 = 4
DP_8 = 8
EP_8 = 8
SPEC_TOKENS_5 = 5
PREFILL_WINDOW_1K = 1024
CONTEXT_4K = 4096
CONTEXT_32K = 32768
CONTEXT_64K = 65536
CONTEXT_128K = 131072
BATCH_8 = 8


@dataclass(frozen=True)
class FlashSweepExpectation:
    """Expected deployment layout, sweep entries, and CLI parity per Flash preset."""

    decode_axes: tuple[int, int, int, int]
    saturation_axes: tuple[int, int, int]
    saturation_dp: int
    prefill_pp: int
    prefill_host_table_overrides: tuple[tuple[str, bool], ...]
    prefill_window: int
    cli_args: tuple[str, ...]
    cli_workload: advisor.WorkloadSpec


FLASH_PRESET_ALIASES: dict[str, tuple[str, ...]] = {
    "qwen3.8-flash-next": ("qwen3.8-flash", "qwen3.8-flash-next-fp8"),
    "deepseek-v4.1-flash": ("deepseek-v4.1-flash", "deepseek-v41-flash"),
}

FLASH_SWEEP_EXPECTATIONS: dict[str, FlashSweepExpectation] = {
    "qwen3.8-flash-next": FlashSweepExpectation(
        decode_axes=(TP_EP_8, TP_EP_8, DCP_4, 3),
        saturation_axes=(2, 4, TP_EP_8),
        saturation_dp=4,
        prefill_pp=8,
        prefill_host_table_overrides=(("ple", False),),
        prefill_window=8192,
        cli_args=(
            "--model",
            "qwen3.8-flash-next",
            "--phase",
            "decode",
            "--batch",
            "16",
            "--context",
            str(CONTEXT_4K),
            "--tp",
            str(TP_EP_8),
            "--ep",
            str(TP_EP_8),
            "--dcp",
            str(DCP_4),
            "--host-table-hbm",
            "ple=cpu",
            "--json",
        ),
        cli_workload=advisor.WorkloadSpec(
            phase="decode",
            batch=16,
            context=CONTEXT_4K,
            tp=TP_EP_8,
            ep=TP_EP_8,
            dcp=DCP_4,
            host_table_hbm_overrides=(("ple", False),),
            batch_explicit=True,
        ),
    ),
    "deepseek-v4.1-flash": FlashSweepExpectation(
        decode_axes=(1, EP_8, 1, SPEC_TOKENS_5),
        saturation_axes=(1, DP_8, EP_8),
        saturation_dp=DP_8,
        prefill_pp=1,
        prefill_host_table_overrides=(),
        prefill_window=PREFILL_WINDOW_1K,
        cli_args=(
            "--model",
            "deepseek-v4.1-flash",
            "--phase",
            "prefill",
            "--batch",
            str(BATCH_8),
            "--isl",
            str(PREFILL_WINDOW_1K),
            "--tp",
            "1",
            "--dp",
            str(DP_8),
            "--ep",
            str(EP_8),
            "--execution",
            "ced",
            "--host-table-hbm",
            "engram_l1=hbm",
            "--json",
        ),
        cli_workload=advisor.WorkloadSpec(
            phase="prefill",
            batch=BATCH_8,
            isl=PREFILL_WINDOW_1K,
            osl=constants.DEFAULT_PREFILL_OSL,
            tp=1,
            dp=DP_8,
            ep=EP_8,
            execution="ced",
            host_table_hbm_overrides=(("engram_l1", True),),
            batch_explicit=True,
        ),
    ),
}

FLASH_PRESET_SLUGS: tuple[str, ...] = tuple(FLASH_SWEEP_EXPECTATIONS)


def _load_snapshot_text_config(preset_slug: str) -> Mapping[str, object]:
    """Return the HuggingFace `text_config` mapping from the locked snapshot."""
    snapshot = load_hf_snapshot(preset_slug)
    config_mapping = snapshot["config"]
    assert isinstance(config_mapping, dict)
    text_config = config_mapping["text_config"]
    assert isinstance(text_config, dict)
    return text_config


def _require_int(mapping: Mapping[str, object], key: str) -> int:
    """Read an integer scalar from a HuggingFace config mapping."""
    raw = mapping[key]
    assert isinstance(raw, int)
    assert not isinstance(raw, bool)
    return raw


def _expected_qsa_select_tokens(text_config: Mapping[str, object]) -> int:
    """Derive Query-Selected Sparse Attention selected token cap from snapshot."""
    index_budget = _require_int(text_config, "indexer_budget")
    compress_ratio = _require_int(text_config, "indexer_compress_ratio")
    # Align compressed-index budget to the next multiple of ratio minus 1 token.
    return (index_budget // compress_ratio + 1) * compress_ratio - 1


def _expected_lowrank_hc_total_params(text_config: Mapping[str, object]) -> int:
    """Derive unsharded low-rank HyperConnection parameter total from snapshot."""
    num_layers = _require_int(text_config, "num_hidden_layers")
    hidden_size = _require_int(text_config, "hidden_size")
    hc_streams = _require_int(text_config, "hc_count")
    hc_lowrank_dim = _require_int(text_config, "hc_lowrank")
    # 2 low-rank factors plus S*S*H stream mixer per boundary, plus 1 final mixer.
    per_sublayer_params = (
        2 * hc_streams * hidden_size * hc_lowrank_dim
        + hc_streams * hc_streams * hidden_size
    )
    final_mixer_params = 2 * hc_streams * hidden_size * hc_lowrank_dim
    return (
        num_layers * constants.SUBLAYER_BOUNDARIES_PER_LAYER * per_sublayer_params
        + final_mixer_params
    )


def _is_prime(candidate: int) -> bool:
    """Return True when `candidate` is prime."""
    smallest_prime = 2
    if candidate < smallest_prime:
        return False
    if candidate == smallest_prime:
        return True
    if candidate % smallest_prime == 0:
        return False
    return all(
        candidate % divisor
        for divisor in range(3, math.isqrt(candidate) + 1, smallest_prime)
    )


def _derive_ple_table_bytes(text_config: Mapping[str, object]) -> int:
    """Derive Per-Layer Embedding n-gram table bytes from HF snapshot config."""
    ple_layer_ids = text_config["ple_layer_ids"]
    assert isinstance(ple_layer_ids, list)
    ple_layer_count = len(ple_layer_ids)
    base_vocab = _require_int(text_config, "ngram_vocab_size_base")
    ngram_size = _require_int(text_config, "ngram_size")
    heads_per_ngram = _require_int(text_config, "heads_per_ngram")
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    divisor = _require_int(text_config, "make_ngram_vocab_size_divisible_by")
    ple_embed_dim = _require_int(text_config, "ple_embed_dim")
    shard_dim = ple_embed_dim // ngram_heads
    total_rows = 0
    candidate = base_vocab
    for _ in range(ple_layer_count):
        layer_sum = 0
        for _ in range(ngram_heads):
            while not _is_prime(candidate):
                candidate += 1
            layer_sum += candidate
            candidate += 1
        total_rows += math.ceil(layer_sum / divisor) * divisor
    # One INT8 byte per embedding element across rounded prime-vocab shards.
    return total_rows * shard_dim


def _hbm_diff_tolerance_gb() -> float:
    """Return difference bound for two `hbm_used_gb` values rounded to 3 decimals."""
    round_half_unit_gb = 0.5 * 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    return 2.0 * round_half_unit_gb


def _assert_snapshot_geometry_matches_preset(
    preset: advisor.ModelProfile,
    text_config: Mapping[str, object],
) -> None:
    """Assert preset layer counts, widths, and MoE dims match HF `text_config`."""
    expected_num_layers = _require_int(text_config, "num_hidden_layers")
    layer_types = text_config.get("layer_types")
    if isinstance(layer_types, list):
        expected_num_linear_layers = sum(
            1 for layer_type in layer_types if layer_type == "linear_attention"
        )
        expected_num_attention_layers = sum(
            1 for layer_type in layer_types if layer_type == "full_attention"
        )
    else:
        expected_num_linear_layers = 0
        expected_num_attention_layers = expected_num_layers
    assert expected_num_linear_layers + expected_num_attention_layers == (
        expected_num_layers
    )
    assert preset.num_layers == expected_num_layers
    assert preset.num_linear_layers == expected_num_linear_layers
    assert preset.num_attention_layers == expected_num_attention_layers
    assert preset.hidden_size == _require_int(text_config, "hidden_size")
    assert preset.intermediate_size == int(str(text_config.get("intermediate_size", 0)))
    assert preset.num_attention_heads == _require_int(
        text_config, "num_attention_heads"
    )
    assert preset.num_kv_heads == _require_int(text_config, "num_key_value_heads")
    assert preset.head_dim == _require_int(text_config, "head_dim")
    expected_num_experts = (
        _require_int(text_config, "num_experts")
        if "num_experts" in text_config
        else _require_int(text_config, "n_routed_experts")
    )
    assert preset.num_experts == expected_num_experts
    assert preset.top_k == _require_int(text_config, "num_experts_per_tok")
    expected_moe_inter = _require_int(text_config, "moe_intermediate_size")
    assert preset.moe_intermediate_size == expected_moe_inter
    expected_shared_inter = (
        _require_int(text_config, "shared_expert_intermediate_size")
        if "shared_expert_intermediate_size" in text_config
        else _require_int(text_config, "n_shared_experts") * expected_moe_inter
    )
    assert preset.shared_expert_intermediate_size == expected_shared_inter
    assert preset.num_moe_layers == expected_num_layers
    for field_name in ("q_lora_rank", "qk_rope_head_dim", "o_lora_rank", "o_groups"):
        if field_name in text_config:
            assert getattr(preset, field_name) == _require_int(text_config, field_name)


def _assert_snapshot_dtypes_match_preset(
    preset: advisor.ModelProfile,
    preset_slug: str,
    config_mapping: Mapping[str, object],
    text_config: Mapping[str, object],
    quant_config: Mapping[str, object],
) -> None:
    """Assert preset gate, quantization, and runtime dtypes match HF snapshot."""
    output_gate_text = str(text_config.get("output_gate_type") or "").strip().lower()
    expected_has_attn_gate = output_gate_text not in ("", "none", "null", "false")
    assert preset.has_attn_output_gate is expected_has_attn_gate

    raw_model_dtype = text_config.get("dtype") or config_mapping["dtype"]
    expected_model_dtype = constants.canonical_kv_dtype(str(raw_model_dtype))
    quant_method = str(quant_config["quant_method"]).lower()
    has_attention_skip = bool(
        quant_config.get("modules_to_not_convert") or quant_config.get("ignore")
    )
    expected_weight_dtype = expected_model_dtype if has_attention_skip else quant_method
    weight_block_size = quant_config["weight_block_size"]
    assert isinstance(weight_block_size, list)
    expected_weight_block_k = int(weight_block_size[-1])
    raw_expert_dtype = str(quant_config.get("expert_dtype") or quant_method).lower()
    scale_fmt = str(quant_config.get("scale_fmt") or "").strip().lower()
    expected_expert_dtype = (
        "mxfp4"
        if raw_expert_dtype == "fp4"
        and scale_fmt == "ue8m0"
        and expected_weight_block_k == constants.MXFP4_BLOCK_K
        else raw_expert_dtype
    )
    expected_act_dtype = (
        expected_model_dtype if has_attention_skip else expected_weight_dtype
    )
    expected_expert_act_dtype = (
        expected_expert_dtype
        if has_attention_skip
        and str(quant_config.get("activation_scheme", "")).lower() == "dynamic"
        else ""
    )
    expected_runtime_overrides = RUNTIME_DTYPE_OVERRIDES[preset_slug]
    expected_state_dtype = expected_runtime_overrides.get("state_dtype", "bf16")

    assert preset.weight_dtype == expected_weight_dtype
    assert preset.expert_dtype == expected_expert_dtype
    assert preset.act_dtype == expected_act_dtype
    assert preset.expert_act_dtype == expected_expert_act_dtype
    assert preset.kv_dtype == expected_runtime_overrides["kv_dtype"]
    assert preset.state_dtype == expected_state_dtype
    assert preset.weight_block_k == expected_weight_block_k


@pytest.mark.parametrize("preset_slug", FLASH_PRESET_SLUGS)
def test_flash_snapshot_matches_preset_and_geometry(preset_slug: str) -> None:
    """Verify authentic HF snapshot, aliases, geometry, and dtypes match preset."""
    snapshot = load_hf_snapshot(preset_slug)
    config_mapping = snapshot["config"]
    assert isinstance(config_mapping, dict)
    text_config = config_mapping["text_config"]
    quant_config = config_mapping["quantization_config"]
    assert isinstance(text_config, dict)
    assert isinstance(quant_config, dict)

    resolved = models.model_profile_from_hf_config(config_mapping)
    preset = models.resolve_model_profile(preset_slug)
    assert resolved.name == preset_slug
    expected_aliases = (*FLASH_PRESET_ALIASES[preset_slug], str(snapshot["repo_id"]))
    for alias in expected_aliases:
        assert models.resolve_model_profile(alias).name == preset_slug

    ignored_fields = {"name", "dtype_source"}
    mismatches = [
        f"{profile_field.name}: resolved={getattr(resolved, profile_field.name)!r} "
        f"!= preset={getattr(preset, profile_field.name)!r}"
        for profile_field in dataclasses.fields(models.ModelProfile)
        if profile_field.name not in ignored_fields
        and getattr(resolved, profile_field.name) != getattr(preset, profile_field.name)
    ]
    assert mismatches == []

    _assert_snapshot_geometry_matches_preset(preset, text_config)
    _assert_snapshot_dtypes_match_preset(
        preset, preset_slug, config_mapping, text_config, quant_config
    )


@pytest.mark.parametrize("preset_slug", FLASH_PRESET_SLUGS)
def test_flash_sparse_attention_specs(preset_slug: str) -> None:
    """Verify sparse attention indexer geometry and compression match snapshot."""
    text_config = _load_snapshot_text_config(preset_slug)
    preset = models.resolve_model_profile(preset_slug)
    assert preset.sparse_attn is not None
    if preset.sparse_attn.kind == "qsa":
        assert preset.sparse_attn.select_tokens == _expected_qsa_select_tokens(
            text_config
        )
        assert preset.sparse_attn.index_heads == _require_int(
            text_config, "indexer_n_heads"
        )
        assert preset.sparse_attn.index_kv_heads == _require_int(
            text_config, "indexer_kv_heads"
        )
        assert preset.sparse_attn.index_dim == _require_int(
            text_config, "indexer_head_dim"
        )
        assert preset.sparse_attn.index_compress_ratio == _require_int(
            text_config, "indexer_compress_ratio"
        )
        return

    assert preset.sparse_attn.kind == "csa"
    assert preset.sparse_attn.select_tokens == _require_int(text_config, "index_topk")
    assert preset.sparse_attn.index_heads == _require_int(text_config, "index_n_heads")
    assert preset.sparse_attn.index_kv_heads == _require_int(
        text_config, "num_key_value_heads"
    )
    assert preset.sparse_attn.index_dim == _require_int(text_config, "index_head_dim")
    assert preset.sparse_attn.index_compress_ratio == 1
    assert preset.sparse_attn.window_tokens == _require_int(
        text_config, "sliding_window"
    )
    kv_source_layers = text_config["kv_source_layer_ids"]
    index_source_layers = text_config["index_source_layer_ids"]
    assert isinstance(kv_source_layers, list)
    assert isinstance(index_source_layers, list)
    assert len(preset.sparse_attn.kv_owners) == len(kv_source_layers)
    assert len(preset.sparse_attn.index_owners) == len(index_source_layers)


def test_deepseek_v41_ced_boundary_half_depth_and_unpatched_public_resolution() -> None:
    """Verify DeepSeek-V4.1 derives half-depth CED boundary via unpatched public API."""
    snapshot_config = load_hf_snapshot_config("deepseek-v4.1-flash")
    text_config = snapshot_config["text_config"]
    assert isinstance(text_config, dict)
    assert "ced_boundary" not in text_config
    num_layers = _require_int(text_config, "num_hidden_layers")
    expected_half_depth = num_layers // 2

    resolved = models.model_profile_from_hf_config(snapshot_config)
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    assert resolved.ced_boundary == expected_half_depth
    assert preset.ced_boundary == expected_half_depth
    assert advisor.resolve_model_profile(snapshot_config).ced_boundary == (
        expected_half_depth
    )

    alt_candidate_config = load_hf_snapshot_config("deepseek-v4.1-flash")
    alt_text = alt_candidate_config["text_config"]
    assert isinstance(alt_text, dict)
    alt_candidate_layer = expected_half_depth - 2
    alt_text["candidate_source_layer_id"] = alt_candidate_layer
    alt_profile = models.parse_hf_config_profile(
        alt_candidate_config, name="deepseek-v41-alt-candidate"
    )
    assert alt_profile.ced_boundary == expected_half_depth

    optout_config = load_hf_snapshot_config("deepseek-v4.1-flash")
    optout_text = optout_config["text_config"]
    assert isinstance(optout_text, dict)
    optout_text["ced_boundary"] = 0
    assert models.parse_hf_config_profile(optout_config).ced_boundary == 0

    explicit_config = load_hf_snapshot_config("deepseek-v4.1-flash")
    explicit_text = explicit_config["text_config"]
    assert isinstance(explicit_text, dict)
    explicit_boundary = 12
    explicit_text["ced_boundary"] = explicit_boundary
    assert (
        models.parse_hf_config_profile(explicit_config).ced_boundary
        == explicit_boundary
    )

    oob_config = load_hf_snapshot_config("deepseek-v4.1-flash")
    oob_text = oob_config["text_config"]
    assert isinstance(oob_text, dict)
    oob_text["ced_boundary"] = num_layers
    with pytest.raises(models.UnsupportedArchitectureError, match="ced_boundary"):
        models.parse_hf_config_profile(oob_config)


@pytest.mark.parametrize("preset_slug", FLASH_PRESET_SLUGS)
def test_flash_cli_and_regime_sweep_parity(
    preset_slug: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify deployment preset topologies, CLI JSON output, and sweep propagation."""
    expected = FLASH_SWEEP_EXPECTATIONS[preset_slug]
    deployment = models.DEPLOYMENT_PRESETS[preset_slug]
    assert (
        deployment.decode.tp,
        deployment.decode.ep,
        deployment.decode.dcp,
        deployment.decode.spec_tokens,
    ) == expected.decode_axes
    assert deployment.saturation is not None
    assert (
        deployment.saturation.tp,
        deployment.saturation.dp,
        deployment.saturation.ep,
    ) == expected.saturation_axes

    sweep = advisor.advise_regimes(preset_slug, "tpu7x")
    assert sweep.saturation_parallelism is not None
    assert sweep.saturation_parallelism.dp == expected.saturation_dp
    assert sweep.prefill_parallelism is not None
    assert sweep.prefill_parallelism.pp == expected.prefill_pp
    assert (
        sweep.prefill_parallelism.host_table_hbm_overrides
        == expected.prefill_host_table_overrides
    )

    prefill_window = next(
        entry
        for entry in sweep.regimes
        if entry.label == f"Preset Prefill Window (W={expected.prefill_window})"
    )
    assert prefill_window.hbm_fits is True
    assert (
        prefill_window.workload["host_table_hbm_overrides"]
        == expected.prefill_host_table_overrides
    )

    saturation_entry = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Saturated")
    )
    assert saturation_entry.workload["batch"] == constants.SATURATION_BATCH_CAP

    exit_code = advisor.main(list(expected.cli_args))
    assert exit_code == 0
    cli_payload = json.loads(capsys.readouterr().out)
    api_report = advisor.advise(preset_slug, expected.cli_workload, "tpu7x")
    assert cli_payload == json.loads(json.dumps(api_report.to_dict()))

    sweep_exit_code = advisor.main(["--model", preset_slug, "--regime-sweep", "--json"])
    assert sweep_exit_code == 0
    sweep_cli_payload = json.loads(capsys.readouterr().out)
    assert sweep_cli_payload == json.loads(json.dumps(sweep.to_dict()))


def test_qwen38_lowrank_hc_and_ple_host_table_specs() -> None:
    """Verify Qwen3.8-Flash-Next low-rank HC and PLE host-table specifications."""
    text_config = _load_snapshot_text_config("qwen3.8-flash-next")
    preset = models.resolve_model_profile("qwen3.8-flash-next")
    expected_hc_streams = _require_int(text_config, "hc_count")
    expected_hc_lowrank_dim = _require_int(text_config, "hc_lowrank")
    expected_hc_total_params = _expected_lowrank_hc_total_params(text_config)

    assert preset.hyper_connection is not None
    assert preset.hyper_connection.kind == "lowrank"
    assert preset.hyper_connection.num_streams == expected_hc_streams
    assert preset.hyper_connection.lowrank_dim == expected_hc_lowrank_dim
    assert preset.hyper_connection.has_final_mixer is True
    assert models.hyper_connection_total_params(preset) == expected_hc_total_params

    ple_layer_ids = text_config["ple_layer_ids"]
    assert isinstance(ple_layer_ids, list)
    # Convert 1-based HF ple_layer_ids to 0-based layer indices.
    expected_ple_layer_indices = tuple(
        sorted(int(layer_id) - 1 for layer_id in ple_layer_ids)
    )
    hidden_size = _require_int(text_config, "hidden_size")
    ple_embed_dim = _require_int(text_config, "ple_embed_dim")
    ple_conv_kernel_size = _require_int(text_config, "ple_conv_kernel_size")
    ngram_size = _require_int(text_config, "ngram_size")
    model_dtype_bytes = int(
        constants.DTYPE_BYTES[constants.canonical_kv_dtype(str(text_config["dtype"]))]
    )
    expected_ple_total_bytes = _derive_ple_table_bytes(text_config)
    # One INT8-quantized embedding vector (1 B/elem) per token per PLE layer.
    expected_ple_h2d_bytes = float(len(expected_ple_layer_indices) * ple_embed_dim)
    # Conv history (kernel - 1) * ngram_size vectors plus (ngram_size - 1) int32 IDs.
    expected_ple_state_bytes = len(expected_ple_layer_indices) * (
        (ple_conv_kernel_size - 1)
        * ngram_size
        * hidden_size
        * expected_hc_streams
        * model_dtype_bytes
        + (ngram_size - 1) * constants.INT32_BYTES
    )
    # Key proj (hc_streams * hidden_size -> ple_embed_dim) plus value proj back.
    expected_ple_dense_proj_params = (
        len(expected_ple_layer_indices)
        * (expected_hc_streams + 1)
        * hidden_size
        * ple_embed_dim
    )

    assert len(preset.host_tables) == 1
    ple_table = preset.host_tables[0]
    assert ple_table.name == "ple"
    assert ple_table.layers == expected_ple_layer_indices
    assert ple_table.hbm_resident is True
    assert ple_table.shard_axis == "tp"
    assert ple_table.replicated_projection is True
    assert ple_table.table_bytes_total == expected_ple_total_bytes
    assert ple_table.h2d_bytes_per_token == expected_ple_h2d_bytes
    assert ple_table.state_bytes_per_request == expected_ple_state_bytes
    assert ple_table.dense_proj_params == expected_ple_dense_proj_params


def test_qwen38_pp8_prefill_ple_offload_fits_hbm() -> None:
    """Verify PP8 prefill preset offloads PLE to CPU so per-rank HBM fits cleanly."""
    text_config = _load_snapshot_text_config("qwen3.8-flash-next")
    preset = models.resolve_model_profile("qwen3.8-flash-next")
    deployment = models.DEPLOYMENT_PRESETS["qwen3.8-flash-next"]
    assert deployment.prefill.tp == 1
    assert deployment.prefill.ep == 1

    base_prefill = advisor.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=8192,
        tp=deployment.prefill.tp,
        ep=deployment.prefill.ep,
        pp=deployment.prefill.pp,
    )
    resident_ple_workload = replace(
        base_prefill, host_table_hbm_overrides=(("ple", True),)
    )
    offload_ple_workload = replace(
        base_prefill,
        host_table_hbm_overrides=deployment.prefill.host_table_hbm_overrides,
    )

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    v6e_chip = advisor.resolve_chip_spec("v6e")

    resident_tpu7x_report = advisor.advise(preset, resident_ple_workload, tpu7x_chip)
    offload_tpu7x_report = advisor.advise(preset, offload_ple_workload, tpu7x_chip)
    expected_ple_gb = _derive_ple_table_bytes(text_config) / BYTES_PER_GB
    assert (
        resident_tpu7x_report.hbm_used_gb - offload_tpu7x_report.hbm_used_gb
    ) == pytest.approx(expected_ple_gb, abs=_hbm_diff_tolerance_gb())
    assert offload_tpu7x_report.hbm_fits is True
    assert offload_tpu7x_report.hbm_pool_overflow is False
    assert "fusion_break" in scope_by_name(offload_tpu7x_report, "whole_step").blockers
    assert (
        "fusion_break"
        not in scope_by_name(resident_tpu7x_report, "whole_step").blockers
    )

    resident_v6e_report = advisor.advise(preset, resident_ple_workload, v6e_chip)
    offload_v6e_report = advisor.advise(preset, offload_ple_workload, v6e_chip)
    assert resident_v6e_report.hbm_fits is False
    assert offload_v6e_report.hbm_fits is True


def _assert_qsa_dcp_kv_and_comm(
    preset: advisor.ModelProfile,
    tpu7x_chip: advisor.ChipSpec,
    base_workload: advisor.WorkloadSpec,
) -> None:
    """Assert DCP=4 shrinks HBM and adds derived gather-and-hop comm over DCP=1."""
    dcp1_report = advisor.advise(
        preset, replace(base_workload, dcp=1, context=CONTEXT_32K), tpu7x_chip
    )
    dcp4_report = advisor.advise(
        preset, replace(base_workload, dcp=DCP_4, context=CONTEXT_32K), tpu7x_chip
    )
    assert dcp4_report.hbm_used_gb < dcp1_report.hbm_used_gb
    dcp1_comm_us = scope_by_name(dcp1_report, "per_op").comm_us
    dcp4_comm_us = scope_by_name(dcp4_report, "per_op").comm_us
    assert dcp4_comm_us > dcp1_comm_us

    nh_local = math.ceil(preset.num_attention_heads / TP_EP_8)
    bytes_per_head_tok = float(constants.BF16_BYTES) * preset.head_dim + float(
        constants.FP32_BYTES
    ) * (preset.head_dim + constants.LSE_SCALARS_PER_HEAD)
    dcp_wire_bytes = (
        preset.num_attention_layers
        * (DCP_4 - 1)
        * BATCH_8
        * nh_local
        * bytes_per_head_tok
    )
    dcp_hops = round(math.log2(DCP_4))
    dcp_step_hops = (
        preset.num_attention_layers
        * constants.DCP_COLLECTIVES_PER_ATTN_LAYER
        * dcp_hops
    )
    # Non-DSA DCP gather sends Q/O/LSE bytes over egress ICI across log2(DCP) hops.
    expected_dcp_comm_delta_us = (
        dcp_wire_bytes / tpu7x_chip.ici_egress_bw_bytes_per_s
        + dcp_step_hops * tpu7x_chip.collective_latency_s
    ) * verdict.MICROSECONDS_PER_SECOND
    assert (dcp4_comm_us - dcp1_comm_us) == pytest.approx(
        expected_dcp_comm_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )


def _assert_sparse_saturation_slopes(
    preset: advisor.ModelProfile,
    *,
    indexer_width: float,
) -> None:
    """Assert analytical sparse pre/post-saturation slope ratio and dense control."""
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    select_tokens = sparse_attn.select_tokens
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    fast_io_chip = replace(
        tpu7x_chip,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        vector_f32_ops_per_s=UNBOUNDED_RATE,
    )
    saturation_base_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        tp=TP_EP_8,
        ep=TP_EP_8,
        dispatch_regime="zero_floor",
        op_overhead_us=0.0,
    )

    def _per_op_compute_us(profile: advisor.ModelProfile, context_len: int) -> float:
        """Evaluate per_op attention-dominated compute latency at context_len."""
        return scope_by_name(
            advisor.advise(
                profile,
                replace(saturation_base_workload, context=context_len),
                fast_io_chip,
            ),
            "per_op",
        ).compute_us

    compute_at_context_1 = _per_op_compute_us(preset, 1)
    compute_at_saturation = _per_op_compute_us(preset, select_tokens)
    compute_at_32k = _per_op_compute_us(preset, CONTEXT_32K)
    compute_at_128k = _per_op_compute_us(preset, CONTEXT_128K)
    pre_saturation_slope = (compute_at_saturation - compute_at_context_1) / (
        select_tokens - 1
    )
    post_saturation_slope = (compute_at_32k - compute_at_saturation) / (
        CONTEXT_32K - select_tokens
    )
    high_context_slope = (compute_at_128k - compute_at_32k) / (
        CONTEXT_128K - CONTEXT_32K
    )
    # Two 2-decimal rounded us readings differ by at most 2 * ROUND_HALF_UNIT_US.
    diff_compute_tol_us = 2.0 * ROUND_HALF_UNIT_US
    pre_slope_error = diff_compute_tol_us / (select_tokens - 1)
    post_slope_error = diff_compute_tol_us / (CONTEXT_32K - select_tokens)
    high_slope_error = diff_compute_tol_us / (CONTEXT_128K - CONTEXT_32K)
    assert post_saturation_slope > 0.0
    assert post_saturation_slope == pytest.approx(
        high_context_slope, abs=post_slope_error + high_slope_error
    )

    attention_width = 2.0 * (preset.num_attention_heads / TP_EP_8) * preset.head_dim
    # Pre-saturation pays attention dot + indexer; post-saturation drops attention.
    expected_slope_ratio = indexer_width / (attention_width + indexer_width)
    # Propagate numerator bounds: |(post - post*) - r*(pre - pre*)| / pre.
    slope_ratio_tolerance = (
        post_slope_error + expected_slope_ratio * pre_slope_error
    ) / pre_saturation_slope
    assert (post_saturation_slope / pre_saturation_slope) == pytest.approx(
        expected_slope_ratio, abs=slope_ratio_tolerance
    )

    sparse_kind = sparse_attn.kind
    profile_without_sparse = models.finalize_model_profile(
        replace(preset, sparse_attn=None, layer_families=())
    )
    assert "gqa" in profile_without_sparse.layer_families
    assert sparse_kind not in profile_without_sparse.layer_families
    dense_compute_at_context_1 = _per_op_compute_us(profile_without_sparse, 1)
    dense_compute_at_saturation = _per_op_compute_us(
        profile_without_sparse, select_tokens
    )
    dense_compute_at_32k = _per_op_compute_us(profile_without_sparse, CONTEXT_32K)
    dense_pre_saturation_slope = (
        dense_compute_at_saturation - dense_compute_at_context_1
    ) / (select_tokens - 1)
    dense_post_saturation_slope = (
        dense_compute_at_32k - dense_compute_at_saturation
    ) / (CONTEXT_32K - select_tokens)
    dense_ratio_tolerance = (
        post_slope_error + 1.0 * pre_slope_error
    ) / dense_pre_saturation_slope
    assert (dense_post_saturation_slope / dense_pre_saturation_slope) == pytest.approx(
        1.0, abs=dense_ratio_tolerance
    )


def test_qwen38_qsa_attention_saturation_and_dcp() -> None:
    """Verify QSA sparse saturation slope, negative control, and DCP KV sharding."""
    text_config = _load_snapshot_text_config("qwen3.8-flash-next")
    qsa_select_tokens = _expected_qsa_select_tokens(text_config)
    preset = models.resolve_model_profile("qwen3.8-flash-next")
    assert "qsa" in preset.layer_families
    assert "dsa" not in preset.layer_families
    assert preset.sparse_attn is not None
    assert preset.sparse_attn.select_tokens == qsa_select_tokens

    indexer_width = (
        preset.sparse_attn.index_heads
        * preset.sparse_attn.index_dim
        / preset.sparse_attn.index_compress_ratio
    )
    _assert_sparse_saturation_slopes(preset, indexer_width=indexer_width)

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    base_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        tp=TP_EP_8,
        ep=TP_EP_8,
        dispatch_regime="zero_floor",
        op_overhead_us=0.0,
    )
    _assert_qsa_dcp_kv_and_comm(preset, tpu7x_chip, base_workload)


def test_qwen38_lowrank_hc_and_decode_ple_residency() -> None:
    """Verify low-rank HC params/VMEM and decode PLE HBM residency vs offload."""
    text_config = _load_snapshot_text_config("qwen3.8-flash-next")
    expected_hc_total_params = _expected_lowrank_hc_total_params(text_config)
    expected_ple_total_bytes = _derive_ple_table_bytes(text_config)
    preset = models.resolve_model_profile("qwen3.8-flash-next")
    profile_without_hc = models.finalize_model_profile(
        replace(preset, layer_families=(), hyper_connection=None, residual_streams=1)
    )
    assert (
        roofline.compute_decoder_param_count(preset)
        - roofline.compute_decoder_param_count(profile_without_hc)
        == expected_hc_total_params
    )

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    resident_ple_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        context=CONTEXT_4K,
        tp=TP_EP_8,
        ep=TP_EP_8,
        dcp=DCP_4,
    )
    assert (
        vmem.compute_per_token_vmem_bytes(preset, resident_ple_workload)[
            "residual_buffer_bytes"
        ]
        > vmem.compute_per_token_vmem_bytes(profile_without_hc, resident_ple_workload)[
            "residual_buffer_bytes"
        ]
    )

    offload_ple_workload = replace(
        resident_ple_workload, host_table_hbm_overrides=(("ple", False),)
    )
    resident_ple_report = advisor.advise(preset, resident_ple_workload, tpu7x_chip)
    offload_ple_report = advisor.advise(preset, offload_ple_workload, tpu7x_chip)

    resident_whole_step = scope_by_name(resident_ple_report, "whole_step")
    offload_whole_step = scope_by_name(offload_ple_report, "whole_step")
    assert resident_whole_step.feasible is True
    assert "fusion_break" not in resident_whole_step.blockers
    assert offload_whole_step.feasible is False
    assert "fusion_break" in offload_whole_step.blockers

    # One interior PLE break splits the layer stack into len(layers) + 1 groups.
    expected_layer_groups = len(preset.host_tables[0].layers) + 1
    assert (
        scope_by_name(offload_ple_report, "layer_group").ops_per_step
        == expected_layer_groups
    )

    expected_tp8_ple_gb = expected_ple_total_bytes / (TP_EP_8 * BYTES_PER_GB)
    assert (
        resident_ple_report.hbm_used_gb - offload_ple_report.hbm_used_gb
    ) == pytest.approx(expected_tp8_ple_gb, abs=_hbm_diff_tolerance_gb())


def _expected_deepseek_v41_attn_params(
    text_config: Mapping[str, object],
    tp_ranks: int,
) -> int:
    """Derive grouped O-LoRA and shared-MQA attention parameters from snapshot."""
    hidden_size = _require_int(text_config, "hidden_size")
    num_heads = _require_int(text_config, "num_attention_heads")
    num_kv_heads = _require_int(text_config, "num_key_value_heads")
    head_dim = _require_int(text_config, "head_dim")
    q_lora_rank = _require_int(text_config, "q_lora_rank")
    o_lora_rank = _require_int(text_config, "o_lora_rank")
    o_groups = _require_int(text_config, "o_groups")
    local_q_dim = (num_heads // tp_ranks) * head_dim
    # Q_a + Q_b + shared-MQA KV (kv_head=1 replicated) + O_a + grouped O_b.
    return (
        hidden_size * q_lora_rank
        + q_lora_rank * local_q_dim
        + hidden_size * num_kv_heads * head_dim
        + local_q_dim * o_lora_rank
        + hidden_size * math.ceil(o_groups * o_lora_rank / tp_ranks)
    )


def _expected_mhc_total_params(text_config: Mapping[str, object]) -> int:
    """Derive Manifold-Constrained Hyper-Connection parameter total from snapshot."""
    num_layers = _require_int(text_config, "num_hidden_layers")
    hidden_size = _require_int(text_config, "hidden_size")
    hc_streams = _require_int(text_config, "hc_mult")
    per_sublayer = (hc_streams**2 + constants.MHC_DYNAMIC_PROJ_TERMS * hc_streams) * (
        hc_streams * hidden_size
    )
    return num_layers * constants.SUBLAYER_BOUNDARIES_PER_LAYER * per_sublayer


def _expected_engram_geometry(
    text_config: Mapping[str, object],
) -> tuple[tuple[int, ...], list[int], float]:
    """Derive Engram layer IDs, table byte sizes, and per-table H2D bytes."""
    raw_layers = text_config["engram_layer_ids"]
    raw_counts = text_config["engram_num_embeddings"]
    assert isinstance(raw_layers, list)
    assert isinstance(raw_counts, list)
    layer_ids = tuple(int(layer_id) for layer_id in raw_layers)
    ngram_orders = _require_int(text_config, "engram_max_ngram_size") - 1
    engram_heads = _require_int(text_config, "engram_n_heads")
    engram_head_dim = _require_int(text_config, "engram_head_dim")
    # 1 B/elem plus 1 B scale per ENGRAM_SCALE_BLOCK_SIZE (32) elements.
    row_bytes = (
        engram_head_dim * (constants.ENGRAM_SCALE_BLOCK_SIZE + 1)
    ) // constants.ENGRAM_SCALE_BLOCK_SIZE
    table_bytes = [int(count) * row_bytes for count in raw_counts]
    per_table_h2d_bytes = float(
        ngram_orders
        * engram_heads
        * engram_head_dim
        * (1.0 + 1.0 / constants.ENGRAM_SCALE_BLOCK_SIZE)
    )
    return layer_ids, table_bytes, per_table_h2d_bytes


def _expected_csa_linear_rate_bytes(
    text_config: Mapping[str, object],
    kv_bytes_per_elem: float,
) -> float:
    """Derive per-token per-request CSA linear KV + index rate from snapshot."""
    kv_sources = text_config["kv_source_layer_ids"]
    index_sources = text_config["index_source_layer_ids"]
    compress_ratios = text_config["compress_ratios"]
    assert isinstance(kv_sources, list)
    assert isinstance(index_sources, list)
    assert isinstance(compress_ratios, list)
    num_kv_heads = _require_int(text_config, "num_key_value_heads")
    head_dim = _require_int(text_config, "head_dim")
    index_head_dim = _require_int(text_config, "index_head_dim")
    # Shared-MQA KV owners store 1 head * head_dim in kv_dtype + 4 B overhead.
    kv_rate = sum(
        (num_kv_heads * head_dim * kv_bytes_per_elem + constants.WORD_ALIGN_BYTES)
        / int(compress_ratios[int(layer_id)])
        for layer_id in kv_sources
    )
    # Index owners store 1 FP8 byte/elem + 4 B overhead regardless of kv_dtype.
    index_rate = sum(
        (index_head_dim * 1.0 + constants.WORD_ALIGN_BYTES)
        / int(compress_ratios[int(layer_id)])
        for layer_id in index_sources
    )
    return kv_rate + index_rate


def test_dsv41_engram_wkv_params_max_scan_and_hbm_unblocks_decode_whole_step() -> None:
    """Verify Engram params, scan caps, decode whole-step unblock, and CSA kv_dtype."""
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    text_config = _load_snapshot_text_config("deepseek-v4.1-flash")

    ngram_orders = _require_int(text_config, "engram_max_ngram_size") - 1
    engram_heads = _require_int(text_config, "engram_n_heads")
    engram_head_dim = _require_int(text_config, "engram_head_dim")
    expected_engram_proj_per_table = (
        ngram_orders
        * engram_heads
        * engram_head_dim
        * (preset.residual_streams + 1)
        * preset.hidden_size
    )
    engram_layers, engram_table_bytes, _ = _expected_engram_geometry(text_config)
    expected_engram_proj_total = len(engram_layers) * expected_engram_proj_per_table
    assert len(preset.host_tables) == len(engram_layers)
    assert all(
        host_table.dense_proj_params == expected_engram_proj_per_table
        for host_table in preset.host_tables
    )
    assert (
        sum(host_table.dense_proj_params for host_table in preset.host_tables)
        == expected_engram_proj_total
    )
    assert (
        roofline.compute_decoder_param_count(preset)
        - roofline.compute_decoder_param_count(replace(preset, host_tables=()))
        == expected_engram_proj_total
    )

    assert preset.sparse_attn is not None
    assert all(owner.elem_bytes is None for owner in preset.sparse_attn.kv_owners)
    assert all(owner.elem_bytes == 1.0 for owner in preset.sparse_attn.index_owners)

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    decode_cpu_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        context=CONTEXT_32K,
        tp=1,
        dp=DP_8,
        ep=EP_8,
        dispatch_regime="zero_floor",
        op_overhead_us=0.0,
    )
    cpu_report = advisor.advise(preset, decode_cpu_workload, tpu7x_chip)
    cpu_whole_step = scope_by_name(cpu_report, "whole_step")
    assert cpu_whole_step.feasible is False
    assert "fusion_break" in cpu_whole_step.blockers
    assert cpu_report.recommended_scope == "layer_group"

    decode_hbm_workload = replace(
        decode_cpu_workload,
        host_table_hbm_overrides=(("engram_l1", True), ("engram_l14", True)),
    )
    hbm_report = advisor.advise(preset, decode_hbm_workload, tpu7x_chip)
    hbm_whole_step = scope_by_name(hbm_report, "whole_step")
    assert hbm_whole_step.feasible is True
    assert "fusion_break" not in hbm_whole_step.blockers
    assert hbm_report.recommended_scope == "whole_step"
    assert hbm_report.hbm_fits is True
    expected_engram_hbm_delta_gb = sum(engram_table_bytes) / (DP_8 * BYTES_PER_GB)
    assert (hbm_report.hbm_used_gb - cpu_report.hbm_used_gb) == pytest.approx(
        expected_engram_hbm_delta_gb, abs=_hbm_diff_tolerance_gb()
    )

    candidate_source_layer = _require_int(text_config, "candidate_source_layer_id")
    expected_candidate_scan_cap = _require_int(
        text_config, "candidate_topk_blocks"
    ) * _require_int(text_config, "candidate_block_size")
    index_source_layers = text_config["index_source_layer_ids"]
    assert isinstance(index_source_layers, list)
    expected_capped_count = sum(
        1 for layer_id in index_source_layers if int(layer_id) > candidate_source_layer
    )
    uncapped_index_owners = tuple(
        replace(owner, max_scan_records=None)
        for owner in preset.sparse_attn.index_owners
    )
    uncapped_profile = models.finalize_model_profile(
        replace(
            preset,
            sparse_attn=replace(preset.sparse_attn, index_owners=uncapped_index_owners),
        )
    )
    capped_owners = [
        owner.max_scan_records
        for owner in preset.sparse_attn.index_owners
        if owner.max_scan_records is not None
    ]
    assert capped_owners == [expected_candidate_scan_cap] * expected_capped_count

    at_cap_workload = replace(decode_cpu_workload, context=expected_candidate_scan_cap)
    assert (
        scope_by_name(
            advisor.advise(preset, at_cap_workload, tpu7x_chip), "per_op"
        ).hbm_us
        == scope_by_name(
            advisor.advise(uncapped_profile, at_cap_workload, tpu7x_chip), "per_op"
        ).hbm_us
    )
    capped_32k_per_op = scope_by_name(cpu_report, "per_op")
    uncapped_32k_per_op = scope_by_name(
        advisor.advise(uncapped_profile, decode_cpu_workload, tpu7x_chip), "per_op"
    )
    assert capped_32k_per_op.hbm_us < uncapped_32k_per_op.hbm_us

    bf16_kv_profile = models.resolve_model_profile(
        "deepseek-v4.1-flash", kv_dtype="bf16"
    )
    bf16_kv_report = advisor.advise(bf16_kv_profile, decode_cpu_workload, tpu7x_chip)
    assert bf16_kv_report.hbm_used_gb > cpu_report.hbm_used_gb
    assert scope_by_name(bf16_kv_report, "per_op").hbm_us > capped_32k_per_op.hbm_us


def test_deepseek_v41_grouped_o_lora_ced_and_decoder_param_math() -> None:
    """Verify DeepSeek-V4.1-Flash grouped O-LoRA, CED, decoder params, and MXFP4 HBM."""
    text_config = _load_snapshot_text_config("deepseek-v4.1-flash")
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    num_layers = _require_int(text_config, "num_hidden_layers")
    hidden_size = _require_int(text_config, "hidden_size")
    num_experts = _require_int(text_config, "n_routed_experts")
    moe_inter = _require_int(text_config, "moe_intermediate_size")
    shared_inter = _require_int(text_config, "n_shared_experts") * moe_inter
    index_heads = _require_int(text_config, "index_n_heads")
    index_dim = _require_int(text_config, "index_head_dim")
    q_lora_rank = _require_int(text_config, "q_lora_rank")
    index_owners = text_config["index_source_layer_ids"]
    engram_layers, _, _ = _expected_engram_geometry(text_config)
    assert isinstance(index_owners, list)
    half_depth_divisor = 2
    assert preset.ced_boundary == num_layers // half_depth_divisor
    assert preset.residual_streams == _require_int(text_config, "hc_mult")

    expected_attn_tp1 = _expected_deepseek_v41_attn_params(text_config, 1)
    expected_attn_tp8 = _expected_deepseek_v41_attn_params(text_config, TP_EP_8)
    assert roofline.compute_attention_params(preset, 1, 1)[3] == expected_attn_tp1
    assert roofline.compute_attention_params(preset, TP_EP_8, 1)[3] == expected_attn_tp8

    swiglu_matrices = 3
    engram_orders = _require_int(text_config, "engram_max_ngram_size") - 1
    engram_heads = _require_int(text_config, "engram_n_heads")
    engram_head_dim = _require_int(text_config, "engram_head_dim")
    engram_proj_params = (
        len(engram_layers)
        * engram_orders
        * engram_heads
        * engram_head_dim
        * (preset.residual_streams + 1)
        * hidden_size
    )
    expected_decoder_params = (
        num_layers
        * (
            expected_attn_tp1
            + index_heads * index_dim * q_lora_rank
            + swiglu_matrices * hidden_size * shared_inter
            + num_experts * swiglu_matrices * hidden_size * moe_inter
            + hidden_size * num_experts
        )
        + len(index_owners) * hidden_size * (index_dim + index_heads)
        + _expected_mhc_total_params(text_config)
        + engram_proj_params
    )
    assert roofline.compute_decoder_param_count(preset) == expected_decoder_params

    # Verify MXFP4 routed-expert HBM bytes via advisor.advise against bf16 and fp8.
    probe_workload = advisor.WorkloadSpec(
        phase="decode", batch=BATCH_8, context=CONTEXT_4K, tp=1, dp=DP_8, ep=EP_8
    )
    mxfp4_report = advisor.advise(preset, probe_workload, "tpu7x")
    bf16_report = advisor.advise(
        models.resolve_model_profile("deepseek-v4.1-flash", expert_dtype="bf16"),
        probe_workload,
        "tpu7x",
    )
    fp8_report = advisor.advise(
        models.resolve_model_profile("deepseek-v4.1-flash", expert_dtype="fp8"),
        probe_workload,
        "tpu7x",
    )
    routed_params_per_rank = (
        num_layers * (num_experts // EP_8) * swiglu_matrices * hidden_size * moe_inter
    )
    bf16_delta_gb = (
        routed_params_per_rank
        * (constants.DTYPE_BYTES["bf16"] - constants.DTYPE_BYTES["mxfp4"])
        / BYTES_PER_GB
    )
    fp8_delta_gb = (
        routed_params_per_rank
        * (constants.DTYPE_BYTES["fp8"] - constants.DTYPE_BYTES["mxfp4"])
        / BYTES_PER_GB
    )
    assert (bf16_report.hbm_used_gb - mxfp4_report.hbm_used_gb) == pytest.approx(
        bf16_delta_gb, abs=_hbm_diff_tolerance_gb()
    )
    assert (fp8_report.hbm_used_gb - mxfp4_report.hbm_used_gb) == pytest.approx(
        fp8_delta_gb, abs=_hbm_diff_tolerance_gb()
    )


def test_deepseek_v41_sweep_uses_ced_execution_and_csa_rejects_dcp_gt_1() -> None:
    """Verify DeepSeek-V4.1-Flash sweeps propagate CED and CSA rejects dcp > 1."""
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    deployment = models.DEPLOYMENT_PRESETS["deepseek-v4.1-flash"]
    assert (
        deployment.decode.tp,
        deployment.decode.dp,
        deployment.decode.ep,
        deployment.decode.spec_tokens,
        deployment.decode.execution,
    ) == (1, DP_8, EP_8, SPEC_TOKENS_5, "ced")
    assert (
        deployment.prefill.tp,
        deployment.prefill.dp,
        deployment.prefill.ep,
        deployment.prefill.execution,
    ) == (1, DP_8, EP_8, "ced")
    assert deployment.saturation is not None
    assert (
        deployment.saturation.tp,
        deployment.saturation.dp,
        deployment.saturation.ep,
        deployment.saturation.execution,
    ) == (1, DP_8, EP_8, "ced")
    assert deployment.prefill_windows == (PREFILL_WINDOW_1K,)

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(preset, tpu7x_chip)
    assert sweep.parallelism.execution == "ced"
    assert sweep.prefill_parallelism is not None
    assert sweep.prefill_parallelism.execution == "ced"
    assert sweep.saturation_parallelism is not None
    assert sweep.saturation_parallelism.execution == "ced"
    assert all(entry.workload["execution"] == "ced" for entry in sweep.regimes)

    prefill_window = next(
        entry
        for entry in sweep.regimes
        if entry.label == f"Preset Prefill Window (W={PREFILL_WINDOW_1K})"
    )
    assert prefill_window.hbm_fits is True
    full_prefill = advisor.advise(
        preset,
        advisor.WorkloadSpec(
            phase="prefill",
            batch=DP_8,
            isl=PREFILL_WINDOW_1K,
            osl=constants.DEFAULT_PREFILL_OSL,
            chunk_size=PREFILL_WINDOW_1K,
            tp=1,
            dp=DP_8,
            ep=EP_8,
            execution="full",
            moe_mode="grouped_on_chip",
            moe_mode_explicit=True,
        ),
        tpu7x_chip,
    )
    ced_per_op_scope = next(
        scope_entry
        for scope_entry in prefill_window.scopes
        if scope_entry["scope"] == "per_op"
    )
    assert (
        float(str(ced_per_op_scope["step_bound_us"]))
        < scope_by_name(full_prefill, "per_op").step_bound_us
    )

    unsupported_dcp_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        context=CONTEXT_4K,
        tp=DCP_4,
        dp=2,
        ep=EP_8,
        dcp=DCP_4,
    )
    reasons, has_hard = vmem.collect_validation_reasons(
        preset, unsupported_dcp_workload, tpu7x_chip
    )
    assert has_hard is True
    assert "csa_dcp_unsupported" in reasons
    with pytest.raises(errors.MegakernelConfigError, match="csa_dcp_unsupported"):
        vmem.validate_advise_inputs(preset, unsupported_dcp_workload, tpu7x_chip)
    with pytest.raises(errors.MegakernelConfigError, match="csa_dcp_unsupported"):
        advisor.evaluate_scopes(preset, unsupported_dcp_workload, tpu7x_chip)
    with pytest.raises(errors.MegakernelConfigError, match="csa_dcp_unsupported"):
        advisor.advise(preset, unsupported_dcp_workload, tpu7x_chip)


def _assert_csa_advise_kv_and_swa_scaling(
    preset: advisor.ModelProfile,
    text_config: Mapping[str, object],
    tpu7x_chip: advisor.ChipSpec,
) -> None:
    """Assert `advise` `hbm_used_gb` scales by linear KV rate and caps SWA at window."""
    num_layers = _require_int(text_config, "num_hidden_layers")
    num_kv_heads = _require_int(text_config, "num_key_value_heads")
    head_dim = _require_int(text_config, "head_dim")
    sliding_window = _require_int(text_config, "sliding_window")
    fp8_bytes = constants.DTYPE_BYTES[constants.canonical_kv_dtype(preset.kv_dtype)]
    bf16_bytes = constants.DTYPE_BYTES["bf16"]
    linear_rate_fp8 = _expected_csa_linear_rate_bytes(text_config, fp8_bytes)
    linear_rate_bf16 = _expected_csa_linear_rate_bytes(text_config, bf16_bytes)
    # SWA caches shared-MQA BF16 window tokens across all layers up to sliding_window.
    swa_rate_per_tok = float(
        num_layers * num_kv_heads * head_dim * constants.BF16_BYTES
    )

    below_window_ctx = sliding_window // 2
    batch_local = 512 // DP_8
    base_kv_workload = advisor.WorkloadSpec(
        phase="decode", batch=512, tp=1, dp=DP_8, ep=EP_8
    )
    hbm_below = advisor.advise(
        preset, replace(base_kv_workload, context=below_window_ctx), tpu7x_chip
    ).hbm_used_gb
    hbm_at_window = advisor.advise(
        preset, replace(base_kv_workload, context=sliding_window), tpu7x_chip
    ).hbm_used_gb
    hbm_high = advisor.advise(
        preset, replace(base_kv_workload, context=CONTEXT_64K), tpu7x_chip
    ).hbm_used_gb
    expected_below_delta_gb = (
        batch_local
        * (sliding_window - below_window_ctx)
        * (swa_rate_per_tok + linear_rate_fp8)
        / BYTES_PER_GB
    )
    expected_above_delta_gb = (
        batch_local * (CONTEXT_64K - sliding_window) * linear_rate_fp8 / BYTES_PER_GB
    )
    assert (hbm_at_window - hbm_below) == pytest.approx(
        expected_below_delta_gb, abs=_hbm_diff_tolerance_gb()
    )
    assert (hbm_high - hbm_at_window) == pytest.approx(
        expected_above_delta_gb, abs=_hbm_diff_tolerance_gb()
    )

    bf16_preset = models.resolve_model_profile("deepseek-v4.1-flash", kv_dtype="bf16")
    hbm_bf16_window = advisor.advise(
        bf16_preset, replace(base_kv_workload, context=sliding_window), tpu7x_chip
    ).hbm_used_gb
    hbm_bf16_high = advisor.advise(
        bf16_preset, replace(base_kv_workload, context=CONTEXT_64K), tpu7x_chip
    ).hbm_used_gb
    expected_bf16_above_delta_gb = (
        batch_local * (CONTEXT_64K - sliding_window) * linear_rate_bf16 / BYTES_PER_GB
    )
    assert (hbm_bf16_high - hbm_bf16_window) == pytest.approx(
        expected_bf16_above_delta_gb, abs=_hbm_diff_tolerance_gb()
    )


def test_deepseek_v41_csa_owners_and_mhc_sinkhorn() -> None:
    """Verify CSA2 owner conservation, HBM scaling, and mHC Sinkhorn math."""
    text_config = _load_snapshot_text_config("deepseek-v4.1-flash")
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    assert "csa" in preset.layer_families
    assert "mhc" in preset.layer_families
    assert "dsa" not in preset.layer_families
    assert models.has_dsa_profile(preset) is False

    num_layers = _require_int(text_config, "num_hidden_layers")
    num_kv_heads = _require_int(text_config, "num_key_value_heads")
    head_dim = _require_int(text_config, "head_dim")
    sliding_window = _require_int(text_config, "sliding_window")
    compress_ratios = text_config["compress_ratios"]
    kv_sources = text_config["kv_source_layer_ids"]
    index_sources = text_config["index_source_layer_ids"]
    assert isinstance(compress_ratios, list)
    assert isinstance(kv_sources, list)
    assert isinstance(index_sources, list)
    # 3 compressed KV owners keep 2-token FP32 RoPE ring states (2 * head_dim * 4 B).
    compressed_kv_owner_count = sum(
        1 for layer_id in kv_sources if int(compress_ratios[int(layer_id)]) > 1
    )
    expected_ring_bytes = (
        compressed_kv_owner_count * 2 * head_dim * constants.FP32_BYTES
    )
    candidate_source_layer = _require_int(text_config, "candidate_source_layer_id")
    expected_candidate_scan_cap = _require_int(
        text_config, "candidate_topk_blocks"
    ) * _require_int(text_config, "candidate_block_size")
    expected_capped_count = sum(
        1 for layer_id in index_sources if int(layer_id) > candidate_source_layer
    )

    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    assert sparse_attn.kind == "csa"
    assert sparse_attn.window_tokens == sliding_window
    assert sparse_attn.window_bytes_per_token == float(
        num_kv_heads * head_dim * constants.BF16_BYTES
    )
    assert len(sparse_attn.window_layers) == num_layers
    assert sparse_attn.shared_kv_mqa is True
    assert sparse_attn.kv_owner_ring_bytes_per_req == expected_ring_bytes
    assert len(sparse_attn.kv_owners) == len(kv_sources)
    assert len(sparse_attn.index_owners) == len(index_sources)
    capped_owners = [
        owner.max_scan_records
        for owner in sparse_attn.index_owners
        if owner.max_scan_records
    ]
    assert capped_owners == [expected_candidate_scan_cap] * expected_capped_count

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    _assert_csa_advise_kv_and_swa_scaling(preset, text_config, tpu7x_chip)

    expected_mhc_params = _expected_mhc_total_params(text_config)
    hyper_connection = preset.hyper_connection
    assert hyper_connection is not None
    assert hyper_connection.kind == "mhc"
    assert hyper_connection.num_streams == _require_int(text_config, "hc_mult")
    assert hyper_connection.sinkhorn_iters == _require_int(
        text_config, "hc_sinkhorn_iters"
    )
    assert models.hyper_connection_total_params(preset) == expected_mhc_params

    profile_without_hc = models.finalize_model_profile(
        replace(preset, layer_families=(), hyper_connection=None, residual_streams=1)
    )
    assert (
        roofline.compute_decoder_param_count(preset)
        - roofline.compute_decoder_param_count(profile_without_hc)
        == expected_mhc_params
    )

    fast_io_chip = replace(
        tpu7x_chip,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        bf16_flops_per_s=UNBOUNDED_RATE,
        fp8_flops_per_s=UNBOUNDED_RATE,
        int8_flops_per_s=UNBOUNDED_RATE,
    )
    workload = advisor.WorkloadSpec(
        phase="decode",
        batch=16,
        context=CONTEXT_4K,
        tp=1,
        dp=DP_8,
        ep=EP_8,
        dispatch_regime="zero_floor",
        op_overhead_us=0.0,
    )
    assert scope_by_name(
        advisor.advise(preset, workload, fast_io_chip), "per_op"
    ).compute_us > (
        scope_by_name(
            advisor.advise(profile_without_hc, workload, fast_io_chip), "per_op"
        ).compute_us
    )
    assert (
        vmem.compute_per_token_vmem_bytes(preset, workload)["residual_buffer_bytes"]
        > vmem.compute_per_token_vmem_bytes(profile_without_hc, workload)[
            "residual_buffer_bytes"
        ]
    )


def test_deepseek_v41_engram_hbm_first_and_ced_fusion_breaks() -> None:
    """Verify Engram CPU offload vs HBM-first override and CED half-depth break."""
    text_config = _load_snapshot_text_config("deepseek-v4.1-flash")
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    num_layers = _require_int(text_config, "num_hidden_layers")
    engram_layers, engram_table_bytes, per_table_h2d_bytes = _expected_engram_geometry(
        text_config
    )
    engram_l1_layer, engram_l14_layer = engram_layers
    engram_l1_bytes, engram_l14_bytes = engram_table_bytes
    engram_layer1_spec, engram_layer14_spec = preset.host_tables
    assert engram_layer1_spec.name == f"engram_l{engram_l1_layer}"
    assert engram_layer1_spec.layers == (engram_l1_layer,)
    assert engram_layer1_spec.table_bytes_total == engram_l1_bytes
    assert engram_layer1_spec.hbm_resident is False
    assert engram_layer1_spec.shard_axis == "dp_local"
    assert engram_layer14_spec.name == f"engram_l{engram_l14_layer}"
    assert engram_layer14_spec.layers == (engram_l14_layer,)
    assert engram_layer14_spec.table_bytes_total == engram_l14_bytes
    assert engram_layer14_spec.hbm_resident is False

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    cpu_offload_workload = advisor.WorkloadSpec(
        phase="decode", batch=BATCH_8, context=CONTEXT_4K, tp=1, dp=DP_8, ep=EP_8
    )
    hbm_first_table_workload = replace(
        cpu_offload_workload, host_table_hbm_overrides=(("engram_l1", True),)
    )

    cpu_h2d = sum(
        host_table.h2d_bytes_per_token
        for host_table in preset.host_tables
        if not vmem.effective_host_table_hbm_resident(host_table, cpu_offload_workload)
    )
    first_h2d = sum(
        host_table.h2d_bytes_per_token
        for host_table in preset.host_tables
        if not vmem.effective_host_table_hbm_resident(
            host_table, hbm_first_table_workload
        )
    )
    assert cpu_h2d == len(engram_layers) * per_table_h2d_bytes
    assert first_h2d == per_table_h2d_bytes

    expected_cpu_groups = (
        engram_l1_layer,
        engram_l14_layer - engram_l1_layer,
        num_layers - engram_l14_layer,
    )
    cpu_breaks = vmem.active_fusion_break_layers(preset, cpu_offload_workload)
    assert cpu_breaks == engram_layers
    assert (
        vmem.fusion_break_layer_groups(preset.num_layers, cpu_breaks)
        == expected_cpu_groups
    )
    remaining_breaks = (engram_l14_layer,)
    assert (
        vmem.active_fusion_break_layers(preset, hbm_first_table_workload)
        == remaining_breaks
    )

    cpu_offload_report = advisor.advise(preset, cpu_offload_workload, tpu7x_chip)
    hbm_first_table_report = advisor.advise(
        preset, hbm_first_table_workload, tpu7x_chip
    )
    expected_l1_rank_gb = engram_l1_bytes / (DP_8 * BYTES_PER_GB)
    assert (
        hbm_first_table_report.hbm_used_gb - cpu_offload_report.hbm_used_gb
    ) == pytest.approx(expected_l1_rank_gb, abs=_hbm_diff_tolerance_gb())
    assert (
        "fusion_break" in scope_by_name(hbm_first_table_report, "whole_step").blockers
    )
    assert scope_by_name(cpu_offload_report, "layer_group").ops_per_step == len(
        expected_cpu_groups
    )
    assert (
        scope_by_name(hbm_first_table_report, "layer_group").ops_per_step
        == len(remaining_breaks) + 1
    )

    half_depth_divisor = 2
    expected_ced_boundary = num_layers // half_depth_divisor
    prefill_full_workload = advisor.WorkloadSpec(
        phase="prefill",
        batch=BATCH_8,
        isl=PREFILL_WINDOW_1K,
        tp=1,
        dp=DP_8,
        ep=EP_8,
        execution="full",
    )
    prefill_ced_workload = replace(prefill_full_workload, execution="ced")
    assert expected_ced_boundary not in vmem.active_fusion_break_layers(
        preset, prefill_full_workload
    )
    assert expected_ced_boundary in vmem.active_fusion_break_layers(
        preset, prefill_ced_workload
    )


@dataclass(frozen=True)
class CoreReadinessCase:
    """Expected verify core-readiness blockers and optional scaling assertions."""

    workload: advisor.WorkloadSpec
    expected_blockers: tuple[str, ...]
    expected_active_tokens: int | None = None
    expected_recommended_scope: str | None = None
    expect_whole_step_faster: bool = False
    expect_whole_step_fusion_break: bool = False
    split_batch: int | None = None
    expect_dp_sweep_alignment: int | None = None


CORE_READINESS_CASES: dict[str, CoreReadinessCase] = {
    "qwen3.8-flash-next": CoreReadinessCase(
        workload=advisor.WorkloadSpec(
            phase="verify",
            batch=BATCH_8,
            spec_tokens=3,
            context=CONTEXT_4K,
            tp=TP_EP_8,
            ep=TP_EP_8,
            dcp=DCP_4,
        ),
        expected_blockers=("family_not_in_core", "kv_or_state_dtype_not_in_core"),
        expected_recommended_scope="whole_step",
        expect_whole_step_faster=True,
        split_batch=64,
    ),
    "deepseek-v4.1-flash": CoreReadinessCase(
        workload=advisor.WorkloadSpec(
            phase="verify",
            batch=BATCH_8,
            spec_tokens=SPEC_TOKENS_5,
            context=CONTEXT_4K,
            tp=1,
            dp=DP_8,
            ep=EP_8,
        ),
        expected_blockers=(
            "all_to_all_not_in_core",
            "family_not_in_core",
            "dtype_not_in_core",
        ),
        expected_active_tokens=SPEC_TOKENS_5 + 1,
        expected_recommended_scope="layer_group",
        expect_whole_step_fusion_break=True,
        expect_dp_sweep_alignment=DP_8,
    ),
}


@pytest.mark.parametrize(
    "preset_slug",
    [
        pytest.param("qwen3.8-flash-next", id="qwen38-fp32-gdn"),
        pytest.param("deepseek-v4.1-flash", id="deepseek-v41-dp8-rounding"),
    ],
)
def test_flash_verify_core_readiness_and_batch_scaling(preset_slug: str) -> None:
    """Verify Flash verify workloads separate physics scope from core limits."""
    preset = models.resolve_model_profile(preset_slug)
    case = CORE_READINESS_CASES[preset_slug]
    report_data = advisor.advise(preset, case.workload, "tpu7x")
    whole_step = scope_by_name(report_data, "whole_step")
    per_op = scope_by_name(report_data, "per_op")
    assert report_data.hbm_fits is True
    assert report_data.core_support == "outside_core_limits"
    assert report_data.core_ready is False
    assert report_data.core_ready_scope == "per_op"
    for expected_blocker in case.expected_blockers:
        assert expected_blocker in report_data.core_blockers
    if case.expected_active_tokens is not None:
        assert report_data.active_tokens == case.expected_active_tokens
    if case.expected_recommended_scope is not None:
        assert report_data.recommended_scope == case.expected_recommended_scope
    if case.expect_whole_step_faster:
        assert whole_step.step_achievable_us < per_op.step_achievable_us
    if case.expect_whole_step_fusion_break:
        assert "fusion_break" in whole_step.blockers

    if case.split_batch is not None:
        assert whole_step.num_vmem_splits == 1
        split_workload = replace(
            case.workload,
            batch=case.split_batch,
            max_rows_per_call=case.split_batch,
        )
        split_report = advisor.advise(preset, split_workload, "tpu7x")
        split_whole = scope_by_name(split_report, "whole_step")
        split_per_op = scope_by_name(split_report, "per_op")
        assert split_whole.num_vmem_splits > 1
        assert split_whole.step_achievable_us > split_per_op.step_achievable_us
        assert split_report.recommended_scope == "single_layer"

    if case.expect_dp_sweep_alignment is not None:
        sweep = advisor.advise_regimes(preset, "tpu7x")
        assert all(
            int(str(entry.workload["batch"])) % case.expect_dp_sweep_alignment == 0
            for entry in sweep.regimes
        )
        saturation_entry = next(
            entry
            for entry in sweep.regimes
            if entry.label.startswith("Decode Saturated")
        )
        assert saturation_entry.workload["batch"] == constants.SATURATION_BATCH_CAP


@pytest.mark.parametrize(
    ("preset_slug", "base_workload", "workload_key", "expected_value", "phase_filter"),
    [
        pytest.param(
            "qwen3.8-flash-next",
            advisor.WorkloadSpec(host_table_hbm_overrides=(("ple", True),)),
            "host_table_hbm_overrides",
            (("ple", True),),
            "prefill",
            id="qwen38-ple-hbm-override",
        ),
        pytest.param(
            "deepseek-v4.1-flash",
            advisor.WorkloadSpec(execution="full"),
            "execution",
            "full",
            None,
            id="deepseek-v41-full-execution",
        ),
    ],
)
def test_flash_advise_regimes_preserves_explicit_override(
    preset_slug: str,
    base_workload: advisor.WorkloadSpec,
    workload_key: str,
    expected_value: object,
    phase_filter: str | None,
) -> None:
    """Verify explicit workload overrides survive deployment preset routing."""
    sweep = advisor.advise_regimes(
        preset_slug,
        "tpu7x",
        options=advisor.RegimeSweepOptions(base_workload=base_workload),
    )
    assert sweep.prefill_parallelism is not None
    if workload_key == "execution":
        assert sweep.parallelism.execution == expected_value
        assert sweep.prefill_parallelism.execution == expected_value
        assert sweep.saturation_parallelism is not None
        assert sweep.saturation_parallelism.execution == expected_value
    else:
        assert sweep.prefill_parallelism.host_table_hbm_overrides == expected_value
    matching_entries = [
        entry
        for entry in sweep.regimes
        if phase_filter is None or entry.workload.get("phase") == phase_filter
    ]
    assert matching_entries
    for entry in matching_entries:
        assert entry.workload[workload_key] == expected_value
