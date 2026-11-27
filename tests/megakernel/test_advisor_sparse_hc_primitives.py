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
"""Algebraic invariance and physics tests for sparse, HC, and 4-bit KV primitives."""

from __future__ import annotations

import dataclasses
import json
import math
import re
from dataclasses import replace
from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple, cast

import pytest

from tests.megakernel.advisor_test_helpers import (
    BYTES_PER_GB,
    HTTP_STATUS_BAD_REQUEST,
    ROUND_HALF_UNIT_ACT_MB,
    ROUND_HALF_UNIT_HANDOFF_MB,
    ROUND_HALF_UNIT_US,
    ROUND_HALF_UNIT_WEIGHT_GB,
    UNBOUNDED_RATE,
    build_csa_shared_owner_profile,
    build_engram_host_table,
    build_host_table_profile,
    build_saturation_test_profiles,
    json_roundtrip,
    post_json,
    post_json_ok,
    running_workbench_server,
    scope_map,
)
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    cli,
    constants,
    models,
    regimes,
    report,
    roofline,
    serve,
    specs,
    verdict,
    vmem,
    workbench,
)
from vllm_torchtpu.megakernel.core import errors

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class PresetDecodeBaseline(NamedTuple):
    """Per-scope decode baseline snapshot fields for one shipped preset."""

    step_bound_us: float
    step_floor_strict_us: float
    step_achievable_us: float
    hbm_used_gb: float
    max_vmem_tokens: int
    num_vmem_splits: int


# Snapshot provenance: `advisor.advise(model_slug, WorkloadSpec(phase="decode",
# batch=16).with_layout(DEPLOYMENT_PRESETS[model_slug].decode), "tpu7x")` against
# the `tpu7x` chip spec (`pltpu.get_tpu_info_for_chip` via `vllm_torchtpu.tpu_info`).
THREE_PRESET_DECODE_BASELINES: dict[str, dict[str, PresetDecodeBaseline]] = {
    "qwen3.5-397b": {
        "per_op": PresetDecodeBaseline(4738.01, 1275.24, 8100.37, 49.884, 3328, 1),
        "single_layer": PresetDecodeBaseline(4725.26, 1262.49, 7322.38, 49.884, 414, 1),
        "layer_group": PresetDecodeBaseline(4271.88, 798.88, 6582.73, 49.884, 414, 1),
        "whole_step": PresetDecodeBaseline(4271.88, 798.88, 6582.73, 49.884, 414, 1),
    },
    "kimi-k3": {
        "per_op": PresetDecodeBaseline(8233.12, 5058.56, 15138.48, 55.136, 1901, 1),
        "single_layer": PresetDecodeBaseline(
            8198.53, 5023.97, 13221.39, 55.136, 290, 1
        ),
        "layer_group": PresetDecodeBaseline(5809.1, 3185.62, 9752.31, 55.136, 290, 1),
        "whole_step": PresetDecodeBaseline(5809.1, 3185.62, 9752.31, 55.136, 290, 1),
    },
    "glm-5.2": {
        "per_op": PresetDecodeBaseline(7420.18, 2537.66, 11038.63, 48.394, 2218, 1),
        "single_layer": PresetDecodeBaseline(7284.37, 2401.85, 9914.31, 48.394, 295, 1),
        "layer_group": PresetDecodeBaseline(7122.54, 2051.8, 9550.77, 48.394, 295, 1),
        "whole_step": PresetDecodeBaseline(7122.54, 2051.8, 9550.77, 48.394, 295, 1),
    },
}


def _capture_report_evaluate_scopes(
    monkeypatch: pytest.MonkeyPatch,
) -> list[specs.WorkloadSpec]:
    """Install a spy on `report.evaluate_scopes` and return recorded workloads."""
    seen_workloads: list[specs.WorkloadSpec] = []
    original_evaluate_scopes = report.evaluate_scopes

    def _spy_evaluate_scopes(
        profile_arg: models.ModelProfile,
        workload_arg: specs.WorkloadSpec,
        chip_arg: advisor.ChipSpec,
    ) -> tuple[advisor.ScopeEstimate, ...]:
        """Record workloads evaluated by report tick builders."""
        seen_workloads.append(workload_arg)
        return original_evaluate_scopes(profile_arg, workload_arg, chip_arg)

    monkeypatch.setattr(report, "evaluate_scopes", _spy_evaluate_scopes)
    return seen_workloads


def _expected_hbm_us(total_bytes: float, chip_spec: specs.ChipSpec) -> float:
    """Return expected HBM duration in microseconds rounded to report decimals."""
    return round(
        (total_bytes / chip_spec.hbm_bw_bytes_per_s) * 1e6,
        verdict.ROUND_US_DECIMALS,
    )


def _assert_rounded_per_op_hbm(
    scope: advisor.ScopeEstimate,
    expected_act_mb: float,
    expected_hbm_us: float,
) -> None:
    """Assert pre-rounded `act_hbm_mb` and `hbm_us` values within rounding bounds."""
    assert scope.act_hbm_mb == pytest.approx(
        expected_act_mb, abs=2.0 * ROUND_HALF_UNIT_ACT_MB
    )
    assert scope.hbm_us == pytest.approx(expected_hbm_us, abs=2.0 * ROUND_HALF_UNIT_US)


def _assert_scope_hbm_and_act(
    scope: advisor.ScopeEstimate,
    expected_act_bytes: float,
    expected_total_bytes: float,
    chip_spec: specs.ChipSpec,
) -> None:
    """Assert scope `act_hbm_mb` and `hbm_us` match rounded byte totals."""
    act_hbm_mb_decimals = 3
    expected_act_mb = round(expected_act_bytes / 1e6, act_hbm_mb_decimals)
    expected_hbm_us = _expected_hbm_us(expected_total_bytes, chip_spec)
    _assert_rounded_per_op_hbm(scope, expected_act_mb, expected_hbm_us)


def _measure_kv_context_delta_gb(
    profile: models.ModelProfile,
    workload_low: specs.WorkloadSpec,
    context_high: int,
    chip_spec: specs.ChipSpec,
) -> float:
    """Return HBM delta in GB between `context_high` and `workload_low.context`."""
    workload_high = replace(workload_low, context=context_high)
    return (
        advisor.advise(profile, workload_high, chip_spec).hbm_used_gb
        - advisor.advise(profile, workload_low, chip_spec).hbm_used_gb
    )


def test_turboquant_4bit_slot_size_no_double_count() -> None:
    """Verify packed 4-bit TurboQuant slot holds K+V+meta without 2x double count."""
    # 4-bit K+V payload (2 * head_dim * 0.5 = head_dim bytes) + 6B metadata,
    # packed per page and padded to 8-word sublanes (1024B blocks).
    expected_turboquant_slot_bytes: dict[tuple[int, int], float] = {
        (128, 64): 144.0,
        (128, 16): 192.0,
        (256, 64): 272.0,
        (256, 16): 320.0,
    }
    for (
        case_head_dim,
        case_page_size,
    ), expected_bytes in expected_turboquant_slot_bytes.items():
        assert roofline.turboquant_slot_bytes(
            case_head_dim, case_page_size
        ) == pytest.approx(expected_bytes)

    num_layers = 8
    batch_size = 16
    head_dim = 128
    context_low = 1024
    context_high = 17408
    delta_slots = num_layers * batch_size * (context_high - context_low)
    gqa_fp8 = models.finalize_model_profile(
        models.ModelProfile(
            name="gqa-fp8",
            num_layers=num_layers,
            hidden_size=4096,
            num_attention_heads=32,
            num_kv_heads=8,
            head_dim=head_dim,
            kv_dtype="fp8",
        )
    )
    gqa_turboquant_profile = models.finalize_model_profile(
        replace(gqa_fp8, name="gqa-turboquant", kv_dtype="turboquant_4bit_nc")
    )
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    workload_short_ctx = specs.WorkloadSpec(
        phase="decode", batch=batch_size, tp=8, context=context_low
    )
    workload_long_ctx = replace(workload_short_ctx, context=context_high)

    turboquant_delta_gb = (
        advisor.advise(gqa_turboquant_profile, workload_long_ctx, tpu7x).hbm_used_gb
        - advisor.advise(gqa_turboquant_profile, workload_short_ctx, tpu7x).hbm_used_gb
    )
    fp8_delta_gb = (
        advisor.advise(gqa_fp8, workload_long_ctx, tpu7x).hbm_used_gb
        - advisor.advise(gqa_fp8, workload_short_ctx, tpu7x).hbm_used_gb
    )
    per_slot_turboquant_bytes = (turboquant_delta_gb * BYTES_PER_GB) / delta_slots
    expected_slot_bytes = expected_turboquant_slot_bytes[
        (head_dim, constants.TURBOQUANT_DEFAULT_PAGE_SIZE)
    ]
    # FP8 K+V stores 2 tensors * head_dim * 1 B per head-token (256 B).
    expected_fp8_slot_bytes = float(2 * head_dim * constants.DTYPE_BYTES["fp8"])
    # Two 3-decimal hbm_used_gb terms enter the difference: 10^-3 GB / delta_slots.
    slot_bytes_rounding_bound = (
        10.0 ** (-verdict.ROUND_GB_DECIMALS) * BYTES_PER_GB
    ) / delta_slots
    assert per_slot_turboquant_bytes == pytest.approx(
        expected_slot_bytes, abs=slot_bytes_rounding_bound
    )
    assert per_slot_turboquant_bytes < expected_fp8_slot_bytes
    assert turboquant_delta_gb < fp8_delta_gb


def test_expert_weight_block_k_overrides_zero_dense_block_k() -> None:
    """Verify nonzero expert_weight_block_k activates MoE subchannel VPU ops."""
    expert_weight_block_k = 16
    profile_zero_block_k = models.finalize_model_profile(
        models.ModelProfile(
            name="moe-subchannel-k0",
            num_layers=4,
            num_moe_layers=4,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
            intermediate_size=0,
            moe_intermediate_size=1024,
            num_experts=16,
            top_k=2,
            weight_dtype="fp8",
            expert_dtype="nvfp4",
            weight_block_k=0,
            expert_weight_block_k=0,
        )
    )
    profile_expert_block_k16 = models.finalize_model_profile(
        replace(
            profile_zero_block_k,
            name="moe-subchannel-k16",
            expert_weight_block_k=expert_weight_block_k,
        )
    )
    assert profile_expert_block_k16.weight_block_k == 0
    assert profile_expert_block_k16.expert_weight_block_k == expert_weight_block_k

    tpu7x = advisor.resolve_chip_spec("tpu7x")
    vector_only_chip = replace(
        tpu7x,
        bf16_flops_per_s=UNBOUNDED_RATE,
        fp8_flops_per_s=UNBOUNDED_RATE,
        int8_flops_per_s=UNBOUNDED_RATE,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
    )
    workload = specs.WorkloadSpec(
        phase="decode",
        batch=16,
        tp=8,
        ep=8,
        context=1024,
        dispatch_regime="zero_floor",
    )
    per_op_zero_block_k = scope_map(
        advisor.evaluate_scopes(profile_zero_block_k, workload, vector_only_chip)
    )["per_op"]
    per_op_block_k16 = scope_map(
        advisor.evaluate_scopes(profile_expert_block_k16, workload, vector_only_chip)
    )["per_op"]
    assert per_op_block_k16.compute_us > per_op_zero_block_k.compute_us


def test_csa_shared_owner_kv_conservation_and_family_classification() -> None:
    """Verify CSA shared-owner KV byte conservation and non-DSA family tagging."""
    csa_profile, csa_spec = build_csa_shared_owner_profile()
    assert not models.has_dsa_profile(csa_profile)
    assert "csa" in csa_profile.layer_families
    assert "dsa" not in csa_profile.layer_families
    assert csa_profile.index_topk == 0

    tpu7x = advisor.resolve_chip_spec("tpu7x")
    context_low = 1000
    context_high = 101000
    batch_size = 8
    # Shared owners: sum((elems * elem_bytes + overhead) / record_tokens) across
    # KV + index (2148 B/tok).
    expected_linear_bytes_per_token = sum(
        (owner.record_elems * (owner.elem_bytes or 0.0) + owner.record_overhead_bytes)
        / owner.record_tokens
        for owner in (*csa_spec.kv_owners, *csa_spec.index_owners)
    )
    delta_tokens = batch_size * (context_high - context_low)
    report_short_context = advisor.advise(
        csa_profile,
        specs.WorkloadSpec(
            phase="decode", batch=batch_size, tp=1, dp=8, context=context_low
        ),
        tpu7x,
    )
    report_long_context = advisor.advise(
        csa_profile,
        specs.WorkloadSpec(
            phase="decode", batch=batch_size, tp=1, dp=8, context=context_high
        ),
        tpu7x,
    )
    # dp=8 splits batch_size=8 -> batch_local=1 per rank.
    per_rank_delta_tokens = delta_tokens // 8
    slope = (
        (report_long_context.hbm_used_gb - report_short_context.hbm_used_gb)
        * BYTES_PER_GB
    ) / per_rank_delta_tokens
    # Two 3-decimal hbm_used_gb terms enter -> 10^-3 GB / per_rank_delta_tokens.
    slope_rounding_bound = (
        10.0 ** (-verdict.ROUND_GB_DECIMALS) * BYTES_PER_GB
    ) / per_rank_delta_tokens
    assert slope == pytest.approx(
        expected_linear_bytes_per_token, abs=slope_rounding_bound
    )
    # Unshared 40-layer upper bound: rate-1 FP8 KV + index (with 4 B overhead each).
    owner_overhead_bytes = 4.0
    unshared_kv_bytes = csa_profile.head_dim * 1.0 + owner_overhead_bytes
    unshared_index_bytes = csa_spec.index_dim * 1.0 + owner_overhead_bytes
    unshared_forty_layer_bytes_per_token = float(
        csa_profile.num_layers * (unshared_kv_bytes + unshared_index_bytes)
    )
    assert slope < unshared_forty_layer_bytes_per_token


def _per_op_decode_compute_us(
    profile: models.ModelProfile,
    context_len: int,
    fast_io_chip: advisor.ChipSpec,
) -> float:
    """Return zero-floor per_op decode compute_us at context_len."""
    return scope_map(
        advisor.evaluate_scopes(
            profile,
            specs.WorkloadSpec(
                phase="decode",
                batch=8,
                tp=8,
                context=context_len,
                dispatch_regime="zero_floor",
            ),
            fast_io_chip,
        )
    )["per_op"].compute_us


def test_sparse_attn_swa_qsa_msa_saturation_and_monotonicity() -> None:
    """Verify SWA invariance and QSA/MSA window plus topk compute saturation."""
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    fast_io_chip = replace(
        tpu7x, hbm_bw_bytes_per_s=UNBOUNDED_RATE, vector_f32_ops_per_s=UNBOUNDED_RATE
    )
    contexts = (128, 2048, 32768, 262144)
    profile_cases = build_saturation_test_profiles()
    swa_only_profile = profile_cases[0][0]
    for profile, saturation_context_cap in profile_cases:
        compute_us_by_context = [
            _per_op_decode_compute_us(profile, context_len, fast_io_chip)
            for context_len in contexts
        ]
        for prev_compute_us, next_compute_us in pairwise(compute_us_by_context):
            assert next_compute_us >= prev_compute_us
        if profile is swa_only_profile:
            assert compute_us_by_context[0] == pytest.approx(compute_us_by_context[-1])
        else:
            compute_at_saturation = _per_op_decode_compute_us(
                profile, saturation_context_cap, fast_io_chip
            )
            mid_to_high_slope = (compute_us_by_context[2] - compute_at_saturation) / (
                contexts[2] - saturation_context_cap
            )
            high_to_max_slope = (
                compute_us_by_context[3] - compute_us_by_context[2]
            ) / (contexts[3] - contexts[2])
            assert compute_at_saturation > compute_us_by_context[0]
            slope_tol = (2.0 * ROUND_HALF_UNIT_US) / (
                contexts[2] - saturation_context_cap
            ) + (2.0 * ROUND_HALF_UNIT_US) / (contexts[3] - contexts[2])
            assert mid_to_high_slope == pytest.approx(high_to_max_slope, abs=slope_tol)


def test_wide_dcp_kv_head_replication_and_pure_kv_conservation() -> None:
    """Verify Wide-DCP KV-head group counts and pure-KV byte conservation."""
    num_layers = 60
    num_kv_heads = 4
    head_dim = 128
    index_dim = 128
    wide_dcp_int4_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="msa-int4-test",
            num_layers=num_layers,
            hidden_size=6144,
            num_attention_heads=64,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=12288,
            moe_intermediate_size=3072,
            shared_expert_intermediate_size=3072,
            num_experts=128,
            top_k=4,
            num_moe_layers=57,
            kv_dtype="int4_per_token_head",
            dcp_span="tp_group",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=128,
                select_tokens=2048,
                index_heads=4,
                index_kv_heads=1,
                index_dim=index_dim,
            ),
        )
    )
    assert wide_dcp_int4_profile.dcp_span == "tp_group"

    tpu7x = advisor.resolve_chip_spec("tpu7x")
    stored_bytes_by_dcp: dict[int, float] = {}
    batch_size = 8
    context_high = 32768
    context_low = 1024
    tp_degree = 8
    min_replicated_dcp = 2
    int4_elem_bytes = constants.DTYPE_BYTES["int4_per_token_head"]
    # Total pure K+V across all KV heads: 2 * 4 * 128 * 0.5 = 512 B/tok.
    conserved_tp_pure_kv = 2.0 * num_kv_heads * head_dim * int4_elem_bytes
    # Index payload+scale (128 * 0.5 + 4 = 68 B) + 1 KV scale tile (32 B) = 100 B.
    constant_index_scale_per_stored_token = (
        index_dim * int4_elem_bytes
        + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES
        + constants.INT4_SCALE_PAGE_BYTES_PER_TOK
    )
    context_delta_denom = batch_size * num_layers * (context_high - context_low)
    # Two 3-decimal hbm_used_gb terms enter -> 10^-3 GB / context_delta_denom.
    context_tok_bytes_bound = (
        10.0 ** (-verdict.ROUND_GB_DECIMALS) * BYTES_PER_GB
    ) / context_delta_denom
    for dcp_degree in (1, 2, 4, 8):
        workload_long_ctx = specs.WorkloadSpec(
            phase="decode",
            batch=batch_size,
            tp=tp_degree,
            ep=8,
            dcp=dcp_degree,
            context=context_high,
        )
        workload_short_ctx = replace(workload_long_ctx, context=context_low)
        kv_delta_bytes = (
            advisor.advise(wide_dcp_int4_profile, workload_long_ctx, tpu7x).hbm_used_gb
            - advisor.advise(
                wide_dcp_int4_profile, workload_short_ctx, tpu7x
            ).hbm_used_gb
        ) * BYTES_PER_GB
        bytes_per_context_token_layer_rank = kv_delta_bytes / context_delta_denom
        bytes_per_stored_token_layer_rank = (
            bytes_per_context_token_layer_rank * dcp_degree
        )
        stored_bytes_by_dcp[dcp_degree] = bytes_per_stored_token_layer_rank
        index_scale_bytes_per_rank = constant_index_scale_per_stored_token / dcp_degree
        pure_kv_rank = bytes_per_context_token_layer_rank - index_scale_bytes_per_rank
        if dcp_degree >= min_replicated_dcp:
            assert tp_degree * pure_kv_rank == pytest.approx(
                conserved_tp_pure_kv, abs=tp_degree * context_tok_bytes_bound
            )

    for dcp_degree in (1, 2, 4, 8):
        # Under tp_group span, local KV heads grow from ceil(4/8)=1 up to 4.
        local_kv_heads = min(
            num_kv_heads, max(1, math.ceil((num_kv_heads * dcp_degree) / tp_degree))
        )
        scale_tiles = max(
            1, math.ceil(local_kv_heads / constants.INT4_SCALE_PAGE_MAX_KV_HEADS)
        )
        expected_bytes = (
            2.0 * local_kv_heads * head_dim * int4_elem_bytes
            + scale_tiles * constants.INT4_SCALE_PAGE_BYTES_PER_TOK
            + index_dim * int4_elem_bytes
            + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES
        )
        assert stored_bytes_by_dcp[dcp_degree] == pytest.approx(
            expected_bytes, abs=dcp_degree * context_tok_bytes_bound
        )
    assert stored_bytes_by_dcp[2] < stored_bytes_by_dcp[4] < stored_bytes_by_dcp[8]


def test_wide_dcp_pcp_tp_divisibility_validation() -> None:
    """Verify PCP*TP divisibility passes GLM-5.2 Wide-DCP and rejects invalid span."""
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    glm_profile = models.resolve_model_profile("glm-5.2")
    wide_pcp_workload = specs.WorkloadSpec(
        phase="prefill", batch=1, isl=4096, tp=8, ep=8, pcp=2, dcp=16
    )
    assert "dcp_not_dividing_tp" not in roofline.validate_workload(
        glm_profile, tpu7x, wide_pcp_workload
    )
    glm_report = advisor.advise(glm_profile, wide_pcp_workload, tpu7x)
    assert glm_report.scopes[0].feasible
    wide_pcp_ep16_workload = replace(wide_pcp_workload, ep=16)
    assert roofline.validate_workload(glm_profile, tpu7x, wide_pcp_ep16_workload) == ()

    tp_group_msa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="msa-tp-group-check",
            num_layers=4,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
            dcp_span="tp_group",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa", window_tokens=128, select_tokens=2048
            ),
        )
    )
    invalid_tp_group_workload = specs.WorkloadSpec(
        phase="prefill", batch=1, isl=4096, tp=8, ep=8, pcp=2, dcp=16
    )
    assert "dcp_not_dividing_tp" in roofline.validate_workload(
        tp_group_msa_profile, tpu7x, invalid_tp_group_workload
    )
    with pytest.raises(errors.MegakernelConfigError, match="dcp_not_dividing_tp"):
        vmem.validate_advise_inputs(tp_group_msa_profile, invalid_tp_group_workload)


def _build_explicit_msa_owner_profile() -> models.ModelProfile:
    """Build a 60-layer MSA profile with explicit KV and index owner records."""
    num_layers = 60
    msa_owners_kv = tuple(
        specs.SparseCacheOwner(
            layer=layer_idx,
            record_tokens=1.0,
            record_elems=256,
            elem_bytes=None,
            record_overhead_bytes=0.0,
            replication="kv_head_group",
            users=(layer_idx,),
        )
        for layer_idx in range(num_layers)
    )
    msa_index_owners = tuple(
        specs.SparseCacheOwner(
            layer=layer_idx,
            record_tokens=1.0,
            record_elems=128,
            elem_bytes=None,
            record_overhead_bytes=0.0,
            replication="per_rank",
            users=(layer_idx,),
        )
        for layer_idx in range(num_layers)
    )
    return models.finalize_model_profile(
        models.ModelProfile(
            name="msa-cache-check",
            num_layers=num_layers,
            hidden_size=6144,
            num_attention_heads=64,
            num_kv_heads=4,
            head_dim=128,
            dcp_span="tp_group",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=128,
                select_tokens=2048,
                index_heads=4,
                index_kv_heads=1,
                index_dim=128,
                kv_owners=msa_owners_kv,
                index_owners=msa_index_owners,
            ),
        )
    )


@pytest.mark.parametrize(
    ("kv_dtype_name", "dcp_degree"),
    [
        pytest.param(dtype_name, dcp_val, id=f"{dtype_name}-dcp{dcp_val}")
        for dtype_name in ("int4_per_token_head", "fp8", "bf16")
        for dcp_val in (2, 4, 8)
    ],
)
def test_msa_explicit_owners_scale_kv_cache_bytes_across_dtypes_and_dcp(
    kv_dtype_name: str,
    dcp_degree: int,
) -> None:
    """Verify explicit MSA owner cache bytes across int4, fp8, bf16, and DCP."""
    base_msa_profile = _build_explicit_msa_owner_profile()
    num_layers = base_msa_profile.num_layers
    num_kv_heads = base_msa_profile.num_kv_heads
    head_dim = base_msa_profile.head_dim
    assert base_msa_profile.sparse_attn is not None
    index_dim = base_msa_profile.sparse_attn.index_dim
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    batch_size = 8
    tp_degree = 8
    context_low = 1024
    context_high = 32768
    context_delta_denom = batch_size * num_layers * (context_high - context_low)
    # Two 3-decimal hbm_used_gb terms enter -> 10^-3 GB / context_delta_denom.
    context_tok_bytes_bound = (
        10.0 ** (-verdict.ROUND_GB_DECIMALS) * BYTES_PER_GB
    ) / context_delta_denom
    profile_with_dtype = models.finalize_model_profile(
        replace(base_msa_profile, kv_dtype=kv_dtype_name)
    )
    elem_bytes = constants.DTYPE_BYTES[kv_dtype_name]
    is_int4 = kv_dtype_name == "int4_per_token_head"
    hbm_long_ctx = (
        advisor.advise(
            profile_with_dtype,
            specs.WorkloadSpec(
                phase="decode",
                batch=batch_size,
                tp=tp_degree,
                dcp=dcp_degree,
                context=context_high,
            ),
            tpu7x,
        ).hbm_used_gb
        * BYTES_PER_GB
    )
    hbm_short_ctx = (
        advisor.advise(
            profile_with_dtype,
            specs.WorkloadSpec(
                phase="decode",
                batch=batch_size,
                tp=tp_degree,
                dcp=dcp_degree,
                context=context_low,
            ),
            tpu7x,
        ).hbm_used_gb
        * BYTES_PER_GB
    )
    measured_bytes = (hbm_long_ctx - hbm_short_ctx) * dcp_degree / context_delta_denom
    # Stored bytes/tok/rank = KV + index + int4 scale overhead.
    local_kv_heads = min(
        num_kv_heads, max(1, math.ceil((num_kv_heads * dcp_degree) / tp_degree))
    )
    scale_tiles = max(
        1, math.ceil(local_kv_heads / constants.INT4_SCALE_PAGE_MAX_KV_HEADS)
    )
    expected_bytes = (
        local_kv_heads * (2 * head_dim * elem_bytes)
        + (scale_tiles * constants.INT4_SCALE_PAGE_BYTES_PER_TOK if is_int4 else 0.0)
        + index_dim * elem_bytes
        + (constants.INT4_INDEX_SCALE_OVERHEAD_BYTES if is_int4 else 0.0)
    )
    assert measured_bytes == pytest.approx(
        expected_bytes, abs=dcp_degree * context_tok_bytes_bound
    )


def test_hadamard_kv_bf16_flops_and_vpu_compute_scaling() -> None:
    """Verify Hadamard KV rotation FLOPs and BF16 VPU compute ordering."""
    gqa_base_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="gqa-hadamard",
            num_layers=8,
            hidden_size=4096,
            num_attention_heads=32,
            num_kv_heads=8,
            head_dim=128,
            kv_dtype="fp8",
        )
    )
    hadamard_ops_fp8 = roofline.compute_hadamard_kv_bf16_flops(
        "fp8", (4, 1, 128), 16, 8
    )
    hadamard_ops_int4 = roofline.compute_hadamard_kv_bf16_flops(
        "int4_per_token_head", (4, 1, 128), 16, 8
    )
    hadamard_ops_turboquant = roofline.compute_hadamard_kv_bf16_flops(
        "turboquant_4bit_nc", (4, 1, 128), 16, 8
    )
    expected_turboquant_flops = float(2 * 128 * 128 * (4 + 1) * 16 * 8)
    expected_int4_flops = 2.0 * expected_turboquant_flops
    assert hadamard_ops_fp8 == 0.0
    assert hadamard_ops_turboquant == pytest.approx(expected_turboquant_flops)
    assert hadamard_ops_int4 == pytest.approx(expected_int4_flops)

    tpu7x = advisor.resolve_chip_spec("tpu7x")
    bf16_compute_only_chip = replace(
        tpu7x,
        fp8_flops_per_s=UNBOUNDED_RATE,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        vector_f32_ops_per_s=UNBOUNDED_RATE,
    )
    rotation_workload = specs.WorkloadSpec(
        phase="decode", batch=2048, tp=8, context=1024, dispatch_regime="zero_floor"
    )
    gqa_bf16 = models.finalize_model_profile(replace(gqa_base_profile, kv_dtype="bf16"))
    gqa_turboquant_profile = models.finalize_model_profile(
        replace(gqa_base_profile, kv_dtype="turboquant_4bit_nc")
    )
    gqa_int4 = models.finalize_model_profile(
        replace(gqa_base_profile, kv_dtype="int4_per_token_head")
    )
    bf16_us_fp8 = scope_map(
        advisor.evaluate_scopes(
            gqa_base_profile, rotation_workload, bf16_compute_only_chip
        )
    )["per_op"].compute_us
    bf16_us_bf16 = scope_map(
        advisor.evaluate_scopes(gqa_bf16, rotation_workload, bf16_compute_only_chip)
    )["per_op"].compute_us
    bf16_us_turboquant = scope_map(
        advisor.evaluate_scopes(
            gqa_turboquant_profile, rotation_workload, bf16_compute_only_chip
        )
    )["per_op"].compute_us
    bf16_us_int4 = scope_map(
        advisor.evaluate_scopes(gqa_int4, rotation_workload, bf16_compute_only_chip)
    )["per_op"].compute_us
    assert bf16_us_int4 > bf16_us_turboquant > bf16_us_bf16 > bf16_us_fp8
    # Four signed rounded terms enter: int4 - 2 * turboquant + bf16.
    bf16_diff_rounding_bound = 4.0 * ROUND_HALF_UNIT_US
    assert bf16_us_int4 - bf16_us_bf16 == pytest.approx(
        2.0 * (bf16_us_turboquant - bf16_us_bf16), abs=bf16_diff_rounding_bound
    )


def test_msa_dcp_collective_time_and_weight_int4_rejection() -> None:
    """Verify MSA DCP collective latency increases and weight_dtype int4 rejects."""
    base_msa_profile = _build_explicit_msa_owner_profile()
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    msa_dcp1 = advisor.advise(
        base_msa_profile,
        specs.WorkloadSpec(phase="decode", batch=8, tp=8, dcp=1, context=4096),
        tpu7x,
    )
    msa_dcp4 = advisor.advise(
        base_msa_profile,
        specs.WorkloadSpec(phase="decode", batch=8, tp=8, dcp=4, context=4096),
        tpu7x,
    )
    per_op_dcp1 = scope_map(msa_dcp1.scopes)["per_op"]
    per_op_dcp4 = scope_map(msa_dcp4.scopes)["per_op"]
    assert per_op_dcp4.comm_us > 0.0
    assert per_op_dcp4.comm_us > per_op_dcp1.comm_us

    gqa_valid_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="gqa-weight-int4-reject",
            num_layers=8,
            hidden_size=4096,
            num_attention_heads=32,
            num_kv_heads=8,
            head_dim=128,
            kv_dtype="fp8",
            weight_dtype="bf16",
        )
    )
    validation_workload = specs.WorkloadSpec(
        phase="decode", batch=16, tp=8, context=2048
    )
    assert vmem.validate_advise_inputs(gqa_valid_profile, validation_workload) is None
    gqa_int4_weight_profile = replace(
        gqa_valid_profile, weight_dtype="int4_per_token_head"
    )
    with pytest.raises(errors.MegakernelConfigError, match="weight_dtype"):
        models.finalize_model_profile(gqa_int4_weight_profile)
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"^Invalid parallelism, layers, or dtype$",
    ):
        vmem.validate_advise_inputs(gqa_int4_weight_profile, validation_workload)


def test_lowrank_hyper_connection_param_count_and_streams() -> None:
    """Verify low-rank HyperConnection parameter totals and stream count."""
    num_layers = 48
    hidden_size = 2560
    num_streams = 4
    lowrank_dim = 320
    lowrank_hc_base_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="lowrank-no-hc",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=24,
            num_kv_heads=2,
            head_dim=256,
            weight_dtype="bf16",
        )
    )
    lowrank_hc_profile = models.finalize_model_profile(
        replace(
            lowrank_hc_base_profile,
            name="lowrank-hc",
            layer_families=(),
            hyper_connection=specs.HyperConnectionSpec(
                kind="lowrank",
                num_streams=num_streams,
                lowrank_dim=lowrank_dim,
                has_final_mixer=True,
            ),
        )
    )
    # Per sublayer: dynamic up+down low-rank proj + static mixer; plus final mixer.
    per_sublayer_params = (
        2 * num_streams * hidden_size * lowrank_dim
        + num_streams * num_streams * hidden_size
    )
    final_mixer_params = 2 * num_streams * hidden_size * lowrank_dim
    expected_lowrank_hc_params = (
        num_layers * constants.SUBLAYER_BOUNDARIES_PER_LAYER * per_sublayer_params
        + final_mixer_params
    )
    assert lowrank_hc_profile.residual_streams == num_streams
    assert "hyper_connection" in lowrank_hc_profile.layer_families
    assert (
        models.hyper_connection_total_params(lowrank_hc_profile)
        == expected_lowrank_hc_params
    )
    assert (
        roofline.compute_decoder_param_count(lowrank_hc_profile)
        - roofline.compute_decoder_param_count(lowrank_hc_base_profile)
        == expected_lowrank_hc_params
    )


def test_mhc_param_count_vmem_and_sinkhorn_compute_scaling() -> None:
    """Verify mHC param counts, residual VMEM bytes, and Sinkhorn scaling."""
    num_layers = 40
    hidden_size = 5120
    num_streams = 4
    deepseek_mhc_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="deepseek-mhc",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=64,
            num_kv_heads=1,
            head_dim=512,
            hyper_connection=specs.HyperConnectionSpec(
                kind="mhc", num_streams=num_streams, sinkhorn_iters=20
            ),
        )
    )
    # Per sublayer: (streams^2 + pre/post terms * streams) * (streams * hidden_size)
    # across 2 sublayers.
    mhc_per_sublayer_params = (
        num_streams * num_streams + constants.MHC_DYNAMIC_PROJ_TERMS * num_streams
    ) * (num_streams * hidden_size)
    expected_mhc_layer_params = (
        constants.SUBLAYER_BOUNDARIES_PER_LAYER * mhc_per_sublayer_params
    )
    expected_mhc_total_params = num_layers * expected_mhc_layer_params
    assert "mhc" in deepseek_mhc_profile.layer_families
    assert (
        models.hyper_connection_total_params(deepseek_mhc_profile) // num_layers
        == expected_mhc_layer_params
    )
    assert (
        models.hyper_connection_total_params(deepseek_mhc_profile)
        == expected_mhc_total_params
    )

    workload = specs.WorkloadSpec(
        phase="decode", batch=32, tp=8, context=1024, dispatch_regime="zero_floor"
    )
    deepseek_mhc_iters5_profile = models.finalize_model_profile(
        replace(
            deepseek_mhc_profile,
            hyper_connection=specs.HyperConnectionSpec(
                kind="mhc", num_streams=num_streams, sinkhorn_iters=5
            ),
        )
    )
    deepseek_mhc_streams2_profile = models.finalize_model_profile(
        replace(
            deepseek_mhc_profile,
            hyper_connection=specs.HyperConnectionSpec(
                kind="mhc", num_streams=2, sinkhorn_iters=20
            ),
        )
    )
    _, _, sinkhorn_vec_ops_20_iters = roofline.compute_hyper_connection_terms(
        deepseek_mhc_profile, num_layers, 8, 32
    )
    _, _, sinkhorn_vec_ops_5_iters = roofline.compute_hyper_connection_terms(
        deepseek_mhc_iters5_profile, num_layers, 8, 32
    )
    _, _, sinkhorn_vec_ops_2_streams = roofline.compute_hyper_connection_terms(
        deepseek_mhc_streams2_profile, num_layers, 8, 32
    )
    assert sinkhorn_vec_ops_20_iters > sinkhorn_vec_ops_5_iters
    assert sinkhorn_vec_ops_20_iters > sinkhorn_vec_ops_2_streams
    assert (
        vmem.compute_per_token_vmem_bytes(deepseek_mhc_profile, workload)[
            "residual_buffer_bytes"
        ]
        > vmem.compute_per_token_vmem_bytes(deepseek_mhc_streams2_profile, workload)[
            "residual_buffer_bytes"
        ]
    )
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    vector_only_chip = replace(
        tpu7x,
        bf16_flops_per_s=UNBOUNDED_RATE,
        fp8_flops_per_s=UNBOUNDED_RATE,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
    )
    compute_iters_20 = scope_map(
        advisor.evaluate_scopes(deepseek_mhc_profile, workload, vector_only_chip)
    )["per_op"].compute_us
    compute_iters_5 = scope_map(
        advisor.evaluate_scopes(deepseek_mhc_iters5_profile, workload, vector_only_chip)
    )["per_op"].compute_us
    assert compute_iters_20 > compute_iters_5


def test_fusion_break_blocks_whole_step_and_partitions_layer_groups() -> None:
    """Verify host-table and CED fusion breaks, overrides, and plan_error priority."""
    engram_l1 = build_engram_host_table()
    engram_l14 = build_engram_host_table(
        name="engram_l14",
        layers=(14,),
        table_bytes_total=101_380_404_048,
    )
    profile = build_host_table_profile(
        "break-test",
        ced_boundary=20,
        sparse_attn=specs.SparseAttnSpec(
            kind="csa", window_tokens=128, select_tokens=512
        ),
        host_tables=(engram_l1, engram_l14),
    )
    decode_workload = specs.WorkloadSpec(
        phase="decode", batch=8, tp=1, dp=8, context=1024
    )
    assert hash(decode_workload) == hash(
        specs.WorkloadSpec(phase="decode", batch=8, tp=1, dp=8, context=1024)
    )
    break_layers = vmem.active_fusion_break_layers(profile, decode_workload)
    assert break_layers == (1, 14)
    assert vmem.fusion_break_layer_groups(40, break_layers) == (1, 13, 26)

    tpu7x = advisor.resolve_chip_spec("tpu7x")
    decode_report = advisor.advise(profile, decode_workload, tpu7x)
    decode_scopes = scope_map(decode_report.scopes)
    assert not decode_scopes["whole_step"].feasible
    assert (
        decode_scopes["whole_step"].reason
        == "Fusion break at host-table or CED boundary"
    )
    assert decode_scopes["whole_step"].support == "outside_core_limits"
    assert "fusion_break" in decode_scopes["whole_step"].blockers
    assert decode_scopes["layer_group"].feasible
    expected_three_groups = 3
    assert decode_scopes["layer_group"].ops_per_step == expected_three_groups

    error_report = advisor.advise(
        profile, decode_workload, tpu7x, plan_error="custom_planner_failure"
    )
    error_scopes = scope_map(error_report.scopes)
    assert not error_scopes["whole_step"].feasible
    assert error_scopes["whole_step"].reason == "custom_planner_failure"
    assert "fusion_break" in error_scopes["whole_step"].blockers
    assert "planner_rejected" in error_scopes["whole_step"].blockers

    hbm_all_workload = replace(
        decode_workload,
        host_table_hbm_overrides=(("engram_l1", True), ("engram_l14", True)),
    )
    assert vmem.active_fusion_break_layers(profile, hbm_all_workload) == ()
    hbm_report = advisor.advise(profile, hbm_all_workload, tpu7x)
    expected_added_gb = (
        (engram_l1.table_bytes_total + engram_l14.table_bytes_total) / 8 / BYTES_PER_GB
    )
    # Two 3-decimal hbm_used_gb terms enter the difference -> 10^-3 GB bound.
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    assert hbm_report.hbm_used_gb - decode_report.hbm_used_gb == pytest.approx(
        expected_added_gb, abs=gb_rounding_bound
    )
    assert scope_map(hbm_report.scopes)["whole_step"].feasible
    assert "fusion_break" not in scope_map(hbm_report.scopes)["whole_step"].blockers

    prefill_full_workload = specs.WorkloadSpec(
        phase="prefill",
        execution="full",
        batch=8,
        isl=4096,
        tp=1,
        dp=8,
        host_table_hbm_overrides=(("engram_l1", True), ("engram_l14", True)),
    )
    prefill_ced_workload = replace(prefill_full_workload, execution="ced")
    ced_breaks = vmem.active_fusion_break_layers(profile, prefill_ced_workload)
    assert ced_breaks == (20,)
    assert vmem.fusion_break_layer_groups(40, ced_breaks) == (20, 20)
    full_report = advisor.advise(profile, prefill_full_workload, tpu7x)
    ced_report = advisor.advise(profile, prefill_ced_workload, tpu7x)
    assert not scope_map(ced_report.scopes)["whole_step"].feasible
    assert (
        scope_map(ced_report.scopes)["per_op"].compute_us
        < scope_map(full_report.scopes)["per_op"].compute_us
    )


def test_hf_csa_grouped_o_lora_and_mxfp4_expert_parsing() -> None:
    """Verify HF CSA grouped o_lora_rank and MXFP4 expert parsing."""
    csa_compress_ratios = [0, 0, *([2] * 18), *([1] * 20), 0, 0, 0]
    hidden_size = 5120
    num_attention_heads = 64
    num_kv_heads = 1
    head_dim = 512
    q_lora_rank = 1280
    o_lora_rank = 1024
    o_groups = 8
    csa_grouped_o_lora_config: dict[str, object] = {
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "glm_moe_dsa",
            "hidden_size": hidden_size,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 40,
            "num_attention_heads": num_attention_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "qk_rope_head_dim": 64,
            "q_lora_rank": q_lora_rank,
            "o_lora_rank": o_lora_rank,
            "o_groups": o_groups,
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "sliding_window": 128,
            "compress_ratios": csa_compress_ratios,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 2048,
            "candidate_block_size": 8,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384006168, 384016682],
            "engram_max_ngram_size": 4,
            "engram_n_heads": 8,
            "engram_head_dim": 256,
        },
    }
    csa_grouped_o_lora_profile = models.parse_hf_config_profile(
        csa_grouped_o_lora_config, name="csa-grouped-o-lora-primitives"
    )
    # TP1 CSA grouped-LoRA attention: Q_a+Q_b + shared-MQA KV + O_a + O_b (126,615,552).
    q_dim_tp1 = num_attention_heads * head_dim
    expected_csa_tp1_attn_params = float(
        q_lora_rank * hidden_size
        + q_dim_tp1 * q_lora_rank
        + num_kv_heads * head_dim * hidden_size
        + o_lora_rank * q_dim_tp1
        + hidden_size * (o_groups * o_lora_rank)
    )
    tp_16 = 16
    # TP16 O_lora_a: o_lora_rank * ((num_attention_heads // 16) * head_dim) = 2,097,152.
    q_dim_tp16 = (num_attention_heads // tp_16) * head_dim
    expected_csa_tp16_o_lora_a_params = float(o_lora_rank * q_dim_tp16)
    expected_block_k_32 = 32
    assert csa_grouped_o_lora_profile.expert_dtype == "mxfp4"
    assert csa_grouped_o_lora_profile.weight_block_k == expected_block_k_32
    assert roofline.compute_attention_params(csa_grouped_o_lora_profile, 1, 1, 1)[
        3
    ] == pytest.approx(expected_csa_tp1_attn_params)
    tp16_with_o_lora = roofline.compute_attention_params(
        csa_grouped_o_lora_profile, tp_16, 1, 1
    )[3]
    tp16_zero_o_lora_a = float(
        q_lora_rank * hidden_size
        + q_dim_tp16 * q_lora_rank
        + num_kv_heads * head_dim * hidden_size
        + hidden_size * ((o_groups * o_lora_rank) // tp_16)
    )
    assert tp16_with_o_lora - tp16_zero_o_lora_a == pytest.approx(
        expected_csa_tp16_o_lora_a_params
    )


def test_hf_msa_moe_layer_freq_and_dcp_span_parsing() -> None:
    """Verify HF MSA moe_layer_freq and tp_group dcp_span parsing."""
    msa_moe_config: dict[str, object] = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "hidden_size": 6144,
            "intermediate_size": 3072,
            "dense_intermediate_size": 12288,
            "shared_intermediate_size": 3072,
            "num_hidden_layers": 60,
            "num_attention_heads": 64,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_local_experts": 128,
            "num_experts_per_tok": 4,
            "n_shared_experts": 1,
            "moe_layer_freq": [0, 0, 0, *([1] * 57)],
            "sparse_attention_config": {
                "use_sparse_attention": True,
                "sparse_index_dim": 128,
                "sparse_num_index_heads": 4,
                "sparse_topk_blocks": 16,
                "sparse_block_size": 128,
                "sparse_local_block": 1,
            },
        },
    }
    msa_moe_profile = models.parse_hf_config_profile(msa_moe_config, name="msa-prim")
    expected_dense_inter = 12288
    expected_moe_inter = 3072
    expected_moe_layers = 57
    assert msa_moe_profile.intermediate_size == expected_dense_inter
    assert msa_moe_profile.moe_intermediate_size == expected_moe_inter
    assert msa_moe_profile.shared_expert_intermediate_size == expected_moe_inter
    assert msa_moe_profile.num_moe_layers == expected_moe_layers
    assert msa_moe_profile.dcp_span == "tp_group"


def test_hf_qsa_ple_quant_skip_and_state_dtype_aliases() -> None:
    """Verify HF QSA/PLE quant skip parsing, state defaults, and kv_dtype aliases."""
    qsa_ple_skip_modules = [
        f"model.language_model.layers.{layer_idx}.self_attn.q_proj"
        for layer_idx in range(3, 48, 4)
    ]
    qsa_ple_layer_types = [
        layer_token
        for _ in range(12)
        for layer_token in (
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        )
    ]
    qsa_ple_config: dict[str, object] = {
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "dtype": "bfloat16",
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "layer_types": qsa_ple_layer_types,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "output_gate_type": "sigmoid",
            "hc_count": 4,
            "hc_lowrank": 320,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4,
            "heads_per_ngram": 8,
            "ngram_size": 3,
            "split_ngram_parts": 128,
        },
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": qsa_ple_skip_modules,
        },
    }
    qsa_ple_profile = models.parse_hf_config_profile(
        qsa_ple_config, name="qsa-ple-primitives"
    )
    assert qsa_ple_profile.weight_dtype == "bf16"
    assert qsa_ple_profile.act_dtype == "bf16"
    assert qsa_ple_profile.expert_dtype == "fp8"
    assert qsa_ple_profile.expert_act_dtype == "fp8"
    assert qsa_ple_profile.has_attn_output_gate
    assert len(qsa_ple_profile.host_tables) == 1
    assert qsa_ple_profile.host_tables[0].layers == (1,)
    assert qsa_ple_profile.host_tables[0].hbm_resident

    qsa_ple_without_table = replace(qsa_ple_profile, host_tables=())
    assert (
        roofline.compute_decoder_param_count(qsa_ple_profile)
        - roofline.compute_decoder_param_count(qsa_ple_without_table)
        == qsa_ple_profile.host_tables[0].dense_proj_params
    )

    assert models.default_serving_state_dtype("qwen4_exp_text") == "fp32"
    assert models.default_serving_state_dtype("kimi_linear") == "fp32"
    assert models.default_serving_state_dtype("qwen3_5_moe_text") == "bf16"

    alias_profile = models.finalize_model_profile(
        replace(qsa_ple_profile, kv_dtype="bfloat16")
    )
    assert alias_profile.kv_dtype == "bf16"
    auto_profile = models.finalize_model_profile(
        replace(qsa_ple_profile, kv_dtype="auto")
    )
    assert auto_profile.kv_dtype == "bf16"


@pytest.mark.parametrize(
    "model_slug",
    list(THREE_PRESET_DECODE_BASELINES),
)
def test_three_base_presets_decode_pricing_matches_baseline(model_slug: str) -> None:
    """Assert zero decode pricing drift across all three shipped base presets."""
    # Two rounded terms enter each float comparison: live output and baseline snapshot.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    scope_baselines = THREE_PRESET_DECODE_BASELINES[model_slug]
    deployment = models.DEPLOYMENT_PRESETS[model_slug]
    decode_layout = deployment.decode
    workload = specs.WorkloadSpec(phase="decode", batch=16).with_layout(decode_layout)
    report_result = advisor.advise(model_slug, workload, "tpu7x")
    for scope_estimate in report_result.scopes:
        baseline = scope_baselines[scope_estimate.scope]
        assert scope_estimate.step_bound_us == pytest.approx(
            baseline.step_bound_us, abs=us_rounding_bound
        ), f"{model_slug} {scope_estimate.scope} step_bound_us"
        assert scope_estimate.step_floor_strict_us == pytest.approx(
            baseline.step_floor_strict_us, abs=us_rounding_bound
        ), f"{model_slug} {scope_estimate.scope} strict"
        assert scope_estimate.step_achievable_us == pytest.approx(
            baseline.step_achievable_us, abs=us_rounding_bound
        ), f"{model_slug} {scope_estimate.scope} achievable"
        assert report_result.hbm_used_gb == pytest.approx(
            baseline.hbm_used_gb, abs=gb_rounding_bound
        ), f"{model_slug} {scope_estimate.scope} hbm_used_gb"
        assert scope_estimate.max_vmem_tokens == baseline.max_vmem_tokens, (
            f"{model_slug} {scope_estimate.scope} max_vmem"
        )
        assert scope_estimate.num_vmem_splits == baseline.num_vmem_splits, (
            f"{model_slug} {scope_estimate.scope} splits"
        )


def _json_scope_map(report_mapping: dict[str, object]) -> dict[str, dict[str, object]]:
    """Index serialized scope dictionaries in a CLI JSON or HTML seed report by name."""
    raw_scopes = specs.as_sequence(report_mapping.get("scopes"))
    assert raw_scopes is not None
    indexed: dict[str, dict[str, object]] = {}
    for entry in raw_scopes:
        scope_dict = specs.as_mapping(entry)
        assert scope_dict is not None
        indexed[str(scope_dict["scope"])] = dict(scope_dict)
    return indexed


def _extract_workbench_seed(html_path: Path) -> tuple[str, dict[str, object]]:
    """Read exported workbench HTML text and parse the embedded `advisor-data` JSON."""
    html_text = html_path.read_text(encoding="utf-8")
    seed_match = re.search(
        r'<script id="advisor-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert seed_match is not None
    parsed_seed = specs.as_mapping(json.loads(seed_match.group(1)))
    assert parsed_seed is not None
    return html_text, dict(parsed_seed)


def _seed_regime_by_phase(
    seed: dict[str, object], phase_name: str
) -> dict[str, object]:
    """Return the first serialized regime entry matching `phase_name` in `seed`."""
    regimes_seq = specs.as_sequence(seed.get("regimes"))
    assert regimes_seq is not None
    for entry in regimes_seq:
        regime_dict = specs.as_mapping(entry)
        if regime_dict is not None and regime_dict.get("phase") == phase_name:
            return dict(regime_dict)
    msg = f"No regime with phase={phase_name!r} in exported HTML seed"
    raise AssertionError(msg)


def _register_synthetic_config(
    monkeypatch: pytest.MonkeyPatch,
    config_dir: Path,
    model_name: str,
    raw_config: dict[str, object],
) -> Path:
    """Write HF `config.json` and register its parsed profile for CLI/serve lookup."""
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.json"
    config_path.write_text(json.dumps(raw_config), encoding="utf-8")
    monkeypatch.setitem(
        models.MODEL_PRESETS,
        model_name,
        models.parse_hf_config_profile(raw_config, name=model_name),
    )
    monkeypatch.setitem(models.MODEL_PRESET_DTYPE_BASIS, model_name, "config")
    return config_path


def test_cli_execution_and_host_table_wiring(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify `--execution` and `--host-table-hbm` effects in CLI JSON and HTML."""
    parser = cli.build_parser()
    parsed = parser.parse_args(
        [
            "--model",
            "qwen3.5-397b",
            "--phase",
            "prefill",
            "--execution",
            "ced",
            "--host-table-hbm",
            "ple=false",
            "--host-table-hbm",
            "engram_l1=true",
        ]
    )
    assert parsed.execution == "ced"
    assert parsed.host_table_hbm == ["ple=false", "engram_l1=true"]

    ple_config: dict[str, object] = {
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "num_hidden_layers": 8,
            "hidden_size": 2560,
            "intermediate_size": 7680,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 248320,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4,
            "ngram_vocab_size_base": 100_000,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "make_ngram_vocab_size_divisible_by": 128,
        }
    }
    ple_model = "synthetic-ple-table-model"
    # No shipped preset has a host table, and --config only accepts registered presets.
    ple_config_path = _register_synthetic_config(
        monkeypatch, tmp_path / ple_model, ple_model, ple_config
    )
    ple_cli_results: dict[str, dict[str, dict[str, object]]] = {}
    ple_html_results: dict[str, tuple[str, dict[str, object]]] = {}
    for ple_hbm_flag in ("false", "true"):
        assert (
            cli.main(
                [
                    "--config",
                    str(ple_config_path),
                    "--phase",
                    "prefill",
                    "--execution",
                    "full",
                    "--host-table-hbm",
                    f"ple={ple_hbm_flag}",
                    "--json",
                ]
            )
            == 0
        )
        cli_payload = json.loads(capsys.readouterr().out)
        assert cli_payload["model"] == ple_model
        ple_cli_results[ple_hbm_flag] = _json_scope_map(cli_payload)

        html_out = tmp_path / f"ple_{ple_hbm_flag}.html"
        assert (
            cli.main(
                [
                    "serve",
                    "--config",
                    str(ple_config_path),
                    "--execution",
                    "full",
                    "--host-table-hbm",
                    f"ple={ple_hbm_flag}",
                    "--export-html",
                    str(html_out),
                ]
            )
            == 0
        )
        ple_html_results[ple_hbm_flag] = _extract_workbench_seed(html_out)

    assert ple_cli_results["false"]["whole_step"]["feasible"] is False
    assert "fusion_break" in (
        specs.as_sequence(ple_cli_results["false"]["whole_step"]["blockers"]) or ()
    )
    expected_ple_groups = 2
    assert (
        ple_cli_results["false"]["layer_group"]["ops_per_step"] == expected_ple_groups
    )
    assert ple_cli_results["true"]["whole_step"]["feasible"] is True
    assert "fusion_break" not in (
        specs.as_sequence(ple_cli_results["true"]["whole_step"]["blockers"]) or ()
    )

    ple_false_html, ple_false_seed = ple_html_results["false"]
    ple_true_html, ple_true_seed = ple_html_results["true"]
    assert "fusion_break" in ple_false_html
    assert "fusion_break" not in ple_true_html
    ple_false_decode = _json_scope_map(_seed_regime_by_phase(ple_false_seed, "decode"))
    ple_true_decode = _json_scope_map(_seed_regime_by_phase(ple_true_seed, "decode"))
    assert ple_false_decode["whole_step"]["feasible"] is False
    assert "fusion_break" in (
        specs.as_sequence(ple_false_decode["whole_step"]["blockers"]) or ()
    )
    assert ple_true_decode["whole_step"]["feasible"] is True


def test_cli_ced_boundary_flag_effects(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify `--execution=ced` effects and malformed `--host-table-hbm` errors."""
    ced_model = "synthetic-ced-boundary-model"
    ced_config = _build_csa_hf_config(
        40, model_type="glm_moe_dsa", ced_boundary=20, sliding_window=128
    )
    ced_config_path = _register_synthetic_config(
        monkeypatch, tmp_path / ced_model, ced_model, ced_config
    )
    ced_cli_results: dict[str, dict[str, dict[str, object]]] = {}
    ced_html_results: dict[str, tuple[str, dict[str, object]]] = {}
    for execution_mode in ("full", "ced"):
        assert (
            cli.main(
                [
                    "--config",
                    str(ced_config_path),
                    "--phase",
                    "prefill",
                    "--isl",
                    "4096",
                    "--execution",
                    execution_mode,
                    "--json",
                ]
            )
            == 0
        )
        ced_cli_results[execution_mode] = _json_scope_map(
            json.loads(capsys.readouterr().out)
        )
        html_out = tmp_path / f"ced_{execution_mode}.html"
        assert (
            cli.main(
                [
                    "serve",
                    "--config",
                    str(ced_config_path),
                    "--execution",
                    execution_mode,
                    "--export-html",
                    str(html_out),
                ]
            )
            == 0
        )
        ced_html_results[execution_mode] = _extract_workbench_seed(html_out)

    assert ced_cli_results["full"]["whole_step"]["feasible"] is True
    assert ced_cli_results["ced"]["whole_step"]["feasible"] is False
    assert "fusion_break" in (
        specs.as_sequence(ced_cli_results["ced"]["whole_step"]["blockers"]) or ()
    )
    assert specs.scalar_float(
        ced_cli_results["ced"]["per_op"]["compute_us"], "compute_us"
    ) < specs.scalar_float(
        ced_cli_results["full"]["per_op"]["compute_us"], "compute_us"
    )

    ced_full_html, ced_full_seed = ced_html_results["full"]
    ced_active_html, ced_active_seed = ced_html_results["ced"]
    assert "fusion_break" not in ced_full_html
    assert "fusion_break" in ced_active_html
    full_prefill = _json_scope_map(_seed_regime_by_phase(ced_full_seed, "prefill"))
    ced_prefill = _json_scope_map(_seed_regime_by_phase(ced_active_seed, "prefill"))
    assert full_prefill["whole_step"]["feasible"] is True
    assert ced_prefill["whole_step"]["feasible"] is False
    assert "fusion_break" in (
        specs.as_sequence(ced_prefill["whole_step"]["blockers"]) or ()
    )
    assert specs.scalar_float(
        ced_prefill["per_op"]["compute_us"], "compute_us"
    ) < specs.scalar_float(full_prefill["per_op"]["compute_us"], "compute_us")

    with pytest.raises(
        errors.MegakernelConfigError,
        match="Invalid --host-table-hbm 'bad_format'",
    ):
        cli.main(["--model", "qwen3.5-397b", "--host-table-hbm", "bad_format"])


def test_serve_api_and_layout_parse_execution_and_host_tables() -> None:
    """Verify serve HTTP JSON and layout parsing for execution and host-table flags."""
    engram_l1 = build_engram_host_table()
    profile = build_host_table_profile(
        "serve-break-test",
        ced_boundary=20,
        sparse_attn=specs.SparseAttnSpec(
            kind="csa", window_tokens=128, select_tokens=512
        ),
        host_tables=(engram_l1,),
    )
    with running_workbench_server(profile) as (bound_host, bound_port):
        ced_body = post_json_ok(
            bound_host,
            bound_port,
            "/api/advise",
            {
                "phase": "prefill",
                "batch": 8,
                "isl": 4096,
                "tp": 1,
                "dp": 8,
                "execution": "ced",
                "host_table_hbm_overrides": {"engram_l1": True},
            },
        )
        ced_report = cast("dict[str, object]", ced_body["report"])
        ced_scopes = {
            str(item["scope"]): item
            for item in cast("list[dict[str, object]]", ced_report["scopes"])
        }
        assert not ced_scopes["whole_step"]["feasible"]
        expected_ced_two_groups = 2
        assert ced_scopes["layer_group"]["ops_per_step"] == expected_ced_two_groups

        full_body = post_json_ok(
            bound_host,
            bound_port,
            "/api/advise",
            {
                "phase": "prefill",
                "batch": 8,
                "isl": 4096,
                "tp": 1,
                "dp": 8,
                "execution": "full",
                "host_table_hbm_overrides": {"engram_l1": True},
            },
        )
        full_report = cast("dict[str, object]", full_body["report"])
        full_scopes = {
            str(item["scope"]): item
            for item in cast("list[dict[str, object]]", full_report["scopes"])
        }
        assert full_scopes["whole_step"]["feasible"]
        assert cast("float", ced_scopes["per_op"]["compute_us"]) < cast(
            "float", full_scopes["per_op"]["compute_us"]
        )

        status_invalid_execution, _ = post_json(
            bound_host, bound_port, "/api/advise", {"execution": "invalid_mode"}
        )
        assert status_invalid_execution == HTTP_STATUS_BAD_REQUEST
        status_invalid_overrides, _ = post_json(
            bound_host,
            bound_port,
            "/api/advise",
            {"host_table_hbm_overrides": {"engram_l1": "not_bool"}},
        )
        assert status_invalid_overrides == HTTP_STATUS_BAD_REQUEST

    layout = models.parse_parallel_layout(
        {
            "tp": 1,
            "ep": 8,
            "dp": 8,
            "execution": "ced",
            "host_table_hbm_overrides": {"ple": False},
        }
    )
    assert layout.execution == "ced"
    assert layout.host_table_hbm_overrides == (("ple", False),)

    with pytest.raises(errors.MegakernelConfigError, match="execution must be one of"):
        models.parse_parallel_layout({"tp": 1, "ep": 1, "execution": "bogus"})


def _build_override_sweep_pair(
    name: str,
) -> tuple[
    models.ModelProfile,
    advisor.ChipSpec,
    advisor.ParallelismRecommendation,
    advisor.AdvisorSweepReport,
    advisor.AdvisorSweepReport,
]:
    """Build a host-table profile plus with-override and without-override sweeps."""
    engram_l1 = build_engram_host_table()
    profile = build_host_table_profile(
        name,
        ced_boundary=20,
        sparse_attn=specs.SparseAttnSpec(
            kind="csa", window_tokens=128, select_tokens=512
        ),
        host_tables=(engram_l1,),
    )
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    base_sweep = advisor.advise_regimes(
        profile,
        tpu7x,
        options=advisor.RegimeSweepOptions(tp=1, dp=8, ep=8),
    )
    ced_override_parallelism = replace(
        base_sweep.parallelism,
        execution="ced",
        host_table_hbm_overrides=(("engram_l1", True),),
        layer_groups=(),
    )
    ced_override_sweep = replace(
        base_sweep,
        parallelism=ced_override_parallelism,
        vmem_reference_scope="layer_group",
    )
    no_override_sweep = replace(
        base_sweep,
        parallelism=replace(ced_override_parallelism, host_table_hbm_overrides=()),
        vmem_reference_scope="layer_group",
    )
    return (
        profile,
        tpu7x,
        ced_override_parallelism,
        ced_override_sweep,
        no_override_sweep,
    )


@pytest.mark.parametrize(
    "case_mode",
    [
        pytest.param("layout_inheritance", id="layout_inheritance_and_align_batch"),
        pytest.param(
            "explicit_serialized", id="explicit_serialized_overrides_and_kv_page_size"
        ),
    ],
)
def test_with_layout_propagates_execution_and_overrides_to_vmem_ticks(
    case_mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify VMEM tick workloads honor layout inheritance and explicit overrides."""
    if case_mode == "layout_inheritance":
        expected_dp_batch = 8
        assert specs.align_batch_to_dp(1, 8) == expected_dp_batch
        layout = advisor.ParallelLayout(
            tp=1,
            ep=8,
            dp=8,
            execution="ced",
            host_table_hbm_overrides=(("engram_l1", True),),
        )
        aligned_workload = specs.WorkloadSpec(phase="prefill", batch=1).with_layout(
            layout, align_batch=True
        )
        assert aligned_workload.batch == expected_dp_batch
        assert aligned_workload.effective_execution == "ced"
        assert aligned_workload.effective_host_table_hbm_overrides == (
            ("engram_l1", True),
        )
        _, _, _, target_sweep, no_override_sweep = _build_override_sweep_pair(
            "override-vmem-tick-test"
        )
        expected_execution: constants.ExecutionMode = "ced"
        expected_overrides: tuple[tuple[str, bool], ...] = (("engram_l1", True),)
        expected_kv_page_size: int | None = None
    else:
        small_page_size = constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[0]
        _, _, _, ced_override_sweep, no_override_sweep = _build_override_sweep_pair(
            "serialized-override-ticks-test"
        )
        updated_regimes = []
        for entry in ced_override_sweep.regimes:
            if entry.label.startswith("Decode Med"):
                workload_copy = dict(entry.workload)
                workload_copy["execution"] = "full"
                workload_copy["layout_execution"] = "ced"
                workload_copy["host_table_hbm_overrides"] = [["engram_l1", False]]
                workload_copy["layout_host_table_hbm_overrides"] = [["engram_l1", True]]
                workload_copy["kv_page_size"] = small_page_size
                updated_regimes.append(replace(entry, workload=workload_copy))
            else:
                updated_regimes.append(entry)
        target_sweep = replace(ced_override_sweep, regimes=tuple(updated_regimes))
        expected_execution = "full"
        expected_overrides = (("engram_l1", False),)
        expected_kv_page_size = small_page_size

    seen_tick_workloads = _capture_report_evaluate_scopes(monkeypatch)
    rendered_html = report.render_advisor_html(target_sweep)
    assert seen_tick_workloads
    assert all(
        tick_workload.effective_execution == expected_execution
        for tick_workload in seen_tick_workloads
    )
    assert all(
        tick_workload.effective_host_table_hbm_overrides == expected_overrides
        for tick_workload in seen_tick_workloads
    )
    if expected_kv_page_size is not None:
        assert all(
            tick_workload.kv_page_size == expected_kv_page_size
            for tick_workload in seen_tick_workloads
        )
        assert "Adaptive Weight Ring (2,0)" in rendered_html
    else:
        assert "Adaptive Weight Ring (2,0)" not in rendered_html
        assert "Adaptive Weight Ring (2,0)" in report.render_advisor_html(
            no_override_sweep
        )


def test_workbench_phase_map_and_seed_propagate_execution_and_overrides() -> None:
    """Verify workbench phase_map and seed preserve execution and HBM overrides."""
    (
        profile,
        tpu7x,
        ced_override_parallelism,
        ced_override_sweep,
        no_override_sweep,
    ) = _build_override_sweep_pair("override-phase-map-test")
    decode_map = workbench.build_phase_map_payload(
        profile,
        tpu7x,
        ced_override_sweep,
        options=workbench.PhaseMapOptions(phase="decode"),
    )
    decode_cells = decode_map["cells"]
    assert isinstance(decode_cells, list)
    assert decode_cells[0]["recommended_scope"] == "whole_step"
    decode_no_override_map = workbench.build_phase_map_payload(
        profile,
        tpu7x,
        no_override_sweep,
        options=workbench.PhaseMapOptions(phase="decode"),
    )
    decode_no_override_cells = decode_no_override_map["cells"]
    assert isinstance(decode_no_override_cells, list)
    assert decode_no_override_cells[0]["recommended_scope"] != "whole_step"

    prefill_ced_map = workbench.build_phase_map_payload(
        profile,
        tpu7x,
        ced_override_sweep,
        options=workbench.PhaseMapOptions(phase="prefill"),
    )
    prefill_full_sweep = replace(
        ced_override_sweep,
        parallelism=replace(ced_override_parallelism, execution="full"),
    )
    prefill_full_map = workbench.build_phase_map_payload(
        profile,
        tpu7x,
        prefill_full_sweep,
        options=workbench.PhaseMapOptions(phase="prefill"),
    )
    prefill_ced_cells = prefill_ced_map["cells"]
    prefill_full_cells = prefill_full_map["cells"]
    assert isinstance(prefill_ced_cells, list)
    assert isinstance(prefill_full_cells, list)
    assert prefill_ced_cells[0]["recommended_scope"] != "whole_step"
    assert prefill_full_cells[0]["recommended_scope"] == "whole_step"

    dp32_sweep = replace(
        ced_override_sweep,
        parallelism=replace(ced_override_parallelism, dp=32),
        regimes=(),
    )
    seed = workbench.build_workbench_seed(profile, tpu7x, dp32_sweep)
    seed_phase_map = seed["phase_map"]
    assert isinstance(seed_phase_map, dict)
    assert seed_phase_map["cells"]


def test_layer_group_honors_max_rows_per_call_and_reference_scope() -> None:
    """Verify layer_group microbatches at max_rows_per_call and sets ref scope."""
    engram_l1 = build_engram_host_table(shard_axis="tp")
    profile = build_host_table_profile(
        "layer-group-row-cap-test", host_tables=(engram_l1,)
    )
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(
        profile,
        tpu7x,
        options=advisor.RegimeSweepOptions(tp=8, dp=1),
    )
    max_rows_cap = 32
    capped_sweep = advisor.advise_regimes(
        profile,
        tpu7x,
        options=advisor.RegimeSweepOptions(
            tp=8,
            dp=1,
            base_workload=specs.WorkloadSpec(max_rows_per_call=max_rows_cap),
        ),
    )
    assert sweep.vmem_reference_scope == "layer_group"
    assert capped_sweep.vmem_reference_scope == "layer_group"
    assert capped_sweep.max_vmem_tokens == max_rows_cap < sweep.max_vmem_tokens

    uncapped_workload = specs.WorkloadSpec(phase="decode", batch=64, tp=8, context=8192)
    capped_workload = replace(uncapped_workload, max_rows_per_call=max_rows_cap)
    uncapped = scope_map(advisor.evaluate_scopes(profile, uncapped_workload, tpu7x))
    capped = scope_map(advisor.evaluate_scopes(profile, capped_workload, tpu7x))
    assert uncapped["layer_group"].feasible
    assert capped["layer_group"].max_vmem_tokens == max_rows_cap
    assert (
        capped["layer_group"].num_vmem_splits > uncapped["layer_group"].num_vmem_splits
    )
    for scope_name in ("per_op", "single_layer"):
        assert (
            capped[scope_name].max_vmem_tokens == uncapped[scope_name].max_vmem_tokens
        )
        assert (
            capped[scope_name].num_vmem_splits == uncapped[scope_name].num_vmem_splits
        )
        assert capped[scope_name].step_bound_us == uncapped[scope_name].step_bound_us

    html_doc = report.render_advisor_html(capped_sweep)
    first_svg = html_doc.split("</svg>", 1)[0]
    assert "row cap" in first_svg


def test_with_layout_preserves_explicit_execution_and_merges_table_overrides() -> None:
    """Verify with_layout keeps explicit execution and merges table overrides."""
    ced_layout = advisor.ParallelLayout(tp=1, ep=8, dp=8, execution="ced")
    full_layout = advisor.ParallelLayout(tp=1, ep=8, dp=8, execution="full")
    ple_cpu_layout = advisor.ParallelLayout(
        tp=8, ep=8, dp=1, host_table_hbm_overrides=(("ple", False),)
    )
    empty_layout = advisor.ParallelLayout(tp=8, ep=8, dp=1)
    mixed_layout = advisor.ParallelLayout(
        tp=8,
        ep=8,
        dp=1,
        host_table_hbm_overrides=(("ple", False), ("engram", True)),
    )

    assert (
        specs.WorkloadSpec(execution="full").with_layout(ced_layout).effective_execution
        == "full"
    )
    assert specs.WorkloadSpec().with_layout(ced_layout).effective_execution == "ced"
    assert (
        specs.WorkloadSpec()
        .with_layout(ced_layout)
        .with_layout(full_layout)
        .effective_execution
        == "full"
    )
    assert (
        dataclasses.replace(specs.WorkloadSpec(), batch=32)
        .with_layout(ced_layout)
        .effective_execution
        == "ced"
    )
    assert (
        replace(specs.WorkloadSpec(), execution="ced")
        .with_layout(full_layout)
        .effective_execution
        == "ced"
    )
    assert (
        replace(
            specs.WorkloadSpec().with_layout(ced_layout), execution="full"
        ).effective_execution
        == "full"
    )

    assert replace(
        specs.WorkloadSpec(), host_table_hbm_overrides=(("ple", True),)
    ).with_layout(ple_cpu_layout).effective_host_table_hbm_overrides == (("ple", True),)
    merged_workload = specs.WorkloadSpec(
        host_table_hbm_overrides=(("ple", True),)
    ).with_layout(mixed_layout)
    assert dict(merged_workload.effective_host_table_hbm_overrides) == {
        "ple": True,
        "engram": True,
    }
    assert (
        specs.WorkloadSpec()
        .with_layout(ple_cpu_layout)
        .with_layout(empty_layout)
        .effective_host_table_hbm_overrides
        == ()
    )
    assert (
        specs.WorkloadSpec(host_table_hbm_overrides=())
        .with_layout(ple_cpu_layout)
        .effective_host_table_hbm_overrides
        == ()
    )


def test_csa_ced_boundary_uses_explicit_config_or_defaults_zero() -> None:
    """Verify CSA CED boundary uses explicit config and defaults to zero."""
    expected_layers = 40
    expected_explicit_boundary = 12
    candidate_source_layer = 18
    base_text: dict[str, object] = {
        "model_type": "glm_moe_dsa",
        "num_hidden_layers": expected_layers,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 129280,
        "kv_source_layer_ids": list(range(expected_layers)),
        "index_source_layer_ids": list(range(expected_layers)),
        "compress_ratios": [4] * expected_layers,
        "candidate_source_layer_id": candidate_source_layer,
        "candidate_topk_blocks": 16,
        "candidate_block_size": 128,
        "index_topk": 2048,
        "index_n_heads": 8,
        "index_head_dim": 128,
    }
    explicit_boundary_profile = models.parse_hf_config_profile(
        {
            "text_config": {
                **base_text,
                "ced_boundary": expected_explicit_boundary,
            }
        },
        name="csa-explicit-test",
    )
    assert explicit_boundary_profile.ced_boundary == expected_explicit_boundary

    default_ced_profile = models.parse_hf_config_profile(
        {"text_config": base_text},
        name="csa-default-zero-test",
    )
    assert default_ced_profile.ced_boundary == 0


def test_turboquant_rejects_unsupported_kv_page_size() -> None:
    """Verify turboquant_4bit_nc accepts page sizes 16 and 64 and rejects 32."""
    head_dim = 128
    unsupported_page_size = 32
    supported_page_16 = 16
    supported_page_64 = 64

    assert roofline.turboquant_slot_bytes(head_dim, supported_page_16) > 0.0
    assert roofline.turboquant_slot_bytes(head_dim, supported_page_64) > 0.0
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"turboquant_4bit_nc requires kv_page_size in \(16, 64\), got 32",
    ):
        roofline.turboquant_slot_bytes(head_dim, unsupported_page_size)

    profile = models.finalize_model_profile(
        models.ModelProfile(
            name="turboquant-page-size-test",
            num_layers=8,
            hidden_size=4096,
            num_attention_heads=32,
            num_kv_heads=8,
            head_dim=head_dim,
            kv_dtype="turboquant_4bit_nc",
        )
    )
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    unsupported_workload = specs.WorkloadSpec(
        phase="decode", batch=8, tp=8, context=2048, kv_page_size=unsupported_page_size
    )
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"kv_dtype='turboquant_4bit_nc' requires kv_page_size in \(16, 64\)",
    ):
        advisor.evaluate_scopes(profile, unsupported_workload, tpu7x)

    for supported_page_size in (supported_page_16, supported_page_64):
        supported_workload = replace(
            unsupported_workload, kv_page_size=supported_page_size
        )
        assert advisor.evaluate_scopes(profile, supported_workload, tpu7x)


def test_ple_table_bytes_derived_from_hf_ngram_config() -> None:
    """Verify PLE table bytes are derived from HF n-gram vocab base, size, and heads."""
    ple_embed_dim = 2560
    ngram_size = 3
    heads_per_ngram = 8
    ngram_divisible_by = 128
    # One PLE layer needs (ngram_size - 1) * heads_per_ngram = 16 consecutive
    # primes >= 100 (101..179); sum = 2206 -> aligned to 2304 rows of width 160.
    expected_primes = (
        101,
        103,
        107,
        109,
        113,
        127,
        131,
        137,
        139,
        149,
        151,
        157,
        163,
        167,
        173,
        179,
    )
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    aligned_vocab_rows = (
        math.ceil(sum(expected_primes) / ngram_divisible_by) * ngram_divisible_by
    )
    shard_dim = ple_embed_dim // ngram_heads
    expected_ple_bytes = aligned_vocab_rows * shard_dim
    base_text_config: dict[str, object] = {
        "model_type": "qwen3_5_moe_text",
        "num_hidden_layers": 8,
        "hidden_size": 2560,
        "intermediate_size": 7680,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 248320,
        "ple_layer_ids": [2],
        "ple_embed_dim": ple_embed_dim,
        "ple_conv_kernel_size": 4,
        "ngram_vocab_size_base": 100,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "make_ngram_vocab_size_divisible_by": ngram_divisible_by,
    }
    base_config: dict[str, object] = {"text_config": base_text_config}
    ple_profile = models.parse_hf_config_profile(base_config, name="ple-prime-vocab")
    assert ple_profile.host_tables[0].table_bytes_total == expected_ple_bytes

    smaller_vocab_config: dict[str, object] = {
        "text_config": {
            **base_text_config,
            "ngram_vocab_size_base": 10,
        }
    }
    smaller_profile = models.parse_hf_config_profile(
        smaller_vocab_config, name="ple-small"
    )
    assert smaller_profile.host_tables[0].table_bytes_total < expected_ple_bytes

    wider_ngram_config: dict[str, object] = {
        "text_config": {
            **base_text_config,
            "ngram_size": 4,
            "heads_per_ngram": 4,
        }
    }
    wider_profile = models.parse_hf_config_profile(wider_ngram_config, name="ple-wider")
    assert wider_profile.host_tables[0].table_bytes_total != expected_ple_bytes


def test_qsa_select_tokens_matches_non_divisible_budget() -> None:
    """Verify QSA selected token count rounds up to block boundary minus 1."""
    indexer_budget = 2050
    indexer_compress_ratio = 4
    # Indexer block alignment rounds up a full block and subtracts 1 slot.
    expected_select_tokens = (
        indexer_budget // indexer_compress_ratio + 1
    ) * indexer_compress_ratio - 1
    qsa_config: dict[str, object] = {
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "num_hidden_layers": 8,
            "hidden_size": 2560,
            "intermediate_size": 7680,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 248320,
            "indexer_budget": indexer_budget,
            "indexer_compress_ratio": indexer_compress_ratio,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
        }
    }
    profile = models.parse_hf_config_profile(qsa_config, name="qsa-nondiv-test")
    assert profile.sparse_attn is not None
    assert profile.sparse_attn.select_tokens == expected_select_tokens


@pytest.mark.parametrize(
    ("num_kv_heads", "tp_degree", "dcp_degree", "dcp_span", "expected_heads"),
    [
        pytest.param(4, 8, 4, "tp_group", 2, id="tp_group-kv4-tp8-dcp4"),
        pytest.param(4, 8, 8, "tp_group", 4, id="tp_group-kv4-tp8-dcp8"),
        pytest.param(4, 4, 4, "tp_group", 4, id="tp_group-kv4-tp4-dcp4"),
        pytest.param(4, 8, 2, "tp_group", 1, id="tp_group-kv4-tp8-dcp2"),
        pytest.param(4, 8, 1, "tp_group", 1, id="tp_group-kv4-tp8-dcp1"),
        pytest.param(4, 16, 8, "tp_group", 2, id="tp_group-kv4-tp16-dcp8"),
        pytest.param(4, 16, 16, "tp_group", 4, id="tp_group-kv4-tp16-dcp16"),
        pytest.param(4, 4, 2, "tp_group", 2, id="tp_group-kv4-tp4-dcp2"),
        pytest.param(4, 6, 1, "tp_group", 1, id="tp_group-ceil-kv4-tp6-dcp1"),
        pytest.param(4, 6, 2, "tp_group", 2, id="tp_group-ceil-kv4-tp6-dcp2"),
        pytest.param(4, 6, 4, "tp_group", 3, id="tp_group-ceil-kv4-tp6-dcp4"),
        pytest.param(4, 8, 16, "tp_group", 4, id="tp_group-clamp-dcp16-gt-tp8"),
        pytest.param(0, 8, 4, "tp_group", 0, id="tp_group-zero-kv"),
        pytest.param(4, 8, 4, "kv_heads", 2, id="kv_heads-kv4-tp8-dcp4"),
        pytest.param(4, 8, 16, "kv_heads", 4, id="kv_heads-kv4-tp8-dcp16"),
        pytest.param(0, 8, 4, "kv_heads", 0, id="kv_heads-zero-kv"),
        pytest.param(4, 2, 1, "tp_group", 2, id="tp_group-kv4-tp2-dcp1"),
        pytest.param(4, 4, 1, "tp_group", 1, id="tp_group-kv4-tp4-dcp1"),
    ],
)
def test_wide_dcp_kv_heads_per_rank_matches_sharding_rule(
    num_kv_heads: int,
    tp_degree: int,
    dcp_degree: int,
    dcp_span: str,
    expected_heads: int,
) -> None:
    """Verify Wide-DCP KV heads per rank across standard and boundary cases.

    Rules under test:
    - tp_group: min(num_kv_heads, max(1, ceil(num_kv_heads * dcp / tp)))
    - kv_heads: max(1, ceil(num_kv_heads / max(1, tp // min(dcp, tp))))
    """
    assert (
        vmem.wide_dcp_kv_heads_per_rank(num_kv_heads, tp_degree, dcp_degree, dcp_span)
        == expected_heads
    )


def test_sparse_attn_dcp_uses_non_dsa_collective_hop_counts() -> None:
    """Verify non-DSA sparse attention with DCP > 1 counts DCP collective hops."""
    msa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="msa-dcp-hops-test",
            num_layers=4,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
            dcp_span="tp_group",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=128,
                select_tokens=512,
                index_heads=4,
                index_dim=128,
            ),
        )
    )
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    workload_dcp1 = specs.WorkloadSpec(
        phase="decode", batch=8, tp=1, dcp=1, kv_split=1, context=4096
    )
    workload_dcp4 = specs.WorkloadSpec(
        phase="decode", batch=8, tp=1, dcp=4, kv_split=4, context=4096
    )
    report_dcp1 = advisor.advise(msa_profile, workload_dcp1, tpu7x)
    report_dcp4 = advisor.advise(msa_profile, workload_dcp4, tpu7x)

    assert not any(
        item.get("name") == "collective_latency_us"
        for item in report_dcp1.unresolved_assumptions
    )
    assert any(
        item.get("name") == "collective_latency_us"
        for item in report_dcp4.unresolved_assumptions
    )


def test_layer_group_tailoring_guide_recommends_single_layer() -> None:
    """Verify layer_group ref scope avoids repeating layer_group in mid hint."""
    engram_l1 = build_engram_host_table(shard_axis="tp")
    profile = build_host_table_profile(
        "layer-group-guide-test", host_tables=(engram_l1,)
    )
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(
        profile,
        tpu7x,
        options=advisor.RegimeSweepOptions(tp=8, dp=1),
    )
    assert sweep.vmem_reference_scope == "layer_group"
    mid_regime_hint = sweep.tailoring_guide[1]
    assert "scope='single_layer' (" in mid_regime_hint
    assert "or 'layer_group'" not in mid_regime_hint


def test_pcie_h2d_bw_scales_offload_latency_and_validates_positive() -> None:
    """Verify host-table offload H2D time uses ChipSpec.pcie_h2d_bw_bytes_per_s."""
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    expected_default_pcie_bw = 64.0 * BYTES_PER_GB
    assert tpu7x.pcie_h2d_bw_bytes_per_s == expected_default_pcie_bw

    engram_l1 = build_engram_host_table(shard_axis="tp")
    profile = build_host_table_profile(
        "pcie-bw-test", num_layers=8, host_tables=(engram_l1,)
    )
    workload = specs.WorkloadSpec(
        phase="decode",
        batch=1024,
        tp=8,
        context=1024,
        dispatch_regime="zero_floor",
    )
    slow_chip = replace(
        tpu7x,
        bf16_flops_per_s=UNBOUNDED_RATE,
        fp8_flops_per_s=UNBOUNDED_RATE,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        vector_f32_ops_per_s=UNBOUNDED_RATE,
        pcie_h2d_bw_bytes_per_s=32.0 * BYTES_PER_GB,
    )
    fast_chip = replace(slow_chip, pcie_h2d_bw_bytes_per_s=64.0 * BYTES_PER_GB)
    slow_hbm_us = scope_map(advisor.evaluate_scopes(profile, workload, slow_chip))[
        "per_op"
    ].hbm_us
    fast_hbm_us = scope_map(advisor.evaluate_scopes(profile, workload, fast_chip))[
        "per_op"
    ].hbm_us
    assert slow_hbm_us > fast_hbm_us > 0.0
    # slow_hbm_us contributes 1 half-unit and 2 * fast_hbm_us contributes 2 half-units.
    pcie_bw_us_rounding_bound = 3.0 * ROUND_HALF_UNIT_US
    assert slow_hbm_us == pytest.approx(
        2.0 * fast_hbm_us, abs=pcie_bw_us_rounding_bound
    )

    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"requires finite positive pcie_h2d_bw_bytes_per_s, got 0\.0",
    ):
        advisor.resolve_chip_spec(replace(tpu7x, pcie_h2d_bw_bytes_per_s=0.0))


def _build_hbm_only_chip(base_chip: advisor.ChipSpec) -> advisor.ChipSpec:
    """Return a chip spec isolating HBM bandwidth while keeping other units fast."""
    return replace(
        base_chip,
        bf16_flops_per_s=UNBOUNDED_RATE,
        fp8_flops_per_s=UNBOUNDED_RATE,
        int8_flops_per_s=UNBOUNDED_RATE,
        vector_f32_ops_per_s=UNBOUNDED_RATE,
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
    )


def _build_mxu_only_chip(base_chip: advisor.ChipSpec) -> advisor.ChipSpec:
    """Return a chip spec isolating matmul FLOP/s at one uniform FP8 peak rate."""
    return replace(
        base_chip,
        bf16_flops_per_s=base_chip.fp8_flops_per_s,
        int8_flops_per_s=base_chip.fp8_flops_per_s,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        vector_f32_ops_per_s=UNBOUNDED_RATE,
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
    )


def _build_vpu_only_chip(base_chip: advisor.ChipSpec) -> advisor.ChipSpec:
    """Return a chip spec isolating vector unit operations."""
    return replace(
        base_chip,
        bf16_flops_per_s=UNBOUNDED_RATE,
        fp8_flops_per_s=UNBOUNDED_RATE,
        int8_flops_per_s=UNBOUNDED_RATE,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
    )


def _build_csa_hf_config(
    num_layers: int,
    *,
    model_type: str = "glm_moe_dsa",
    ced_boundary: int | None = None,
    sliding_window: int = 0,
) -> dict[str, object]:
    """Build a minimal HF CSA config mapping for parser and CED boundary tests."""
    text_section: dict[str, object] = {
        "model_type": model_type,
        "num_hidden_layers": num_layers,
        "hidden_size": 2048,
        "intermediate_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 129280,
        "kv_source_layer_ids": [0, num_layers // 2],
        "index_source_layer_ids": [0, num_layers // 2],
        "compress_ratios": [2] * (num_layers // 2)
        + [1] * (num_layers - num_layers // 2),
        "index_topk": 512,
        "index_n_heads": 8,
        "index_head_dim": 128,
    }
    if ced_boundary is not None:
        text_section["ced_boundary"] = ced_boundary
    if sliding_window > 0:
        text_section["sliding_window"] = sliding_window
    return {
        "text_config": text_section,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        },
    }


def test_sparse_kv_gather_prefill_uses_query_blocks_not_active_tokens() -> None:
    """Verify sparse KV gather uses query blocks and strict uses kv_read_batches."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    hbm_chip = _build_hbm_only_chip(tpu7x_chip)
    hbm_bandwidth = tpu7x_chip.hbm_bw_bytes_per_s
    num_layers = 1
    hidden_size = 4096
    num_attention_heads = 32
    num_kv_heads = 8
    head_dim = 128
    select_tokens = 512
    kv_record_elems = 512
    kv_elem_bytes = 1.0
    csa_sparse_spec = specs.SparseAttnSpec(
        kind="csa",
        window_tokens=0,
        select_tokens=select_tokens,
        index_heads=0,
        index_dim=0,
        kv_owners=(
            specs.SparseCacheOwner(
                layer=0,
                record_tokens=1.0,
                record_elems=kv_record_elems,
                elem_bytes=kv_elem_bytes,
                record_overhead_bytes=0.0,
                replication="per_rank",
                users=(0,),
            ),
        ),
    )
    csa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="sparse-gather-prefill-test",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            sparse_attn=csa_sparse_spec,
        )
    )
    attention_weight_bytes = (
        2
        * (num_attention_heads * head_dim + num_kv_heads * head_dim)
        * hidden_size
        * constants.DTYPE_BYTES["fp8"]
    )
    prefill_isl = 4096
    prefill_workload = specs.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=prefill_isl,
        tp=1,
        ep=1,
        dp=1,
        pp=1,
        dispatch_regime="zero_floor",
    )
    prefill_query_blocks = math.ceil(prefill_isl / constants.ATTN_TILE_TOKENS)
    aligned_record_bytes = (
        math.ceil((kv_record_elems * kv_elem_bytes) / constants.HBM_CACHELINE_BYTES)
        * constants.HBM_CACHELINE_BYTES
    )
    expected_gather_bytes = prefill_query_blocks * select_tokens * aligned_record_bytes
    prefill_base_act_bytes = (
        4 * 1 * num_layers * prefill_isl * hidden_size * constants.BF16_BYTES
    )
    expected_prefill_hbm_bytes = (
        attention_weight_bytes
        + prefill_base_act_bytes
        + (1.0 + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR) * expected_gather_bytes
    )
    expected_prefill_hbm_us = round(
        (expected_prefill_hbm_bytes / hbm_bandwidth) * 1e6, 2
    )
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    prefill_per_op = scope_map(
        advisor.evaluate_scopes(csa_profile, prefill_workload, hbm_chip)
    )["per_op"]
    assert prefill_per_op.hbm_us == pytest.approx(
        expected_prefill_hbm_us, abs=us_rounding_bound
    )

    doubled_select_profile = models.finalize_model_profile(
        replace(
            csa_profile,
            sparse_attn=replace(csa_sparse_spec, select_tokens=2 * select_tokens),
        )
    )
    doubled_select_per_op = scope_map(
        advisor.evaluate_scopes(doubled_select_profile, prefill_workload, hbm_chip)
    )["per_op"]
    expected_select_delta_us = (
        (1.0 + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR)
        * expected_gather_bytes
        / hbm_bandwidth
    ) * 1e6
    assert (doubled_select_per_op.hbm_us - prefill_per_op.hbm_us) == pytest.approx(
        expected_select_delta_us, abs=us_rounding_bound
    )

    chunk_tokens = 128
    chunked_profile = models.finalize_model_profile(
        replace(
            csa_profile,
            sparse_attn=replace(csa_sparse_spec, select_tokens=8192),
        )
    )
    chunked_workload = specs.WorkloadSpec(
        phase="prefill",
        batch=4,
        isl=prefill_isl,
        chunk_size=chunk_tokens,
        tp=1,
        ep=1,
        dp=1,
        pp=1,
        dispatch_regime="zero_floor",
    )
    kv_read_batches = 1.0
    raw_chunked_ctx = (prefill_isl - chunk_tokens) + (chunk_tokens + 1) / 2.0
    expected_strict_bytes = (
        kv_read_batches * raw_chunked_ctx * (kv_record_elems * kv_elem_bytes)
    )
    chunked_base_act_bytes = (
        4 * 1 * num_layers * chunk_tokens * hidden_size * constants.BF16_BYTES
    )
    expected_chunked_hbm_us = round(
        (
            (attention_weight_bytes + chunked_base_act_bytes + expected_strict_bytes)
            / hbm_bandwidth
        )
        * 1e6,
        2,
    )
    chunked_per_op = scope_map(
        advisor.evaluate_scopes(chunked_profile, chunked_workload, hbm_chip)
    )["per_op"]
    assert chunked_per_op.hbm_us == pytest.approx(
        expected_chunked_hbm_us, abs=us_rounding_bound
    )

    doubled_isl_per_op = scope_map(
        advisor.evaluate_scopes(
            chunked_profile, replace(chunked_workload, isl=2 * prefill_isl), hbm_chip
        )
    )["per_op"]
    expected_isl_delta_us = (
        kv_read_batches
        * prefill_isl
        * (kv_record_elems * kv_elem_bytes)
        / hbm_bandwidth
    ) * 1e6
    assert (doubled_isl_per_op.hbm_us - chunked_per_op.hbm_us) == pytest.approx(
        expected_isl_delta_us, abs=us_rounding_bound
    )


def test_msa_verify_gather_uses_query_blocks() -> None:
    """Verify MSA verify KV gather steps across MSA_VERIFY_BLOCK_TOKENS=8."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    hbm_chip = _build_hbm_only_chip(tpu7x_chip)
    hbm_bandwidth = tpu7x_chip.hbm_bw_bytes_per_s
    num_layers = 1
    hidden_size = 4096
    num_attention_heads = 32
    head_dim = 128
    msa_tile_tokens = constants.ATTN_TILE_TOKENS
    msa_select_tokens = 2048
    msa_verify_block_tokens = 8
    verify_batch = 4
    msa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="msa-verify-gather-test",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_kv_heads=1,
            head_dim=head_dim,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=0,
                select_tokens=msa_select_tokens,
                index_heads=0,
                index_dim=0,
                kv_owners=(
                    specs.SparseCacheOwner(
                        layer=0,
                        record_tokens=float(msa_tile_tokens),
                        record_elems=msa_tile_tokens * 2 * head_dim,
                        elem_bytes=1.0,
                        record_overhead_bytes=0.0,
                        replication="kv_head_group",
                        users=(0,),
                    ),
                ),
            ),
        )
    )
    selected_pages = msa_select_tokens / msa_tile_tokens
    msa_page_bytes = float(msa_tile_tokens * 2 * head_dim)
    msa_weight_bytes = (
        2
        * (num_attention_heads * head_dim + 1 * head_dim)
        * hidden_size
        * constants.DTYPE_BYTES["fp8"]
    )
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    hbm_us_by_spec: dict[int, float] = {}
    spec_count_three = 3
    spec_count_seven = 7
    spec_count_eight = 8
    for verify_spec_tokens in (spec_count_three, spec_count_seven, spec_count_eight):
        verify_tokens_per_req = verify_spec_tokens + 1
        verify_workload = specs.WorkloadSpec(
            phase="verify",
            batch=verify_batch,
            spec_tokens=verify_spec_tokens,
            context=8192,
            tp=1,
            ep=1,
            dp=1,
            pp=1,
            dispatch_regime="zero_floor",
        )
        verify_query_blocks = verify_batch * math.ceil(
            verify_tokens_per_req / msa_verify_block_tokens
        )
        expected_verify_gather_bytes = (
            verify_query_blocks * selected_pages * msa_page_bytes
        )
        verify_active_tokens = verify_batch * verify_tokens_per_req
        verify_base_act_bytes = (
            4
            * 1
            * num_layers
            * verify_active_tokens
            * hidden_size
            * constants.BF16_BYTES
        )
        expected_verify_hbm_us = round(
            (
                (
                    msa_weight_bytes
                    + verify_base_act_bytes
                    + (1.0 + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR)
                    * expected_verify_gather_bytes
                )
                / hbm_bandwidth
            )
            * 1e6,
            2,
        )
        verify_per_op = scope_map(
            advisor.evaluate_scopes(msa_profile, verify_workload, hbm_chip)
        )["per_op"]
        assert verify_per_op.hbm_us == pytest.approx(
            expected_verify_hbm_us, abs=us_rounding_bound
        )
        hbm_us_by_spec[verify_spec_tokens] = verify_per_op.hbm_us

    within_block_act_delta_us = (
        4
        * 1
        * num_layers
        * verify_batch
        * (spec_count_seven - spec_count_three)
        * hidden_size
        * constants.BF16_BYTES
        / hbm_bandwidth
    ) * 1e6
    assert (
        hbm_us_by_spec[spec_count_seven] - hbm_us_by_spec[spec_count_three]
    ) == pytest.approx(within_block_act_delta_us, abs=us_rounding_bound)
    cross_block_gather_plus_act_us = (
        (
            (1.0 + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR)
            * verify_batch
            * selected_pages
            * msa_page_bytes
            + 4 * 1 * num_layers * verify_batch * hidden_size * constants.BF16_BYTES
        )
        / hbm_bandwidth
    ) * 1e6
    assert (
        hbm_us_by_spec[spec_count_eight] - hbm_us_by_spec[spec_count_seven]
    ) == pytest.approx(cross_block_gather_plus_act_us, abs=us_rounding_bound)


def test_msa_homogeneous_owners_align_at_block_granularity_without_1token_pad() -> None:
    """Verify 128-token MSA int4 pages scale headers without 1-token padding."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    tile_tokens = constants.ATTN_TILE_TOKENS
    head_dim = 128
    num_layers = 4
    batch_size = 8
    context_low = 1024
    context_high = 65536
    delta_pages = (
        batch_size * num_layers * (context_high - context_low)
    ) // tile_tokens
    # Each hbm_used_gb rounds to verdict.ROUND_GB_DECIMALS (3), so a difference
    # is within 10 ** -ROUND_GB_DECIMALS GB; unpadded pre-fix drops 0.0655 GB (KV)
    # / 0.0737 GB (combined).
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)

    for kv_head_count in (1, 2, 4):
        explicit_kv_profile = models.finalize_model_profile(
            models.ModelProfile(
                name=f"msa-128-kv-g{kv_head_count}",
                num_layers=num_layers,
                hidden_size=2048,
                num_attention_heads=16,
                num_kv_heads=kv_head_count,
                head_dim=head_dim,
                kv_dtype="int4_per_token_head",
                sparse_attn=specs.SparseAttnSpec(
                    kind="msa",
                    window_tokens=0,
                    select_tokens=2048,
                    index_heads=0,
                    index_dim=0,
                    kv_owners=tuple(
                        specs.SparseCacheOwner(
                            layer=layer_index,
                            record_tokens=float(tile_tokens),
                            record_elems=tile_tokens * 2 * head_dim,
                            elem_bytes=None,
                            record_overhead_bytes=0.0,
                            replication="kv_head_group",
                            users=(layer_index,),
                        )
                        for layer_index in range(num_layers)
                    ),
                ),
            )
        )
        workload_low = specs.WorkloadSpec(
            phase="decode", batch=batch_size, tp=1, dcp=1, context=context_low
        )
        workload_high = replace(workload_low, context=context_high)
        delta_gb = (
            advisor.advise(explicit_kv_profile, workload_high, tpu7x_chip).hbm_used_gb
            - advisor.advise(explicit_kv_profile, workload_low, tpu7x_chip).hbm_used_gb
        )
        expected_kv_page_bytes = (
            tile_tokens * 2 * head_dim * 0.5 * kv_head_count
            + constants.INT4_SCALE_PAGE_BYTES_PER_TOK * tile_tokens
        )
        assert expected_kv_page_bytes % constants.HBM_CACHELINE_BYTES == 0
        expected_delta_gb = (delta_pages * expected_kv_page_bytes) / BYTES_PER_GB
        assert gb_rounding_bound <= 0.01 * expected_delta_gb
        assert delta_gb == pytest.approx(expected_delta_gb, abs=gb_rounding_bound)

    index_dim = 128
    explicit_combined_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="msa-128-kv-plus-index",
            num_layers=num_layers,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=1,
            head_dim=head_dim,
            kv_dtype="int4_per_token_head",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=0,
                select_tokens=2048,
                index_heads=4,
                index_dim=index_dim,
                kv_owners=tuple(
                    specs.SparseCacheOwner(
                        layer=layer_index,
                        record_tokens=float(tile_tokens),
                        record_elems=tile_tokens * 2 * head_dim,
                        elem_bytes=None,
                        record_overhead_bytes=0.0,
                        replication="kv_head_group",
                        users=(layer_index,),
                    )
                    for layer_index in range(num_layers)
                ),
                index_owners=tuple(
                    specs.SparseCacheOwner(
                        layer=layer_index,
                        record_tokens=float(tile_tokens),
                        record_elems=tile_tokens * index_dim,
                        elem_bytes=None,
                        record_overhead_bytes=0.0,
                        replication="per_rank",
                        users=(layer_index,),
                    )
                    for layer_index in range(num_layers)
                ),
            ),
        )
    )
    combined_delta_gb = (
        advisor.advise(
            explicit_combined_profile,
            specs.WorkloadSpec(
                phase="decode", batch=batch_size, tp=1, dcp=1, context=context_high
            ),
            tpu7x_chip,
        ).hbm_used_gb
        - advisor.advise(
            explicit_combined_profile,
            specs.WorkloadSpec(
                phase="decode", batch=batch_size, tp=1, dcp=1, context=context_low
            ),
            tpu7x_chip,
        ).hbm_used_gb
    )
    expected_kv_g1_page_bytes = (
        tile_tokens * 2 * head_dim * 0.5
        + constants.INT4_SCALE_PAGE_BYTES_PER_TOK * tile_tokens
    )
    expected_index_page_bytes = (
        tile_tokens * index_dim * 0.5
        + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES * tile_tokens
    )
    expected_combined_delta_gb = (
        delta_pages * (expected_kv_g1_page_bytes + expected_index_page_bytes)
    ) / BYTES_PER_GB
    assert gb_rounding_bound <= 0.01 * expected_combined_delta_gb
    assert combined_delta_gb == pytest.approx(
        expected_combined_delta_gb, abs=gb_rounding_bound
    )


def test_msa_homogeneous_gather_scales_linearly_with_batch() -> None:
    """Verify homogeneous MSA int4 gather matches HBM bytes and batch linearity."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    hbm_chip = _build_hbm_only_chip(tpu7x_chip)
    tile_tokens = constants.ATTN_TILE_TOKENS
    head_dim = 128
    index_dim = 128
    batch_size = 8
    hidden_size = 2048
    num_attention_heads = 16
    select_tokens = 2048
    context_tokens = 8192
    expected_kv_g1_page_bytes = (
        tile_tokens * 2 * head_dim * 0.5
        + constants.INT4_SCALE_PAGE_BYTES_PER_TOK * tile_tokens
    )
    homogeneous_msa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="msa-homogeneous-block-granularity",
            num_layers=1,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_kv_heads=1,
            head_dim=head_dim,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="int4_per_token_head",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=0,
                select_tokens=select_tokens,
                index_heads=4,
                index_kv_heads=1,
                index_dim=index_dim,
            ),
        )
    )
    gather_workload = specs.WorkloadSpec(
        phase="decode",
        batch=batch_size,
        tp=1,
        dcp=1,
        context=context_tokens,
        dispatch_regime="zero_floor",
    )
    selected_pages = select_tokens / tile_tokens
    expected_kv_gather_bytes = batch_size * selected_pages * expected_kv_g1_page_bytes
    expected_index_read_bytes = (
        batch_size
        * context_tokens
        * (index_dim * 0.5 + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES)
    )
    expected_dsa_act_bytes = (
        constants.PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES * batch_size * context_tokens
        + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR * expected_kv_gather_bytes
    )
    expected_weight_bytes = (
        2 * (num_attention_heads * head_dim + 1 * head_dim) * hidden_size
        + (4 + 1) * index_dim * hidden_size
    ) * constants.DTYPE_BYTES["fp8"]
    expected_base_act_bytes = (
        4 * 1 * 1 * batch_size * hidden_size * constants.BF16_BYTES
    )
    expected_hbm_us = round(
        (
            (
                expected_weight_bytes
                + expected_kv_gather_bytes
                + expected_index_read_bytes
                + expected_base_act_bytes
                + expected_dsa_act_bytes
            )
            / tpu7x_chip.hbm_bw_bytes_per_s
        )
        * 1e6,
        2,
    )
    homogeneous_per_op = scope_map(
        advisor.evaluate_scopes(homogeneous_msa_profile, gather_workload, hbm_chip)
    )["per_op"]
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert homogeneous_per_op.hbm_us == pytest.approx(
        expected_hbm_us, abs=us_rounding_bound
    )
    doubled_gather_per_op = scope_map(
        advisor.evaluate_scopes(
            homogeneous_msa_profile,
            replace(gather_workload, batch=2 * batch_size),
            hbm_chip,
        )
    )["per_op"]
    # 2 * batch_8 - batch_16 cancels batch-linear terms; 3 half-units enter.
    assert (
        2.0 * homogeneous_per_op.hbm_us - doubled_gather_per_op.hbm_us
    ) == pytest.approx(
        (expected_weight_bytes / tpu7x_chip.hbm_bw_bytes_per_s) * 1e6,
        abs=3.0 * ROUND_HALF_UNIT_US,
    )


def test_pcp_sharding_on_qsa_prefill() -> None:
    """Verify PCP shards KV/index resident and index reads without double-dividing."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    hbm_chip = _build_hbm_only_chip(tpu7x_chip)
    mxu_chip = _build_mxu_only_chip(tpu7x_chip)
    num_layers, hidden_size, num_attention_heads, num_kv_heads, head_dim = (
        2,
        2048,
        16,
        4,
        128,
    )
    select_tokens, index_heads, index_kv_heads, index_dim, compress_ratio = (
        2048,
        4,
        1,
        128,
        4,
    )
    qsa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="qsa-pcp-sharding",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            sparse_attn=specs.SparseAttnSpec(
                kind="qsa",
                window_tokens=0,
                select_tokens=select_tokens,
                index_heads=index_heads,
                index_kv_heads=index_kv_heads,
                index_dim=index_dim,
                index_compress_ratio=compress_ratio,
            ),
        )
    )
    pcp_degree, pcp_hbm_batch, isl_low, isl_high = 4, 32, 1024, 16384
    # Each hbm_used_gb rounds to verdict.ROUND_GB_DECIMALS (3), so a difference
    # is within 10 ** -ROUND_GB_DECIMALS GB; missing PCP resident sharding leaves
    # pcp=4 unsharded (0.8493 GB above expected).
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    expected_token_bytes = (
        2 * num_kv_heads * head_dim * constants.DTYPE_BYTES["fp8"]
        + index_dim * constants.FP32_BYTES / compress_ratio
    )
    expected_pcp1_delta_gb = (
        pcp_hbm_batch * num_layers * (isl_high - isl_low) * expected_token_bytes
    ) / BYTES_PER_GB

    prefill_isl = 8192
    unbounded_attn_tokens = (prefill_isl + 1) / 2.0
    attn_params = (
        2 * (num_attention_heads * head_dim + num_kv_heads * head_dim) * hidden_size
    )
    indexer_key_weight_params = (index_heads + index_kv_heads) * index_dim * hidden_size
    attn_weight_bytes = num_layers * attn_params * constants.DTYPE_BYTES["fp8"]
    indexer_key_weight_bytes = (
        num_layers * indexer_key_weight_params * constants.BF16_BYTES
    )
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    compute_us_by_pcp: dict[int, float] = {}
    for current_pcp in (1, pcp_degree):
        hbm_delta_gb = (
            advisor.advise(
                qsa_profile,
                specs.WorkloadSpec(
                    phase="prefill",
                    batch=pcp_hbm_batch,
                    isl=isl_high,
                    tp=1,
                    pcp=current_pcp,
                ),
                tpu7x_chip,
            ).hbm_used_gb
            - advisor.advise(
                qsa_profile,
                specs.WorkloadSpec(
                    phase="prefill",
                    batch=pcp_hbm_batch,
                    isl=isl_low,
                    tp=1,
                    pcp=current_pcp,
                ),
                tpu7x_chip,
            ).hbm_used_gb
        )
        expected_delta_gb = expected_pcp1_delta_gb / float(current_pcp)
        assert gb_rounding_bound <= 0.01 * expected_delta_gb
        assert hbm_delta_gb == pytest.approx(expected_delta_gb, abs=gb_rounding_bound)

        active_tokens = prefill_isl // current_pcp
        gather_blocks = math.ceil(active_tokens / constants.ATTN_TILE_TOKENS)
        workload = specs.WorkloadSpec(
            phase="prefill",
            batch=1,
            isl=prefill_isl,
            tp=1,
            pcp=current_pcp,
            dispatch_regime="zero_floor",
        )
        index_read_bytes = (
            num_layers
            * ((unbounded_attn_tokens / compress_ratio) / current_pcp)
            * (index_dim * constants.FP32_BYTES)
        )
        kv_gather_bytes = (
            num_layers
            * gather_blocks
            * select_tokens
            * (num_kv_heads * 2 * head_dim * 1.0)
        )
        # Indexer scores compressed records (1 / compress_ratio) over unbounded ctx.
        dsa_act_bytes = (
            constants.PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
            * num_layers
            * active_tokens
            * (unbounded_attn_tokens / compress_ratio)
            + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR * kv_gather_bytes
        )
        base_act_bytes = (
            4 * 1 * num_layers * active_tokens * hidden_size * constants.BF16_BYTES
        )
        expected_hbm_us = round(
            (
                (
                    attn_weight_bytes
                    + indexer_key_weight_bytes
                    + index_read_bytes
                    + kv_gather_bytes
                    + base_act_bytes
                    + dsa_act_bytes
                )
                / tpu7x_chip.hbm_bw_bytes_per_s
            )
            * 1e6,
            2,
        )
        hbm_per_op = scope_map(
            advisor.evaluate_scopes(qsa_profile, workload, hbm_chip)
        )["per_op"]
        assert hbm_per_op.hbm_us == pytest.approx(
            expected_hbm_us, abs=us_rounding_bound
        )

        flops_kv = (
            2.0
            * num_layers
            * float(select_tokens)
            * 2.0
            * active_tokens
            * (num_attention_heads * head_dim)
        )
        flops_indexer = (
            num_layers
            * 2.0
            * active_tokens
            * index_heads
            * index_dim
            * (unbounded_attn_tokens / compress_ratio)
        )
        total_flops = (
            2.0
            * active_tokens
            * (num_layers * attn_params + num_layers * indexer_key_weight_params)
            + flops_kv
            + flops_indexer
        )
        expected_compute_us = round((total_flops / mxu_chip.fp8_flops_per_s) * 1e6, 2)
        mxu_per_op = scope_map(
            advisor.evaluate_scopes(qsa_profile, workload, mxu_chip)
        )["per_op"]
        assert mxu_per_op.compute_us == pytest.approx(
            expected_compute_us, abs=us_rounding_bound
        )
        compute_us_by_pcp[current_pcp] = mxu_per_op.compute_us

    assert compute_us_by_pcp[1] == pytest.approx(
        pcp_degree * compute_us_by_pcp[pcp_degree],
        abs=float(pcp_degree + 1) * ROUND_HALF_UNIT_US,
    )


def test_sparse_attn_scales_kv_and_indexer_with_pcp_and_kind_tp_sharding() -> None:
    """Verify PCP sharding splits resident/read vs gather and matches kind TP."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    mxu_chip = _build_mxu_only_chip(tpu7x_chip)

    qsa_tp_degree = 4
    qsa_layers = 2
    qsa_hidden = 2048
    qsa_attn_heads = 16
    qsa_kv_heads = 4
    qsa_head_dim = 128
    qsa_idx_heads = 4
    qsa_idx_kv_heads = 1
    qsa_idx_dim = 128
    qsa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="qsa-replicated-tp-check",
            num_layers=qsa_layers,
            hidden_size=qsa_hidden,
            num_attention_heads=qsa_attn_heads,
            num_kv_heads=qsa_kv_heads,
            head_dim=qsa_head_dim,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            sparse_attn=specs.SparseAttnSpec(
                kind="qsa",
                window_tokens=0,
                select_tokens=512,
                index_heads=qsa_idx_heads,
                index_kv_heads=qsa_idx_kv_heads,
                index_dim=qsa_idx_dim,
                index_compress_ratio=4,
            ),
        )
    )
    qsa_local_attn_params = (
        qsa_hidden
        * 2
        * (
            (qsa_attn_heads // qsa_tp_degree) * qsa_head_dim
            + (qsa_kv_heads // qsa_tp_degree) * qsa_head_dim
        )
    )
    qsa_unsharded_idx_kw_params = (
        (qsa_idx_heads + qsa_idx_kv_heads) * qsa_idx_dim * qsa_hidden
    )
    expected_qsa_weight_gb = round(
        (
            qsa_layers * qsa_local_attn_params * constants.DTYPE_BYTES["fp8"]
            + qsa_layers * qsa_unsharded_idx_kw_params * constants.BF16_BYTES
        )
        / BYTES_PER_GB,
        4,
    )
    # ScopeEstimate.step_weight_gb rounds weight totals to 4 decimals; two terms enter.
    step_weight_gb_rounding_bound = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB
    qsa_per_op = scope_map(
        advisor.evaluate_scopes(
            qsa_profile,
            specs.WorkloadSpec(phase="decode", batch=4, tp=qsa_tp_degree, context=1024),
            tpu7x_chip,
        )
    )["per_op"]
    assert qsa_per_op.step_weight_gb == pytest.approx(
        expected_qsa_weight_gb, abs=step_weight_gb_rounding_bound
    )
    qsa_tp1_per_op = scope_map(
        advisor.evaluate_scopes(
            qsa_profile,
            specs.WorkloadSpec(phase="decode", batch=4, tp=1, context=1024),
            tpu7x_chip,
        )
    )["per_op"]
    expected_qsa_tp_saved_weight_gb = (
        qsa_layers
        * (qsa_tp_degree - 1)
        / qsa_tp_degree
        * qsa_hidden
        * 2
        * (qsa_attn_heads * qsa_head_dim + qsa_kv_heads * qsa_head_dim)
        * constants.DTYPE_BYTES["fp8"]
    ) / BYTES_PER_GB
    assert (qsa_tp1_per_op.step_weight_gb - qsa_per_op.step_weight_gb) == pytest.approx(
        expected_qsa_tp_saved_weight_gb, abs=step_weight_gb_rounding_bound
    )

    msa_tp_degree = 4
    msa_hidden = 512
    msa_attn_heads = 16
    msa_kv_heads = 4
    msa_head_dim = 128
    msa_select_tokens = 512
    msa_idx_heads = 4
    msa_idx_kv_heads = 1
    msa_idx_dim = 128
    msa_batch = 64
    msa_context = 131072
    msa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="msa-tp-sharded-score",
            num_layers=1,
            hidden_size=msa_hidden,
            num_attention_heads=msa_attn_heads,
            num_kv_heads=msa_kv_heads,
            head_dim=msa_head_dim,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            dcp_span="tp_group",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=0,
                select_tokens=msa_select_tokens,
                index_heads=msa_idx_heads,
                index_kv_heads=msa_idx_kv_heads,
                index_dim=msa_idx_dim,
            ),
        )
    )
    msa_local_q_dim = (msa_attn_heads // msa_tp_degree) * msa_head_dim
    msa_local_attn_params = msa_hidden * 2 * (msa_local_q_dim + 1 * msa_head_dim)
    msa_local_idx_q_params = (
        math.ceil((msa_idx_heads + msa_idx_kv_heads) * msa_idx_dim / msa_tp_degree)
        * msa_hidden
    )
    msa_flops_kv = 2.0 * float(msa_select_tokens) * 2.0 * msa_batch * msa_local_q_dim
    msa_local_idx_heads = math.ceil(msa_idx_heads / msa_tp_degree)
    msa_flops_idx = 2.0 * msa_batch * msa_local_idx_heads * msa_idx_dim * msa_context
    msa_total_flops = (
        2.0 * msa_batch * (msa_local_attn_params + msa_local_idx_q_params)
        + msa_flops_kv
        + msa_flops_idx
    )
    expected_msa_compute_us = round(
        (msa_total_flops / mxu_chip.fp8_flops_per_s) * 1e6, 2
    )
    msa_workload_tp4 = specs.WorkloadSpec(
        phase="decode",
        batch=msa_batch,
        tp=msa_tp_degree,
        context=msa_context,
        dispatch_regime="zero_floor",
    )
    msa_per_op = scope_map(
        advisor.evaluate_scopes(msa_profile, msa_workload_tp4, mxu_chip)
    )["per_op"]
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert msa_per_op.compute_us == pytest.approx(
        expected_msa_compute_us, abs=us_rounding_bound
    )
    msa_tp1_per_op = scope_map(
        advisor.evaluate_scopes(msa_profile, replace(msa_workload_tp4, tp=1), mxu_chip)
    )["per_op"]
    assert msa_tp1_per_op.compute_us == pytest.approx(
        msa_tp_degree * msa_per_op.compute_us,
        abs=float(msa_tp_degree + 1) * ROUND_HALF_UNIT_US,
    )


def test_csa_indexer_tp_sharding() -> None:
    """Verify CSA indexer shards q/weights_proj/scoring while keeping wk unsharded."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    mxu_chip = _build_mxu_only_chip(tpu7x_chip)
    csa_layers = 12
    csa_linear_layers = 4
    csa_attn_layers = csa_layers - csa_linear_layers
    csa_hidden = 2048
    csa_attn_heads = 32
    csa_kv_heads = 8
    csa_head_dim = 128
    csa_index_heads = 32
    csa_index_dim = 128
    csa_batch = 64
    csa_context = 131072
    shared_owner_span = 2
    # Keep len(csa_index_owners) < csa_attn_layers so owner/layer ratio != 1.0.
    csa_index_owners = tuple(
        specs.SparseCacheOwner(
            layer=layer_index,
            record_tokens=1.0,
            record_elems=csa_index_dim,
            elem_bytes=1.0,
            record_overhead_bytes=4.0,
            replication="per_rank",
            users=(layer_index, layer_index + 1),
        )
        for layer_index in range(0, csa_attn_layers, shared_owner_span)
    )
    assert len(csa_index_owners) < csa_attn_layers
    csa_with_indexer = models.finalize_model_profile(
        models.ModelProfile(
            name="csa-with-indexer",
            num_layers=csa_layers,
            num_linear_layers=csa_linear_layers,
            linear_key_heads=16,
            linear_value_heads=32,
            hidden_size=csa_hidden,
            num_attention_heads=csa_attn_heads,
            num_kv_heads=csa_kv_heads,
            head_dim=csa_head_dim,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=0,
                select_tokens=512,
                index_heads=csa_index_heads,
                index_dim=csa_index_dim,
                index_owners=csa_index_owners,
            ),
        )
    )
    csa_without_indexer = models.finalize_model_profile(
        models.ModelProfile(
            name="csa-no-indexer",
            num_layers=csa_layers,
            num_linear_layers=csa_linear_layers,
            linear_key_heads=16,
            linear_value_heads=32,
            hidden_size=csa_hidden,
            num_attention_heads=csa_attn_heads,
            num_kv_heads=csa_kv_heads,
            head_dim=csa_head_dim,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa", window_tokens=0, select_tokens=512
            ),
        )
    )
    expected_unsharded_index_params = (
        csa_attn_layers * csa_index_heads * csa_index_dim * csa_hidden
        + len(csa_index_owners) * (csa_index_dim + csa_index_heads) * csa_hidden
    )
    assert (
        roofline.compute_decoder_param_count(csa_with_indexer)
        - roofline.compute_decoder_param_count(csa_without_indexer)
        == expected_unsharded_index_params
    )

    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    # Base weight reading contributes 1 half-unit; expected and observed each add 1.
    weight_rounding_bound = 3.0 * ROUND_HALF_UNIT_WEIGHT_GB
    weight_delta_by_tp: dict[int, float] = {}
    compute_delta_by_tp: dict[int, float] = {}
    tp_one = 1
    tp_eight = 8
    for csa_tp_degree in (tp_one, tp_eight):
        csa_workload = specs.WorkloadSpec(
            phase="decode",
            batch=csa_batch,
            tp=csa_tp_degree,
            context=csa_context,
            dispatch_regime="zero_floor",
        )
        csa_base_weight_gb = scope_map(
            advisor.evaluate_scopes(csa_without_indexer, csa_workload, tpu7x_chip)
        )["per_op"].step_weight_gb
        csa_base_weight_bytes = csa_base_weight_gb * BYTES_PER_GB
        csa_sharded_query_params = (
            csa_attn_layers
            * math.ceil(csa_index_heads * csa_index_dim / csa_tp_degree)
            * csa_hidden
        )
        csa_sharded_key_weight_params = (
            csa_attn_layers
            * (len(csa_index_owners) / csa_attn_layers)
            * csa_hidden
            * (csa_index_dim + math.ceil(csa_index_heads / csa_tp_degree))
        )
        expected_csa_weight_gb = round(
            (
                csa_base_weight_bytes
                + csa_sharded_query_params * constants.DTYPE_BYTES["fp8"]
                + csa_sharded_key_weight_params * constants.BF16_BYTES
            )
            / BYTES_PER_GB,
            4,
        )
        csa_with_index_weight_gb = scope_map(
            advisor.evaluate_scopes(csa_with_indexer, csa_workload, tpu7x_chip)
        )["per_op"].step_weight_gb
        assert csa_with_index_weight_gb == pytest.approx(
            expected_csa_weight_gb, abs=weight_rounding_bound
        )

        csa_base_compute_us = scope_map(
            advisor.evaluate_scopes(csa_without_indexer, csa_workload, mxu_chip)
        )["per_op"].compute_us
        csa_index_proj_flops = (
            2.0 * csa_batch * (csa_sharded_query_params + csa_sharded_key_weight_params)
        )
        # Every user attention layer scores against its owner's shared K cache.
        csa_scoring_user_layers = sum(len(owner.users) for owner in csa_index_owners)
        csa_index_score_flops = (
            csa_scoring_user_layers
            * 2.0
            * csa_batch
            * math.ceil(csa_index_heads / csa_tp_degree)
            * csa_index_dim
            * csa_context
        )
        expected_csa_delta_compute_us = (
            (csa_index_proj_flops + csa_index_score_flops) / mxu_chip.fp8_flops_per_s
        ) * 1e6
        csa_with_index_compute_us = scope_map(
            advisor.evaluate_scopes(csa_with_indexer, csa_workload, mxu_chip)
        )["per_op"].compute_us
        compute_delta_us = csa_with_index_compute_us - csa_base_compute_us
        assert compute_delta_us == pytest.approx(
            expected_csa_delta_compute_us, abs=us_rounding_bound
        )
        weight_delta_by_tp[csa_tp_degree] = (
            csa_with_index_weight_gb - csa_base_weight_gb
        )
        compute_delta_by_tp[csa_tp_degree] = compute_delta_us

    assert weight_delta_by_tp[tp_one] > weight_delta_by_tp[tp_eight]
    assert compute_delta_by_tp[tp_one] > compute_delta_by_tp[tp_eight]


def test_layer_group_and_search_reject_groups_crossing_fusion_breaks() -> None:
    """Verify layer_group and search_layer_groups reject partitions crossing breaks."""
    host_table_one = build_engram_host_table()
    host_table_fourteen = build_engram_host_table(
        name="engram_l14",
        layers=(14,),
        table_bytes_total=101_380_404_048,
    )
    profile_with_tables = build_host_table_profile(
        "fusion-break-group-guard",
        ced_boundary=20,
        sparse_attn=specs.SparseAttnSpec(
            kind="csa", window_tokens=128, select_tokens=512
        ),
        host_tables=(host_table_one, host_table_fourteen),
    )
    expected_breaks = (1, 14)
    aligned_groups = (1, 13, 26)
    assert vmem.layer_groups_cross_fusion_breaks((40,), expected_breaks)
    assert vmem.layer_groups_cross_fusion_breaks((20, 20), expected_breaks)
    assert not vmem.layer_groups_cross_fusion_breaks(aligned_groups, expected_breaks)

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    base_decode_workload = specs.WorkloadSpec(
        phase="decode", batch=8, tp=1, dp=8, context=1024
    )
    for straddling_groups in ((40,), (20, 20)):
        straddling_report = advisor.advise(
            profile_with_tables,
            replace(base_decode_workload, layer_groups=straddling_groups),
            tpu7x_chip,
        )
        layer_group_scope = scope_map(straddling_report.scopes)["layer_group"]
        assert not layer_group_scope.feasible
        assert layer_group_scope.support == "outside_core_limits"
        assert "fusion_break" in layer_group_scope.blockers

    aligned_report = advisor.advise(
        profile_with_tables,
        replace(base_decode_workload, layer_groups=aligned_groups),
        tpu7x_chip,
    )
    aligned_layer_group = scope_map(aligned_report.scopes)["layer_group"]
    assert aligned_layer_group.feasible
    assert "fusion_break" not in aligned_layer_group.blockers

    search_report = advisor.search_layer_groups(
        profile_with_tables, base_decode_workload, tpu7x_chip
    )
    candidate_partitions = {
        candidate.layer_groups: candidate for candidate in search_report.candidates
    }
    assert aligned_groups in candidate_partitions
    assert candidate_partitions[aligned_groups].feasible
    for candidate in search_report.candidates:
        if vmem.layer_groups_cross_fusion_breaks(
            candidate.layer_groups, expected_breaks
        ):
            assert not candidate.feasible
    assert search_report.best is not None
    assert not vmem.layer_groups_cross_fusion_breaks(
        search_report.best.layer_groups, expected_breaks
    )

    prime_ced_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="prime-ced-break-search",
            num_layers=40,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
            ced_boundary=17,
            sparse_attn=specs.SparseAttnSpec(
                kind="csa", window_tokens=128, select_tokens=512
            ),
        )
    )
    ced_search_report = advisor.search_layer_groups(
        prime_ced_profile,
        specs.WorkloadSpec(
            phase="prefill", batch=1, isl=4096, tp=8, dp=1, execution="ced"
        ),
        tpu7x_chip,
    )
    ced_candidates = {
        candidate.layer_groups: candidate for candidate in ced_search_report.candidates
    }
    assert (17, 23) in ced_candidates
    assert ced_candidates[(17, 23)].feasible
    assert ced_search_report.best is not None
    assert ced_search_report.best.layer_groups == (17, 23)


def test_ced_scales_collectives_activations_vpu_and_multi_request_prefill() -> None:
    """Verify CED scales AR/A2A collectives, activations, VPU ops, and batched tails."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    zero_latency_chip = replace(
        tpu7x_chip,
        collective_latency_s=0.0,
        collective_latency_us_bracket=(0.0, 0.0),
    )
    vpu_chip = _build_vpu_only_chip(tpu7x_chip)
    mxu_chip = _build_mxu_only_chip(tpu7x_chip)

    num_layers = 40
    ced_boundary = 20
    window_tokens = 128
    prefill_isl = 4096
    expected_ced_scale = (
        ced_boundary * prefill_isl + (num_layers - ced_boundary) * window_tokens
    ) / (num_layers * prefill_isl)
    ced_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="ced-full-scaling-test",
            num_layers=num_layers,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
            intermediate_size=4096,
            moe_intermediate_size=1024,
            num_experts=16,
            top_k=2,
            num_moe_layers=num_layers,
            weight_dtype="bf16",
            expert_dtype="bf16",
            ced_boundary=ced_boundary,
            sparse_attn=specs.SparseAttnSpec(
                kind="csa", window_tokens=window_tokens, select_tokens=0
            ),
        )
    )

    act_full_workload = specs.WorkloadSpec(
        phase="prefill",
        execution="full",
        batch=1,
        isl=prefill_isl,
        tp=1,
        dp=1,
        ep=1,
        vmem_budget_mib=16.0,
        dispatch_regime="zero_floor",
    )
    act_ced_workload = replace(act_full_workload, execution="ced")
    act_full_scopes = scope_map(
        advisor.evaluate_scopes(ced_profile, act_full_workload, tpu7x_chip)
    )
    act_ced_scopes = scope_map(
        advisor.evaluate_scopes(ced_profile, act_ced_workload, tpu7x_chip)
    )
    # ScopeEstimate.act_hbm_mb rounds to 3 decimals; scaling adds <= 2 half-units.
    act_hbm_mb_decimals = 3
    act_hbm_mb_half_unit = 0.5 * 10.0 ** (-act_hbm_mb_decimals)
    act_hbm_mb_rounding_bound = (1.0 + expected_ced_scale) * act_hbm_mb_half_unit
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert act_ced_scopes["per_op"].act_hbm_mb == pytest.approx(
        expected_ced_scale * act_full_scopes["per_op"].act_hbm_mb,
        abs=act_hbm_mb_rounding_bound,
    )
    assert act_ced_scopes["layer_group"].act_hbm_mb == pytest.approx(
        expected_ced_scale * act_full_scopes["layer_group"].act_hbm_mb,
        abs=act_hbm_mb_rounding_bound,
    )

    all_reduce_full_workload = specs.WorkloadSpec(
        phase="prefill",
        execution="full",
        batch=1,
        isl=prefill_isl,
        tp=8,
        dp=1,
        ep=8,
        dispatch_regime="zero_floor",
    )
    all_reduce_ced_workload = replace(all_reduce_full_workload, execution="ced")
    all_reduce_full_per_op = scope_map(
        advisor.evaluate_scopes(
            ced_profile, all_reduce_full_workload, zero_latency_chip
        )
    )["per_op"]
    all_reduce_ced_per_op = scope_map(
        advisor.evaluate_scopes(ced_profile, all_reduce_ced_workload, zero_latency_chip)
    )["per_op"]
    assert all_reduce_ced_per_op.comm_us == pytest.approx(
        expected_ced_scale * all_reduce_full_per_op.comm_us, abs=us_rounding_bound
    )

    all_to_all_full_workload = specs.WorkloadSpec(
        phase="prefill",
        execution="full",
        batch=8,
        isl=prefill_isl,
        tp=1,
        dp=8,
        ep=8,
        dispatch_regime="zero_floor",
    )
    all_to_all_ced_workload = replace(all_to_all_full_workload, execution="ced")
    all_to_all_full_per_op = scope_map(
        advisor.evaluate_scopes(
            ced_profile, all_to_all_full_workload, zero_latency_chip
        )
    )["per_op"]
    all_to_all_ced_per_op = scope_map(
        advisor.evaluate_scopes(ced_profile, all_to_all_ced_workload, zero_latency_chip)
    )["per_op"]
    assert all_to_all_ced_per_op.comm_us == pytest.approx(
        expected_ced_scale * all_to_all_full_per_op.comm_us, abs=us_rounding_bound
    )

    vpu_full_per_op = scope_map(
        advisor.evaluate_scopes(ced_profile, act_full_workload, vpu_chip)
    )["per_op"]
    vpu_ced_per_op = scope_map(
        advisor.evaluate_scopes(ced_profile, act_ced_workload, vpu_chip)
    )["per_op"]
    assert vpu_ced_per_op.compute_us == pytest.approx(
        expected_ced_scale * vpu_full_per_op.compute_us, abs=us_rounding_bound
    )

    multi_req_isl = 1024
    multi_req_batch = 4
    expected_multi_req_scale = (
        ced_boundary * multi_req_isl + (num_layers - ced_boundary) * window_tokens
    ) / (num_layers * multi_req_isl)
    multi_req_full_workload = specs.WorkloadSpec(
        phase="prefill",
        execution="full",
        batch=multi_req_batch,
        isl=multi_req_isl,
        tp=1,
        dp=1,
        ep=1,
        dispatch_regime="zero_floor",
    )
    multi_req_ced_workload = replace(multi_req_full_workload, execution="ced")
    multi_req_full_per_op = scope_map(
        advisor.evaluate_scopes(ced_profile, multi_req_full_workload, mxu_chip)
    )["per_op"]
    multi_req_ced_per_op = scope_map(
        advisor.evaluate_scopes(ced_profile, multi_req_ced_workload, mxu_chip)
    )["per_op"]
    assert multi_req_ced_per_op.compute_us == pytest.approx(
        expected_multi_req_scale * multi_req_full_per_op.compute_us,
        abs=us_rounding_bound,
    )


def test_ple_multi_layer_replicated_proj_and_pp_stage_table_placement() -> None:
    """Verify multi-layer PLE, Engram projections, replicated TP, and PP staging."""
    ple_layers_count = 3
    hidden_size = 2560
    ple_embed_dim = 1024
    ple_conv_kernel = 4
    hc_streams = 4
    ple_hf_config: dict[str, object] = {
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "num_hidden_layers": 12,
            "hidden_size": hidden_size,
            "intermediate_size": 7680,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 248320,
            "hc_count": hc_streams,
            "hc_lowrank": 320,
            "ple_layer_ids": [2, 6, 10],
            "ple_embed_dim": ple_embed_dim,
            "ple_conv_kernel_size": ple_conv_kernel,
            "ngram_vocab_size_base": 20_000_000,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "make_ngram_vocab_size_divisible_by": 128,
        }
    }
    ple_hf_profile = models.parse_hf_config_profile(ple_hf_config, name="multi-ple-hf")
    ple_table = ple_hf_profile.host_tables[0]
    ngram_size = 3
    int32_token_bytes = 4
    # Conv window: (kernel - 1) * ngram_size vectors of hidden_size * streams
    # in BF16, plus (ngram_size - 1) int32 context token IDs per PLE layer.
    expected_ple_state_bytes = ple_layers_count * (
        (ple_conv_kernel - 1)
        * ngram_size
        * hidden_size
        * hc_streams
        * constants.BF16_BYTES
        + (ngram_size - 1) * int32_token_bytes
    )
    expected_ple_proj_params = (
        ple_layers_count * (hc_streams + 1) * hidden_size * ple_embed_dim
    )
    expected_ple_h2d_bytes = float(ple_layers_count * ple_embed_dim)
    assert ple_table.layers == (1, 5, 9)
    assert ple_table.state_bytes_per_request == expected_ple_state_bytes
    assert ple_table.dense_proj_params == expected_ple_proj_params
    assert ple_table.h2d_bytes_per_token == pytest.approx(expected_ple_h2d_bytes)

    engram_orders = 3
    engram_heads = 8
    engram_dim = 256
    engram_hc_mult = 4
    engram_hidden = 5120
    engram_layer_ids = [1, 14]
    engram_hf_config: dict[str, object] = {
        "text_config": {
            "model_type": "glm_moe_dsa",
            "num_hidden_layers": 20,
            "hidden_size": engram_hidden,
            "intermediate_size": 12288,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hc_mult": engram_hc_mult,
            "hc_sinkhorn_iters": 20,
            "engram_layer_ids": engram_layer_ids,
            "engram_num_embeddings": [1000, 1000],
            "engram_max_ngram_size": engram_orders + 1,
            "engram_n_heads": engram_heads,
            "engram_head_dim": engram_dim,
        }
    }
    engram_hf_profile = models.parse_hf_config_profile(
        engram_hf_config, name="engram-dense-proj-hf"
    )
    expected_engram_proj_params = (
        engram_orders * engram_heads * engram_dim * (engram_hc_mult + 1) * engram_hidden
    )
    assert len(engram_hf_profile.host_tables) == len(engram_layer_ids)
    for engram_table in engram_hf_profile.host_tables:
        assert engram_table.dense_proj_params == expected_engram_proj_params


def test_pp_stage_table_placement() -> None:
    """Verify PLE projection stays replicated on TP and PP stages prorate tables."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    replicated_proj_params = 50_000_000
    base_no_table_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="pp-stage-base",
            num_layers=40,
            hidden_size=4096,
            num_attention_heads=32,
            num_kv_heads=8,
            head_dim=128,
            intermediate_size=0,
        )
    )
    replicated_ple_table = specs.HostTableBreakSpec(
        name="ple",
        layers=(1,),
        table_bytes_total=0,
        h2d_bytes_per_token=0.0,
        hbm_resident=True,
        shard_axis="tp",
        state_bytes_per_request=0,
        dense_proj_params=replicated_proj_params,
        replicated_projection=True,
    )
    replicated_ple_profile = models.finalize_model_profile(
        replace(base_no_table_profile, host_tables=(replicated_ple_table,))
    )
    tp8_workload = specs.WorkloadSpec(phase="decode", batch=8, tp=8, context=1024)
    weight_gb_with_ple = scope_map(
        advisor.evaluate_scopes(replicated_ple_profile, tp8_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    weight_gb_without_ple = scope_map(
        advisor.evaluate_scopes(base_no_table_profile, tp8_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    # Two rounded 4-decimal step_weight_gb values enter the subtraction below.
    step_weight_gb_rounding_bound = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB
    expected_replicated_weight_gb = (
        replicated_proj_params * constants.BF16_BYTES
    ) / BYTES_PER_GB
    assert weight_gb_with_ple - weight_gb_without_ple == pytest.approx(
        expected_replicated_weight_gb, abs=step_weight_gb_rounding_bound
    )

    stage_zero_table = specs.HostTableBreakSpec(
        name="engram_l1",
        layers=(1,),
        table_bytes_total=80_000_000_000,
        h2d_bytes_per_token=8000.0,
        hbm_resident=True,
        shard_axis="tp",
        state_bytes_per_request=1_000_000,
    )
    stage_one_table = replace(stage_zero_table, name="engram_l14", layers=(14,))
    pp4_single_stage_profile = models.finalize_model_profile(
        replace(base_no_table_profile, host_tables=(stage_zero_table,))
    )
    pp4_two_stage_profile = models.finalize_model_profile(
        replace(base_no_table_profile, host_tables=(stage_zero_table, stage_one_table))
    )
    pp4_workload = specs.WorkloadSpec(
        phase="decode", batch=1, tp=1, dp=1, pp=4, context=1
    )
    # Two rounded hbm_used_gb values enter (2 * 0.5 * 10^-ROUND_GB_DECIMALS).
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    assert advisor.advise(
        pp4_two_stage_profile, pp4_workload, tpu7x_chip
    ).hbm_used_gb == pytest.approx(
        advisor.advise(pp4_single_stage_profile, pp4_workload, tpu7x_chip).hbm_used_gb,
        abs=gb_rounding_bound,
    )

    prorated_table_bytes = 30_000_000_000
    prorated_state_bytes = 3_000_000
    prorated_h2d_bytes = 9000.0
    multi_stage_ple_hbm = specs.HostTableBreakSpec(
        name="ple",
        layers=(1, 3, 12),
        table_bytes_total=prorated_table_bytes,
        h2d_bytes_per_token=prorated_h2d_bytes,
        hbm_resident=True,
        shard_axis="tp",
        state_bytes_per_request=prorated_state_bytes,
    )
    prorated_hbm_profile = models.finalize_model_profile(
        replace(base_no_table_profile, host_tables=(multi_stage_ple_hbm,))
    )
    peak_stage_fraction = 2.0 / 3.0
    prorated_hbm_delta_gb = (
        advisor.advise(prorated_hbm_profile, pp4_workload, tpu7x_chip).hbm_used_gb
        - advisor.advise(base_no_table_profile, pp4_workload, tpu7x_chip).hbm_used_gb
    )
    expected_prorated_gb = (
        peak_stage_fraction * (prorated_table_bytes + prorated_state_bytes)
    ) / BYTES_PER_GB
    assert prorated_hbm_delta_gb == pytest.approx(
        expected_prorated_gb, abs=gb_rounding_bound
    )

    pcie_only_chip = replace(
        _build_hbm_only_chip(tpu7x_chip), hbm_bw_bytes_per_s=UNBOUNDED_RATE
    )
    prorated_offload_profile = models.finalize_model_profile(
        replace(
            base_no_table_profile,
            host_tables=(replace(multi_stage_ple_hbm, hbm_resident=False),),
        )
    )
    expected_prorated_h2d_us = round(
        (
            (peak_stage_fraction * prorated_h2d_bytes)
            / tpu7x_chip.pcie_h2d_bw_bytes_per_s
        )
        * 1e6,
        2,
    )
    prorated_per_op = scope_map(
        advisor.evaluate_scopes(
            prorated_offload_profile,
            replace(pp4_workload, dispatch_regime="zero_floor"),
            pcie_only_chip,
        )
    )["per_op"]
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert prorated_per_op.hbm_us == pytest.approx(
        expected_prorated_h2d_us, abs=us_rounding_bound
    )


def test_csa_kv_dtype_override_and_mla_4bit_kv_rejection() -> None:
    """Verify CSA kv_dtype overrides and MLA or invalid-head-dim 4-bit KV rejection."""
    csa_hf_config = _build_csa_hf_config(8, model_type="glm_moe_dsa")
    csa_fp8_profile = models.parse_hf_config_profile(
        csa_hf_config, name="csa-kv-override"
    )
    assert csa_fp8_profile.sparse_attn is not None
    assert all(
        owner.elem_bytes is None for owner in csa_fp8_profile.sparse_attn.kv_owners
    )
    assert all(
        owner.elem_bytes == 1.0 for owner in csa_fp8_profile.sparse_attn.index_owners
    )

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    batch_size = 8
    context_low = 1024
    context_high = 32768
    delta_tokens = batch_size * (context_high - context_low)
    workload_low = specs.WorkloadSpec(
        phase="decode", batch=batch_size, tp=1, context=context_low
    )
    workload_high = replace(workload_low, context=context_high)

    kv_record_elems = 2 * 4 * 128
    index_record_elems = 128
    record_overhead = float(constants.WORD_ALIGN_BYTES)
    index_bytes_per_token = (index_record_elems * 1.0 + record_overhead) / 2.0 + (
        index_record_elems * 1.0 + record_overhead
    ) / 1.0
    expected_slopes_by_dtype = {
        "fp8": (
            (kv_record_elems * 1.0 + record_overhead) / 2.0
            + (kv_record_elems * 1.0 + record_overhead) / 1.0
            + index_bytes_per_token
        ),
        "bf16": (
            (kv_record_elems * 2.0 + record_overhead) / 2.0
            + (kv_record_elems * 2.0 + record_overhead) / 1.0
            + index_bytes_per_token
        ),
        "int4_per_token_head": (
            (
                kv_record_elems * 0.5
                + constants.INT4_SCALE_PAGE_BYTES_PER_TOK * 2.0
                + record_overhead
            )
            / 2.0
            + (
                kv_record_elems * 0.5
                + constants.INT4_SCALE_PAGE_BYTES_PER_TOK * 1.0
                + record_overhead
            )
            / 1.0
            + index_bytes_per_token
        ),
    }
    # Two rounded hbm_used_gb terms (each +-0.5 * 10^-ROUND_GB_DECIMALS) enter
    # measured_slope, giving +-10^-ROUND_GB_DECIMALS * BYTES_PER_GB / delta_tokens.
    slope_rounding_bound = (
        10.0 ** (-verdict.ROUND_GB_DECIMALS) * BYTES_PER_GB
    ) / delta_tokens
    for kv_dtype_name, expected_slope in expected_slopes_by_dtype.items():
        overridden_profile = advisor.resolve_model_profile(
            csa_fp8_profile, kv_dtype=kv_dtype_name
        )
        measured_slope = (
            (
                advisor.advise(
                    overridden_profile, workload_high, tpu7x_chip
                ).hbm_used_gb
                - advisor.advise(
                    overridden_profile, workload_low, tpu7x_chip
                ).hbm_used_gb
            )
            * BYTES_PER_GB
            / delta_tokens
        )
        assert measured_slope == pytest.approx(expected_slope, abs=slope_rounding_bound)

    mla_base_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="mla-4bit-rejection",
            num_layers=4,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=16,
            head_dim=128,
            kv_lora_rank=512,
            q_lora_rank=1536,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
        )
    )
    validation_workload = specs.WorkloadSpec(
        phase="decode", batch=8, tp=8, context=2048
    )
    for four_bit_dtype in sorted(constants.KV_ONLY_DTYPES):
        with pytest.raises(
            errors.MegakernelConfigError,
            match=r"does not support MLA \(kv_lora_rank=512\)",
        ):
            vmem.validate_advise_inputs(
                replace(mla_base_profile, kv_dtype=four_bit_dtype),
                validation_workload,
            )

    gqa_turboquant_base = models.ModelProfile(
        name="gqa-turboquant-head-dim",
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype="turboquant_4bit_nc",
    )
    for invalid_head_dim in (64, 192):
        invalid_profile = models.finalize_model_profile(
            replace(gqa_turboquant_base, head_dim=invalid_head_dim)
        )
        with pytest.raises(
            errors.MegakernelConfigError,
            match="requires power-of-two head_dim >= 128",
        ):
            vmem.validate_advise_inputs(invalid_profile, validation_workload)
    for valid_head_dim in (128, 256):
        valid_profile = models.finalize_model_profile(
            replace(gqa_turboquant_base, head_dim=valid_head_dim)
        )
        vmem.validate_advise_inputs(valid_profile, validation_workload)


@pytest.mark.parametrize(
    ("build_invalid_spec", "expected_error_pattern"),
    [
        pytest.param(
            lambda: specs.SparseCacheOwner(layer=-1),
            r"SparseCacheOwner\.layer must be >= 0",
            id="owner-layer_neg1",
        ),
        pytest.param(
            lambda: specs.SparseCacheOwner(layer=0, record_tokens=0.0),
            r"SparseCacheOwner\.record_tokens must be in > 0",
            id="owner-record_tokens_zero",
        ),
        pytest.param(
            lambda: specs.SparseCacheOwner(layer=0, record_elems=-1),
            r"SparseCacheOwner\.record_elems must be >= 0",
            id="owner-record_elems_neg1",
        ),
        pytest.param(
            lambda: specs.SparseAttnSpec(
                kind=cast("constants.SparseAttnKind", "invalid")
            ),
            r"SparseAttnSpec\.kind must be one of",
            id="sparse_attn-kind_invalid",
        ),
        pytest.param(
            lambda: specs.SparseAttnSpec(kind="msa", window_tokens=-1),
            r"SparseAttnSpec\.window_tokens must be >= 0",
            id="sparse_attn-window_neg1",
        ),
        pytest.param(
            lambda: specs.HyperConnectionSpec(
                kind=cast("constants.HyperConnectionKind", "invalid")
            ),
            r"HyperConnectionSpec\.kind must be one of",
            id="hyper_connection-kind_invalid",
        ),
        pytest.param(
            lambda: specs.HyperConnectionSpec(kind="mhc", num_streams=0),
            r"HyperConnectionSpec\.num_streams must be >= 1",
            id="hyper_connection-streams_zero",
        ),
        pytest.param(
            lambda: specs.HostTableBreakSpec(
                name="",
                layers=(1,),
                table_bytes_total=1024,
                h2d_bytes_per_token=64.0,
            ),
            r"HostTableBreakSpec\.name must be non-empty",
            id="host_table-empty_name",
        ),
        pytest.param(
            lambda: specs.HostTableBreakSpec(
                name="ple",
                layers=(1,),
                table_bytes_total=-1,
                h2d_bytes_per_token=64.0,
            ),
            r"HostTableBreakSpec\.table_bytes_total must be >= 0",
            id="host_table-bytes_neg1",
        ),
    ],
)
def test_spec_post_init_rejects_invalid_fields(
    build_invalid_spec: Callable[[], object],
    expected_error_pattern: str,
) -> None:
    """Verify spec dataclasses reject negative or invalid fields in __post_init__."""
    with pytest.raises(errors.MegakernelConfigError, match=expected_error_pattern):
        build_invalid_spec()


def test_spec_post_init_unknown_host_table_ced_zero_and_serve_cli_flags(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify spec post-init, unknown host tables, ced_boundary=0, and serve flags."""
    with pytest.raises(
        errors.MegakernelConfigError, match=r"SparseCacheOwner\.layer must be >= 0"
    ):
        specs.SparseCacheOwner(layer=-1)

    known_table_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="unknown-table-guard",
            num_layers=8,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
            host_tables=(
                specs.HostTableBreakSpec(
                    name="ple",
                    layers=(1,),
                    table_bytes_total=1024,
                    h2d_bytes_per_token=64.0,
                    hbm_resident=True,
                ),
            ),
        )
    )
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"Unknown host table override\(s\): nonexistent_table",
    ):
        vmem.validate_advise_inputs(
            known_table_profile,
            specs.WorkloadSpec(
                phase="decode",
                batch=8,
                tp=8,
                host_table_hbm_overrides=(("nonexistent_table", True),),
            ),
        )
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"Unknown host table override\(s\): nonexistent_table",
    ):
        cli.main(
            [
                "--model",
                "qwen3.5-397b",
                "--host-table-hbm",
                "nonexistent_table=true",
                "--json",
            ]
        )

    ced_zero_profile = models.parse_hf_config_profile(
        _build_csa_hf_config(40, model_type="glm_moe_dsa", ced_boundary=0),
        name="csa-ced-zero-optout",
    )
    assert ced_zero_profile.ced_boundary == 0
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match=r"ced_boundary \(40\) must lie in \[0, num_layers=40\)",
    ):
        models.parse_hf_config_profile(
            _build_csa_hf_config(40, model_type="glm_moe_dsa", ced_boundary=40),
            name="csa-ced-oob",
        )
    ced_enabled_profile = models.parse_hf_config_profile(
        _build_csa_hf_config(40, model_type="glm_moe_dsa", ced_boundary=20),
        name="csa-ced-explicit",
    )
    with pytest.raises(
        errors.MegakernelConfigError,
        match="execution='ced' does not support pcp > 1",
    ):
        vmem.validate_advise_inputs(
            ced_enabled_profile,
            specs.WorkloadSpec(
                phase="prefill", batch=1, isl=4096, tp=4, pcp=2, execution="ced"
            ),
        )

    main_options_help = " ".join(
        cli.build_parser().format_help().partition("\noptions:\n")[2].split()
    )
    assert (
        "--host-table-hbm HOST_TABLE_HBM "
        "Override host-table HBM residency as <table_name>=hbm|cpu; pass repeatedly"
        in main_options_help
    )

    serve_parser = cli.build_serve_arg_parser()
    parsed_serve = serve_parser.parse_args(
        ["--execution", "ced", "--host-table-hbm", "engram_l1=true"]
    )
    assert parsed_serve.execution == "ced"
    assert parsed_serve.host_table_hbm == ["engram_l1=true"]

    serve_options_help = " ".join(
        serve_parser.format_help().partition("\noptions:\n")[2].split()
    )
    assert "--execution {full,ced}" in serve_options_help
    assert "Step execution mode" in serve_options_help
    assert (
        "--host-table-hbm HOST_TABLE_HBM "
        "Override host-table HBM residency as <table_name>=hbm|cpu; pass repeatedly"
        in serve_options_help
    )

    bad_export_html = tmp_path / "serve_bad_host_table.html"
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"Unknown host table override\(s\): nonexistent_table",
    ):
        cli.main(
            [
                "serve",
                "--model",
                "qwen3.5-397b",
                "--host-table-hbm",
                "nonexistent_table=true",
                "--export-html",
                str(bad_export_html),
            ]
        )
    ced_export_model = "synthetic-serve-ced-export"
    ced_export_config = _build_csa_hf_config(
        40, model_type="glm_moe_dsa", ced_boundary=20, sliding_window=128
    )
    ced_export_config_path = _register_synthetic_config(
        monkeypatch, tmp_path / ced_export_model, ced_export_model, ced_export_config
    )
    full_export_html = tmp_path / "serve_full.html"
    ced_export_html = tmp_path / "serve_ced.html"
    assert (
        cli.main(
            [
                "serve",
                "--config",
                str(ced_export_config_path),
                "--execution",
                "full",
                "--export-html",
                str(full_export_html),
            ]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "serve",
                "--config",
                str(ced_export_config_path),
                "--execution",
                "ced",
                "--export-html",
                str(ced_export_html),
            ]
        )
        == 0
    )
    full_html_text, full_seed = _extract_workbench_seed(full_export_html)
    ced_html_text, ced_seed = _extract_workbench_seed(ced_export_html)
    assert "fusion_break" not in full_html_text
    assert "fusion_break" in ced_html_text
    full_prefill = _json_scope_map(_seed_regime_by_phase(full_seed, "prefill"))
    ced_prefill = _json_scope_map(_seed_regime_by_phase(ced_seed, "prefill"))
    assert full_prefill["whole_step"]["feasible"] is True
    assert ced_prefill["whole_step"]["feasible"] is False
    assert "fusion_break" in (
        specs.as_sequence(ced_prefill["whole_step"]["blockers"]) or ()
    )
    assert specs.scalar_float(
        ced_prefill["per_op"]["compute_us"], "compute_us"
    ) < specs.scalar_float(full_prefill["per_op"]["compute_us"], "compute_us")


def _assert_swa_zero_select_indexer_pricing(
    csa_swa_profile: models.ModelProfile,
    base_decode_workload: specs.WorkloadSpec,
    hbm_chip: specs.ChipSpec,
    weight_bytes: float,
    per_op_base_act_bytes: float,
) -> None:
    """Verify SWA-only and indexed zero-select CSA window and index pricing."""
    sparse_spec = csa_swa_profile.sparse_attn
    assert sparse_spec is not None
    num_layers = csa_swa_profile.num_layers
    hidden_size = csa_swa_profile.hidden_size
    batch_size = base_decode_workload.batch
    window_tokens = sparse_spec.window_tokens
    full_window_read_bytes = (
        num_layers * batch_size * window_tokens * sparse_spec.window_bytes_per_token
    )
    indexer_heads = 4
    indexer_dim = 128

    swa_only_sparse = replace(
        sparse_spec,
        select_tokens=0,
        index_heads=indexer_heads,
        index_dim=indexer_dim,
        kv_owners=(),
        index_owners=(),
    )
    swa_only_profile = models.finalize_model_profile(
        replace(csa_swa_profile, name="swa-only-gated", sparse_attn=swa_only_sparse)
    )
    _assert_scope_hbm_and_act(
        scope_map(
            advisor.evaluate_scopes(swa_only_profile, base_decode_workload, hbm_chip)
        )["per_op"],
        per_op_base_act_bytes,
        weight_bytes + full_window_read_bytes + per_op_base_act_bytes,
        hbm_chip,
    )

    indexer_owner = specs.SparseCacheOwner(
        layer=0,
        record_tokens=1.0,
        record_elems=indexer_dim,
        elem_bytes=1.0,
        replication="per_rank",
        users=(0, 1),
    )
    indexer_weight_bytes = (
        num_layers
        * (
            indexer_heads * indexer_dim * hidden_size
            + round((1.0 / num_layers) * hidden_size * (indexer_dim + indexer_heads))
        )
        * float(constants.BF16_BYTES)
    )
    indexer_read_bytes = (
        num_layers * batch_size * base_decode_workload.context * indexer_dim * 1.0
    )
    indexed_total_bytes = (
        weight_bytes
        + indexer_weight_bytes
        + full_window_read_bytes
        + indexer_read_bytes
        + per_op_base_act_bytes
    )
    for variant_name, variant_select in (
        ("swa-with-indexer-zero-select", 0),
        ("swa-with-indexer-positive-select-no-kv-owners", sparse_spec.select_tokens),
    ):
        indexed_profile = models.finalize_model_profile(
            replace(
                swa_only_profile,
                name=variant_name,
                sparse_attn=replace(
                    swa_only_sparse,
                    select_tokens=variant_select,
                    index_owners=(indexer_owner,),
                ),
            )
        )
        _assert_scope_hbm_and_act(
            scope_map(
                advisor.evaluate_scopes(indexed_profile, base_decode_workload, hbm_chip)
            )["per_op"],
            per_op_base_act_bytes,
            indexed_total_bytes,
            hbm_chip,
        )


def _build_csa_swa_single_price_fixture() -> tuple[
    advisor.ChipSpec,
    models.ModelProfile,
    specs.WorkloadSpec,
    float,
    float,
    float,
    float,
]:
    """Build deterministic CSA+SWA fixture and base byte totals for HBM assertions."""
    hbm_chip = _build_hbm_only_chip(advisor.resolve_chip_spec("tpu7x"))
    num_layers = 2
    hidden_size = 512
    num_heads = 4
    num_kv_heads = 1
    head_dim = 128
    window_tokens = 128
    window_bytes_per_token = 512.0
    select_tokens = 256
    batch_size = 8
    kv_owners = (
        specs.SparseCacheOwner(
            layer=0,
            record_tokens=1.0,
            record_elems=2 * head_dim,
            elem_bytes=float(constants.BF16_BYTES),
            record_overhead_bytes=0.0,
            replication="per_rank",
            users=(0, 1),
        ),
    )
    csa_swa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="csa-swa-single-price",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="bf16",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=window_tokens,
                window_bytes_per_token=window_bytes_per_token,
                window_layers=(0, 1),
                select_tokens=select_tokens,
                index_heads=0,
                index_dim=0,
                kv_owners=kv_owners,
                index_owners=(),
                shared_kv_mqa=True,
            ),
        )
    )
    base_decode_workload = specs.WorkloadSpec(
        phase="decode",
        batch=batch_size,
        tp=1,
        dp=1,
        context=2048,
        dispatch_regime="zero_floor",
    )
    attn_params_per_layer = (
        2 * num_heads * head_dim + 2 * num_kv_heads * head_dim
    ) * hidden_size
    weight_bytes = num_layers * attn_params_per_layer * float(constants.BF16_BYTES)
    whole_step_act_bytes = 2.0 * batch_size * hidden_size * float(constants.BF16_BYTES)
    per_op_base_act_bytes = (
        4.0 * num_layers * batch_size * hidden_size * float(constants.BF16_BYTES)
    )
    return (
        hbm_chip,
        csa_swa_profile,
        base_decode_workload,
        window_bytes_per_token,
        weight_bytes,
        whole_step_act_bytes,
        per_op_base_act_bytes,
    )


@pytest.mark.parametrize(
    (
        "context_len",
        "expected_swa_tokens",
        "expected_kv_tokens",
        "gather_roundtrip_factor",
    ),
    [
        pytest.param(96, 96, 0, 0.0, id="below-window-96"),
        pytest.param(128, 128, 0, 0.0, id="at-window-128"),
        pytest.param(320, 128, 192, 0.0, id="outside-window-320"),
        pytest.param(
            2048,
            128,
            256,
            constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR,
            id="gather-capped-2048",
        ),
    ],
)
def test_csa_swa_window_priced_once_without_gather_double_count(
    context_len: int,
    expected_swa_tokens: int,
    expected_kv_tokens: int,
    gather_roundtrip_factor: float,
) -> None:
    """Verify CSA+SWA prices window once and excludes SWA reads from per_op gather."""
    (
        hbm_chip,
        csa_swa_profile,
        base_decode_workload,
        window_bytes_per_token,
        weight_bytes,
        whole_step_act_bytes,
        per_op_base_act_bytes,
    ) = _build_csa_swa_single_price_fixture()
    num_layers = csa_swa_profile.num_layers
    head_dim = csa_swa_profile.head_dim
    batch_size = base_decode_workload.batch
    workload = replace(base_decode_workload, context=context_len)
    scopes_csa_swa = scope_map(
        advisor.evaluate_scopes(csa_swa_profile, workload, hbm_chip)
    )
    swa_read_bytes = (
        num_layers * batch_size * expected_swa_tokens * window_bytes_per_token
    )
    selected_kv_read_bytes = (
        num_layers
        * batch_size
        * expected_kv_tokens
        * (2 * head_dim * float(constants.BF16_BYTES))
    )
    per_op_gather_act_bytes = gather_roundtrip_factor * selected_kv_read_bytes
    expected_whole_step_hbm_us = _expected_hbm_us(
        weight_bytes + swa_read_bytes + selected_kv_read_bytes + whole_step_act_bytes,
        hbm_chip,
    )
    expected_per_op_hbm_us = _expected_hbm_us(
        weight_bytes
        + swa_read_bytes
        + selected_kv_read_bytes
        + per_op_base_act_bytes
        + per_op_gather_act_bytes,
        hbm_chip,
    )
    expected_per_op_act_mb = round(
        (per_op_base_act_bytes + per_op_gather_act_bytes) / 1e6,
        3,
    )
    assert scopes_csa_swa["whole_step"].hbm_us == pytest.approx(
        expected_whole_step_hbm_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    _assert_rounded_per_op_hbm(
        scopes_csa_swa["per_op"], expected_per_op_act_mb, expected_per_op_hbm_us
    )


def test_csa_swa_zero_select_indexer_pricing() -> None:
    """Verify SWA-only and indexed zero-select CSA+SWA HBM and activation totals."""
    (
        hbm_chip,
        csa_swa_profile,
        base_decode_workload,
        _window_bytes_per_token,
        weight_bytes,
        _whole_step_act_bytes,
        per_op_base_act_bytes,
    ) = _build_csa_swa_single_price_fixture()
    _assert_swa_zero_select_indexer_pricing(
        csa_swa_profile,
        base_decode_workload,
        hbm_chip,
        weight_bytes,
        per_op_base_act_bytes,
    )


def test_sparse_zero_window_tokens_disables_separate_swa_gate() -> None:
    """Zero window_tokens ignores window_bytes_per_token so KV reads match FLOPs."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    hbm_chip = _build_hbm_only_chip(tpu7x_chip)
    num_layers = 2
    hidden_size = 512
    num_heads = 4
    num_kv_heads = 1
    head_dim = 128
    batch_size = 8
    context_tokens = 2048
    window_bytes_per_token = 512.0
    kv_owners = (
        specs.SparseCacheOwner(
            layer=0,
            record_tokens=1.0,
            record_elems=2 * head_dim,
            elem_bytes=float(constants.BF16_BYTES),
            record_overhead_bytes=0.0,
            replication="per_rank",
            users=(0, 1),
        ),
    )
    baseline_no_window = models.finalize_model_profile(
        models.ModelProfile(
            name="csa-no-swa-baseline",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="bf16",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=0,
                window_bytes_per_token=0.0,
                window_layers=(),
                select_tokens=0,
                index_heads=0,
                index_dim=0,
                kv_owners=kv_owners,
                index_owners=(),
                shared_kv_mqa=True,
            ),
        )
    )
    degenerate_window_profiles = (
        models.finalize_model_profile(
            replace(
                baseline_no_window,
                name="csa-zero-window-with-layers",
                sparse_attn=specs.SparseAttnSpec(
                    kind="csa",
                    window_tokens=0,
                    window_bytes_per_token=window_bytes_per_token,
                    window_layers=(0, 1),
                    select_tokens=0,
                    index_heads=0,
                    index_dim=0,
                    kv_owners=kv_owners,
                    index_owners=(),
                    shared_kv_mqa=True,
                ),
            )
        ),
        models.finalize_model_profile(
            replace(
                baseline_no_window,
                name="csa-zero-window-empty-layers",
                sparse_attn=specs.SparseAttnSpec(
                    kind="csa",
                    window_tokens=0,
                    window_bytes_per_token=window_bytes_per_token,
                    window_layers=(),
                    select_tokens=0,
                    index_heads=0,
                    index_dim=0,
                    kv_owners=kv_owners,
                    index_owners=(),
                    shared_kv_mqa=True,
                ),
            )
        ),
    )
    workload = specs.WorkloadSpec(
        phase="decode",
        batch=batch_size,
        tp=1,
        dp=1,
        context=context_tokens,
        dispatch_regime="zero_floor",
    )
    attn_params_per_layer = (
        2 * num_heads * head_dim + 2 * num_kv_heads * head_dim
    ) * hidden_size
    weight_bytes = num_layers * attn_params_per_layer * float(constants.BF16_BYTES)
    kv_read_bytes = (
        num_layers
        * batch_size
        * context_tokens
        * (2 * head_dim * float(constants.BF16_BYTES))
    )
    per_op_base_act_bytes = (
        4.0 * num_layers * batch_size * hidden_size * float(constants.BF16_BYTES)
    )
    whole_step_act_bytes = 2.0 * batch_size * hidden_size * float(constants.BF16_BYTES)
    expected_per_op_hbm_us = round(
        (
            (weight_bytes + kv_read_bytes + per_op_base_act_bytes)
            / hbm_chip.hbm_bw_bytes_per_s
        )
        * 1e6,
        verdict.ROUND_US_DECIMALS,
    )
    expected_whole_step_hbm_us = round(
        (
            (weight_bytes + kv_read_bytes + whole_step_act_bytes)
            / hbm_chip.hbm_bw_bytes_per_s
        )
        * 1e6,
        verdict.ROUND_US_DECIMALS,
    )
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    baseline_report = advisor.advise(baseline_no_window, workload, hbm_chip)
    baseline_scopes = scope_map(baseline_report.scopes)

    for degenerate_profile in degenerate_window_profiles:
        degenerate_report = advisor.advise(degenerate_profile, workload, hbm_chip)
        degenerate_scopes = scope_map(degenerate_report.scopes)
        assert degenerate_scopes["per_op"].hbm_us == pytest.approx(
            expected_per_op_hbm_us, abs=us_rounding_bound
        )
        assert degenerate_scopes["whole_step"].hbm_us == pytest.approx(
            expected_whole_step_hbm_us, abs=us_rounding_bound
        )
        assert degenerate_report.hbm_used_gb == baseline_report.hbm_used_gb
        assert degenerate_scopes["per_op"].hbm_us == baseline_scopes["per_op"].hbm_us
        assert degenerate_scopes["per_op"].compute_us == (
            baseline_scopes["per_op"].compute_us
        )


def _assert_stray_index_owners_and_zero_head_msa(
    unindexed_csa_profile: models.ModelProfile,
    unindexed_workload: specs.WorkloadSpec,
    hbm_chip: specs.ChipSpec,
    unindexed_baseline: tuple[float, float, float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify stray index owners and zero-head MSA match unindexed pricing."""
    expected_unindexed_act_mb, expected_unindexed_us, unindexed_weights = (
        unindexed_baseline
    )
    head_dim = unindexed_csa_profile.head_dim
    unindexed_base_sparse = unindexed_csa_profile.sparse_attn
    assert unindexed_base_sparse is not None
    stray_index_owner = specs.SparseCacheOwner(
        layer=0,
        record_tokens=1.0,
        record_elems=128,
        elem_bytes=1.0,
        replication="per_rank",
        users=(0, 1),
    )
    stray_index_profiles = tuple(
        models.finalize_model_profile(
            replace(
                unindexed_csa_profile,
                name=f"csa-zero-index-{label}-with-stray-owners",
                sparse_attn=replace(
                    unindexed_base_sparse,
                    index_heads=idx_heads,
                    index_dim=idx_dim,
                    index_owners=(stray_index_owner,),
                ),
            )
        )
        for label, idx_heads, idx_dim in (("heads", 0, 128), ("dim", 4, 0))
    )
    decode_resident_workload = specs.WorkloadSpec(
        phase="decode",
        batch=32,
        tp=1,
        dp=1,
        context=8192,
        dispatch_regime="zero_floor",
    )
    baseline_decode_report = advisor.advise(
        unindexed_csa_profile, decode_resident_workload, hbm_chip
    )
    baseline_decode_per_op = scope_map(baseline_decode_report.scopes)["per_op"]
    unit_tp_preset = models.DeploymentPreset(
        decode=models.ParallelLayout(tp=1, ep=1),
        prefill=models.ParallelLayout(tp=1, ep=1),
    )
    kv_wire_mb_decimals = 2
    expected_kv_wire_mb = round(
        (constants.DEFAULT_PREFILL_ISL * (2 * head_dim * float(constants.BF16_BYTES)))
        / 1e6,
        kv_wire_mb_decimals,
    )
    monkeypatch.setitem(
        regimes.DEPLOYMENT_PRESETS, unindexed_csa_profile.name, unit_tp_preset
    )
    baseline_handoff = advisor.advise_regimes(
        unindexed_csa_profile, hbm_chip
    ).disagg_handoff
    assert baseline_handoff is not None
    assert baseline_handoff.kv_wire_mb == pytest.approx(
        expected_kv_wire_mb, abs=10.0 ** (-kv_wire_mb_decimals)
    )

    for stray_profile in stray_index_profiles:
        _assert_rounded_per_op_hbm(
            scope_map(
                advisor.evaluate_scopes(stray_profile, unindexed_workload, hbm_chip)
            )["per_op"],
            expected_unindexed_act_mb,
            expected_unindexed_us,
        )
        stray_decode_report = advisor.advise(
            stray_profile, decode_resident_workload, hbm_chip
        )
        assert stray_decode_report.hbm_used_gb == baseline_decode_report.hbm_used_gb
        assert (
            scope_map(stray_decode_report.scopes)["per_op"].hbm_us
            == baseline_decode_per_op.hbm_us
        )
        monkeypatch.setitem(
            regimes.DEPLOYMENT_PRESETS, stray_profile.name, unit_tp_preset
        )
        stray_handoff = advisor.advise_regimes(stray_profile, hbm_chip).disagg_handoff
        assert stray_handoff is not None
        assert stray_handoff.kv_wire_mb == pytest.approx(
            expected_kv_wire_mb, abs=10.0 ** (-kv_wire_mb_decimals)
        )
        assert stray_handoff.kv_wire_mb == baseline_handoff.kv_wire_mb

    homogeneous_zero_idx_msa = models.finalize_model_profile(
        replace(
            unindexed_csa_profile,
            name="msa-homogeneous-zero-index-heads",
            layer_families=(),
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=0,
                select_tokens=128,
                index_heads=0,
                index_dim=128,
            ),
        )
    )
    assert homogeneous_zero_idx_msa.layer_families == ("msa",)
    _assert_rounded_per_op_hbm(
        scope_map(
            advisor.evaluate_scopes(
                homogeneous_zero_idx_msa, unindexed_workload, hbm_chip
            )
        )["per_op"],
        expected_unindexed_act_mb,
        expected_unindexed_us,
    )
    msa_decode_resident_gb = advisor.advise(
        homogeneous_zero_idx_msa, decode_resident_workload, hbm_chip
    ).hbm_used_gb
    expected_msa_resident_gb = round(
        (
            unindexed_weights
            + 2
            * decode_resident_workload.batch
            * decode_resident_workload.context
            * (2 * head_dim * float(constants.BF16_BYTES))
        )
        / BYTES_PER_GB,
        verdict.ROUND_GB_DECIMALS,
    )
    assert msa_decode_resident_gb == pytest.approx(
        expected_msa_resident_gb, abs=10.0 ** (-verdict.ROUND_GB_DECIMALS)
    )


def _build_ced_scan_cap_profile(
    base_profile: models.ModelProfile,
    max_scan_records: int,
) -> models.ModelProfile:
    """Build a 4-layer CED CSA profile with mixed capped and uncapped index owners."""
    return models.finalize_model_profile(
        models.ModelProfile(
            name="csa-ced-scan-cap-compressed",
            num_layers=4,
            hidden_size=base_profile.hidden_size,
            num_attention_heads=base_profile.num_attention_heads,
            num_kv_heads=base_profile.num_kv_heads,
            head_dim=base_profile.head_dim,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="bf16",
            ced_boundary=2,
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=128,
                window_bytes_per_token=512.0,
                window_layers=(0, 1, 2, 3),
                select_tokens=128,
                index_heads=4,
                index_dim=128,
                kv_owners=(
                    specs.SparseCacheOwner(
                        layer=0,
                        record_tokens=2.0,
                        record_elems=256,
                        elem_bytes=float(constants.BF16_BYTES),
                        users=(0, 1, 2, 3),
                    ),
                ),
                index_owners=(
                    specs.SparseCacheOwner(
                        layer=0,
                        record_tokens=2.0,
                        record_elems=128,
                        elem_bytes=1.0,
                        users=(0, 1),
                        max_scan_records=None,
                    ),
                    specs.SparseCacheOwner(
                        layer=2,
                        record_tokens=1.0,
                        record_elems=128,
                        elem_bytes=1.0,
                        users=(2, 3),
                        max_scan_records=max_scan_records,
                    ),
                ),
                shared_kv_mqa=True,
            ),
        )
    )


def _assert_ced_index_scan_cap_and_params(
    unindexed_csa_profile: models.ModelProfile,
    unindexed_workload: specs.WorkloadSpec,
    hbm_chip: specs.ChipSpec,
) -> None:
    """Verify CED scan-cap pricing and indexer parameter dropping without owners."""
    hidden_size = unindexed_csa_profile.hidden_size
    num_heads = unindexed_csa_profile.num_attention_heads
    num_kv_heads = unindexed_csa_profile.num_kv_heads
    head_dim = unindexed_csa_profile.head_dim
    prefill_isl = unindexed_workload.isl
    num_layers_ced, ced_boundary, window_tokens = 4, 2, 128
    select_tokens, index_heads, index_dim, max_scan_records = 128, 4, 128, 64
    ced_csa_profile = _build_ced_scan_cap_profile(
        unindexed_csa_profile, max_scan_records
    )
    full_per_op = scope_map(
        advisor.evaluate_scopes(
            ced_csa_profile, replace(unindexed_workload, execution="full"), hbm_chip
        )
    )["per_op"]
    ced_per_op = scope_map(
        advisor.evaluate_scopes(
            ced_csa_profile, replace(unindexed_workload, execution="ced"), hbm_chip
        )
    )["per_op"]

    ced_scale = (
        ced_boundary * prefill_isl + (num_layers_ced - ced_boundary) * window_tokens
    ) / (num_layers_ced * prefill_isl)
    total_scanned_records = 2 * (((prefill_isl + 1) / 2.0) / 2.0) + 2 * float(
        max_scan_records
    )
    kv_read_bytes = (
        num_layers_ced
        * math.ceil(prefill_isl / constants.ATTN_TILE_TOKENS)
        * (select_tokens / 2.0)
        * (256 * float(constants.BF16_BYTES))
    )
    kv_roundtrip_bytes = constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR * kv_read_bytes
    base_act_full = (
        4.0 * num_layers_ced * prefill_isl * hidden_size * float(constants.BF16_BYTES)
    )
    indexer_score_act_full = (
        constants.PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
        * prefill_isl
        * total_scanned_records
    )
    fixed_io_bytes = (
        (
            num_layers_ced * (2 * num_heads + 2 * num_kv_heads) * head_dim * hidden_size
            + num_layers_ced * index_heads * index_dim * hidden_size
            + 2 * hidden_size * (index_dim + index_heads)
        )
        * float(constants.BF16_BYTES)
        + num_layers_ced * window_tokens * 512.0
        + total_scanned_records * index_dim * 1.0
        + kv_read_bytes
    )
    for observed_scope, active_scale in ((full_per_op, 1.0), (ced_per_op, ced_scale)):
        act_bytes = (
            base_act_full * active_scale
            + indexer_score_act_full * active_scale
            + kv_roundtrip_bytes
        )
        _assert_scope_hbm_and_act(
            observed_scope, act_bytes, fixed_io_bytes + act_bytes, hbm_chip
        )

    ced_base_sparse = ced_csa_profile.sparse_attn
    assert ced_base_sparse is not None
    ced_without_index_owners = models.finalize_model_profile(
        replace(
            ced_csa_profile,
            name="csa-ced-without-index-owners",
            sparse_attn=replace(ced_base_sparse, index_owners=()),
        )
    )
    ced_zero_indexer = models.finalize_model_profile(
        replace(
            ced_csa_profile,
            name="csa-ced-zero-indexer",
            sparse_attn=replace(
                ced_base_sparse, index_heads=0, index_dim=0, index_owners=()
            ),
        )
    )
    expected_dropped_indexer_params = (
        num_layers_ced * index_heads * index_dim * hidden_size
        + len(ced_base_sparse.index_owners) * hidden_size * (index_dim + index_heads)
    )
    assert (
        roofline.compute_decoder_param_count(ced_csa_profile)
        - roofline.compute_decoder_param_count(ced_without_index_owners)
        == expected_dropped_indexer_params
    )
    assert roofline.compute_decoder_param_count(
        ced_without_index_owners
    ) == roofline.compute_decoder_param_count(ced_zero_indexer)


def test_sparse_indexer_roundtrip_respects_owners_scan_cap_and_ced_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per_op indexer roundtrip checks owners/heads, caps, and CED scale."""
    hbm_chip = _build_hbm_only_chip(advisor.resolve_chip_spec("tpu7x"))
    hidden_size = 512
    num_heads = 4
    num_kv_heads = 1
    head_dim = 128
    prefill_isl = 1024
    gather_blocks = math.ceil(prefill_isl / constants.ATTN_TILE_TOKENS)
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    # ScopeEstimate.act_hbm_mb rounds activation traffic to 3 decimal places.
    act_hbm_mb_decimals = 3
    act_mb_rounding_bound = 10.0 ** (-act_hbm_mb_decimals)

    unindexed_csa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="csa-zero-index-heads-default-dim",
            num_layers=2,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="bf16",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=0,
                select_tokens=128,
                index_heads=0,
                index_dim=128,
                kv_owners=(
                    specs.SparseCacheOwner(
                        layer=0,
                        record_tokens=1.0,
                        record_elems=2 * head_dim,
                        elem_bytes=float(constants.BF16_BYTES),
                        users=(0, 1),
                    ),
                ),
                index_owners=(),
            ),
        )
    )
    unindexed_workload = specs.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=prefill_isl,
        tp=1,
        dp=1,
        dispatch_regime="zero_floor",
    )
    unindexed_per_op = scope_map(
        advisor.evaluate_scopes(unindexed_csa_profile, unindexed_workload, hbm_chip)
    )["per_op"]
    unindexed_weights = (
        2
        * ((2 * num_heads + 2 * num_kv_heads) * head_dim * hidden_size)
        * float(constants.BF16_BYTES)
    )
    unindexed_kv_read = (
        2
        * gather_blocks
        * constants.ATTN_TILE_TOKENS
        * (2 * head_dim * float(constants.BF16_BYTES))
    )
    unindexed_base_act = (
        4.0 * 2 * prefill_isl * hidden_size * float(constants.BF16_BYTES)
    )
    unindexed_kv_rt = constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR * unindexed_kv_read
    expected_unindexed_act_mb = round(
        (unindexed_base_act + unindexed_kv_rt) / 1e6, act_hbm_mb_decimals
    )
    expected_unindexed_us = round(
        (
            (
                unindexed_weights
                + unindexed_kv_read
                + unindexed_base_act
                + unindexed_kv_rt
            )
            / hbm_chip.hbm_bw_bytes_per_s
        )
        * 1e6,
        verdict.ROUND_US_DECIMALS,
    )
    assert unindexed_per_op.act_hbm_mb == pytest.approx(
        expected_unindexed_act_mb, abs=act_mb_rounding_bound
    )
    assert unindexed_per_op.hbm_us == pytest.approx(
        expected_unindexed_us, abs=us_rounding_bound
    )

    _assert_stray_index_owners_and_zero_head_msa(
        unindexed_csa_profile,
        unindexed_workload,
        hbm_chip,
        (expected_unindexed_act_mb, expected_unindexed_us, unindexed_weights),
        monkeypatch,
    )
    _assert_ced_index_scan_cap_and_params(
        unindexed_csa_profile, unindexed_workload, hbm_chip
    )


def test_non_shared_swa_window_scales_by_local_kv_head_fraction() -> None:
    """Verify non-shared SWA window bytes scale by local over total KV heads."""
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    num_layers = 32
    batch_size = 32
    ctx_low = 64
    ctx_high = 256
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)

    tp_exceeds_heads_window_bytes = float(2 * 2 * 128 * constants.BF16_BYTES)
    tp_exceeds_heads_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="swa-nonshared-tp8-nkv2",
            num_layers=num_layers,
            hidden_size=1024,
            num_attention_heads=16,
            num_kv_heads=2,
            head_dim=128,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="bf16",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=ctx_high,
                window_bytes_per_token=tp_exceeds_heads_window_bytes,
                window_layers=tuple(range(num_layers)),
                select_tokens=0,
                shared_kv_mqa=False,
            ),
        )
    )
    tp8_workload_low = specs.WorkloadSpec(
        phase="decode", batch=batch_size, tp=8, dcp=1, context=ctx_low
    )
    tp8_workload_high = replace(tp8_workload_low, context=ctx_high)
    observed_delta_a_gb = (
        advisor.advise(tp_exceeds_heads_profile, tp8_workload_high, tpu7x).hbm_used_gb
        - advisor.advise(tp_exceeds_heads_profile, tp8_workload_low, tpu7x).hbm_used_gb
    )
    # 2 KV heads across TP8 yields ceil(2/8)=1 local KV head per rank (fraction 1/2).
    expected_delta_a_gb = (
        num_layers
        * batch_size
        * (ctx_high - ctx_low)
        * tp_exceeds_heads_window_bytes
        * (1.0 / 2.0)
    ) / BYTES_PER_GB
    assert observed_delta_a_gb == pytest.approx(
        expected_delta_a_gb, abs=gb_rounding_bound
    )

    kv_split_window_bytes = float(2 * 8 * 128 * constants.BF16_BYTES)
    kv_split_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="swa-nonshared-kv-split4",
            num_layers=num_layers,
            hidden_size=1024,
            num_attention_heads=16,
            num_kv_heads=8,
            head_dim=128,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="bf16",
            dcp_span="kv_heads",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=ctx_high,
                window_bytes_per_token=kv_split_window_bytes,
                window_layers=tuple(range(num_layers)),
                select_tokens=0,
                shared_kv_mqa=False,
            ),
        )
    )
    kv_split_no_swa_profile = models.finalize_model_profile(
        replace(
            kv_split_profile,
            name="msa-no-swa-baseline",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=0,
                window_bytes_per_token=0.0,
                window_layers=(),
                select_tokens=0,
                shared_kv_mqa=False,
            ),
        )
    )
    kv_split_low = specs.WorkloadSpec(
        phase="decode", batch=batch_size, tp=8, dcp=4, kv_split=4, context=ctx_low
    )
    kv_split_high = replace(kv_split_low, context=ctx_high)
    observed_delta_b_gb = (
        advisor.advise(kv_split_profile, kv_split_high, tpu7x).hbm_used_gb
        - advisor.advise(kv_split_profile, kv_split_low, tpu7x).hbm_used_gb
    )
    baseline_delta_b_gb = (
        advisor.advise(kv_split_no_swa_profile, kv_split_high, tpu7x).hbm_used_gb
        - advisor.advise(kv_split_no_swa_profile, kv_split_low, tpu7x).hbm_used_gb
    )
    # TP8 with kv_split=4 gives tp // kv_split = 2 groups, 4/8 local heads,
    # and kv_seq_split=4 sequence sharding so total window bytes are conserved.
    expected_kv_owner_delta_gb = (
        num_layers
        * batch_size
        * ((ctx_high - ctx_low) / 4.0)
        * (2 * 4 * 128 * float(constants.BF16_BYTES))
    ) / BYTES_PER_GB
    expected_swa_delta_b_gb = (
        num_layers
        * batch_size
        * ((ctx_high - ctx_low) / 4.0)
        * kv_split_window_bytes
        * (4.0 / 8.0)
    ) / BYTES_PER_GB
    assert (observed_delta_b_gb - baseline_delta_b_gb) == pytest.approx(
        expected_swa_delta_b_gb, abs=2.0 * gb_rounding_bound
    )
    assert observed_delta_b_gb == pytest.approx(
        expected_kv_owner_delta_gb + expected_swa_delta_b_gb, abs=gb_rounding_bound
    )


def test_sparse_owner_record_overhead_scales_consistently_with_replication() -> None:
    """Verify record_overhead_bytes scales across explicit and dtype paths."""
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    num_layers = 8
    num_kv_heads = 4
    head_dim = 128
    batch_size = 16
    ctx_low = 1024
    ctx_high = 17408
    delta_tokens = num_layers * batch_size * (ctx_high - ctx_low)
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)

    def _build_overhead_profile(
        *,
        kv_dtype: str,
        replication: specs.SparseCacheReplication,
        kv_elem_bytes: float | None,
        idx_elem_bytes: float | None,
        overhead_bytes: float,
    ) -> models.ModelProfile:
        """Build a finalized MSA profile with configurable cache owner overhead."""
        return models.finalize_model_profile(
            models.ModelProfile(
                name=(
                    f"overhead-{kv_dtype}-{replication}"
                    f"-{kv_elem_bytes}-{idx_elem_bytes}"
                ),
                num_layers=num_layers,
                hidden_size=1024,
                num_attention_heads=16,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                intermediate_size=0,
                weight_dtype="bf16",
                kv_dtype=kv_dtype,
                sparse_attn=specs.SparseAttnSpec(
                    kind="msa",
                    window_tokens=0,
                    select_tokens=256,
                    index_heads=4,
                    index_dim=head_dim,
                    kv_owners=tuple(
                        specs.SparseCacheOwner(
                            layer=layer_idx,
                            record_tokens=1.0,
                            record_elems=2 * head_dim,
                            elem_bytes=kv_elem_bytes,
                            record_overhead_bytes=overhead_bytes,
                            replication=replication,
                            users=(layer_idx,),
                        )
                        for layer_idx in range(num_layers)
                    ),
                    index_owners=tuple(
                        specs.SparseCacheOwner(
                            layer=layer_idx,
                            record_tokens=1.0,
                            record_elems=head_dim,
                            elem_bytes=idx_elem_bytes,
                            record_overhead_bytes=overhead_bytes,
                            replication=replication,
                            users=(layer_idx,),
                        )
                        for layer_idx in range(num_layers)
                    ),
                ),
            )
        )

    def _delta_gb(profile: models.ModelProfile, tp_degree: int) -> float:
        """Return the HBM GB delta between high and low context workloads."""
        workload_low = specs.WorkloadSpec(
            phase="decode", batch=batch_size, tp=tp_degree, context=ctx_low
        )
        workload_high = replace(workload_low, context=ctx_high)
        return (
            advisor.advise(profile, workload_high, tpu7x).hbm_used_gb
            - advisor.advise(profile, workload_low, tpu7x).hbm_used_gb
        )

    kv_group_overhead_bytes = 4.0
    bf16_explicit = _build_overhead_profile(
        kv_dtype="bf16",
        replication="kv_head_group",
        kv_elem_bytes=float(constants.BF16_BYTES),
        idx_elem_bytes=float(constants.BF16_BYTES),
        overhead_bytes=kv_group_overhead_bytes,
    )
    bf16_derived = _build_overhead_profile(
        kv_dtype="bf16",
        replication="kv_head_group",
        kv_elem_bytes=None,
        idx_elem_bytes=None,
        overhead_bytes=kv_group_overhead_bytes,
    )
    expected_bf16_group_gb = (
        delta_tokens
        * (
            (2 * head_dim * float(constants.BF16_BYTES) + kv_group_overhead_bytes)
            * num_kv_heads
            + (head_dim * float(constants.BF16_BYTES) + kv_group_overhead_bytes)
            * num_kv_heads
        )
    ) / BYTES_PER_GB
    assert _delta_gb(bf16_explicit, 1) == pytest.approx(
        expected_bf16_group_gb, abs=gb_rounding_bound
    )
    assert _delta_gb(bf16_derived, 1) == pytest.approx(
        expected_bf16_group_gb, abs=gb_rounding_bound
    )

    tp_sharded_degree = 4
    tp_sharded_overhead = 16.0
    tp_explicit = _build_overhead_profile(
        kv_dtype="bf16",
        replication="tp_sharded",
        kv_elem_bytes=float(constants.BF16_BYTES),
        idx_elem_bytes=float(constants.BF16_BYTES),
        overhead_bytes=tp_sharded_overhead,
    )
    tp_derived = _build_overhead_profile(
        kv_dtype="bf16",
        replication="tp_sharded",
        kv_elem_bytes=None,
        idx_elem_bytes=None,
        overhead_bytes=tp_sharded_overhead,
    )
    expected_tp_sharded_gb = (
        delta_tokens
        * (
            (2 * head_dim * float(constants.BF16_BYTES) + tp_sharded_overhead)
            / tp_sharded_degree
            + (head_dim * float(constants.BF16_BYTES) + tp_sharded_overhead)
            / tp_sharded_degree
        )
    ) / BYTES_PER_GB
    assert _delta_gb(tp_explicit, tp_sharded_degree) == pytest.approx(
        expected_tp_sharded_gb, abs=gb_rounding_bound
    )
    assert _delta_gb(tp_derived, tp_sharded_degree) == pytest.approx(
        expected_tp_sharded_gb, abs=gb_rounding_bound
    )

    int4_derived = _build_overhead_profile(
        kv_dtype="int4_per_token_head",
        replication="kv_head_group",
        kv_elem_bytes=None,
        idx_elem_bytes=None,
        overhead_bytes=kv_group_overhead_bytes,
    )
    expected_int4_group_gb = (
        delta_tokens
        * (
            (2 * head_dim * 0.5 + kv_group_overhead_bytes) * num_kv_heads
            + constants.INT4_SCALE_PAGE_BYTES_PER_TOK
            + (
                head_dim * 0.5
                + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES
                + kv_group_overhead_bytes
            )
            * num_kv_heads
        )
    ) / BYTES_PER_GB
    assert _delta_gb(int4_derived, 1) == pytest.approx(
        expected_int4_group_gb, abs=gb_rounding_bound
    )

    turboquant_derived = _build_overhead_profile(
        kv_dtype="turboquant_4bit_nc",
        replication="kv_head_group",
        kv_elem_bytes=None,
        idx_elem_bytes=None,
        overhead_bytes=kv_group_overhead_bytes,
    )
    # Packed TurboQuant 4-bit slot (head_dim=128, page_size=64) = 144.0 B/head.
    turboquant_kv_bytes_per_head = 144.0
    expected_turboquant_group_gb = (
        delta_tokens
        * (
            (turboquant_kv_bytes_per_head + kv_group_overhead_bytes) * num_kv_heads
            + (head_dim * 1.0 + kv_group_overhead_bytes) * num_kv_heads
        )
    ) / BYTES_PER_GB
    assert _delta_gb(turboquant_derived, 1) == pytest.approx(
        expected_turboquant_group_gb, abs=gb_rounding_bound
    )


def test_msa_mixed_phase_coalesces_speculative_verify_gather_blocks() -> None:
    """Verify MSA coalesces mixed verify rows while keeping non-spec mixed."""
    hbm_chip = _build_hbm_only_chip(advisor.resolve_chip_spec("tpu7x"))
    num_layers = 2
    hidden_size = 512
    num_heads = 8
    num_kv_heads = 2
    head_dim = 64
    index_heads = 4
    index_dim = 64
    select_tokens = 256
    msa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="msa-mixed-verify-coalesce",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=0,
                select_tokens=select_tokens,
                index_heads=index_heads,
                index_dim=index_dim,
            ),
        )
    )
    batch_size = 4
    context_len = 4096
    chunk_size = 128
    spec_tokens = 7
    mixed_spec_workload = specs.WorkloadSpec(
        phase="mixed",
        batch=batch_size,
        tp=1,
        dp=1,
        isl=context_len,
        chunk_size=chunk_size,
        spec_tokens=spec_tokens,
        context=context_len,
        dispatch_regime="zero_floor",
    )
    mixed_nospec_workload = replace(mixed_spec_workload, spec_tokens=0)

    attn_params = (2 * num_heads + 2 * num_kv_heads) * head_dim * hidden_size
    index_proj_params = (index_heads + 1) * index_dim * hidden_size
    weight_bytes = (
        num_layers
        * (attn_params + index_proj_params)
        * float(constants.DTYPE_BYTES["fp8"])
    )
    index_read_bytes = (
        num_layers
        * batch_size
        * context_len
        * (index_dim * float(constants.DTYPE_BYTES["fp8"]))
    )
    # Two rounded microsecond values enter: advisor hbm_us and rounded expected_us.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    kv_tensors_per_head = 2
    tile_tokens = float(constants.ATTN_TILE_TOKENS)
    mixed_two_block_spec_workload = replace(mixed_spec_workload, spec_tokens=8)

    for workload, verify_rows_per_req in (
        (mixed_spec_workload, spec_tokens + 1),
        (mixed_nospec_workload, 1),
        (mixed_two_block_spec_workload, 9),
    ):
        coalesced_blocks = batch_size * math.ceil(
            verify_rows_per_req / constants.MSA_VERIFY_BLOCK_TOKENS
        ) + math.ceil(chunk_size / constants.ATTN_TILE_TOKENS)
        kv_gather_bytes = (
            num_layers
            * coalesced_blocks
            * (select_tokens / tile_tokens)
            * (
                tile_tokens
                * kv_tensors_per_head
                * num_kv_heads
                * head_dim
                * float(constants.DTYPE_BYTES["fp8"])
            )
        )
        scopes = scope_map(advisor.evaluate_scopes(msa_profile, workload, hbm_chip))
        active_tokens = batch_size * verify_rows_per_req + chunk_size
        whole_step_act = 2.0 * active_tokens * hidden_size * float(constants.BF16_BYTES)
        per_op_base_act = (
            4.0 * num_layers * active_tokens * hidden_size * float(constants.BF16_BYTES)
        )
        per_op_idx_act = (
            constants.PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
            * num_layers
            * active_tokens
            * context_len
        )
        per_op_kv_act = constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR * kv_gather_bytes
        expected_whole_us = round(
            (
                (weight_bytes + index_read_bytes + kv_gather_bytes + whole_step_act)
                / hbm_chip.hbm_bw_bytes_per_s
            )
            * 1e6,
            2,
        )
        expected_per_op_us = round(
            (
                (
                    weight_bytes
                    + index_read_bytes
                    + kv_gather_bytes
                    + per_op_base_act
                    + per_op_idx_act
                    + per_op_kv_act
                )
                / hbm_chip.hbm_bw_bytes_per_s
            )
            * 1e6,
            2,
        )
        assert scopes["whole_step"].hbm_us == pytest.approx(
            expected_whole_us, abs=us_rounding_bound
        )
        assert scopes["per_op"].hbm_us == pytest.approx(
            expected_per_op_us, abs=us_rounding_bound
        )


def test_segment_layers_and_pp_partitions_reject_crossing_fusion_breaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject segment_layers and PP partitions crossing host-table or CED breaks."""
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    expected_reason = "Layer groups cross active host-table or CED fusion break"
    host_break_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="custom-segment-break-test",
            num_layers=20,
            hidden_size=256,
            num_attention_heads=4,
            num_kv_heads=2,
            head_dim=64,
            intermediate_size=512,
            weight_dtype="fp8",
            kv_dtype="fp8",
            host_tables=(
                specs.HostTableBreakSpec(
                    name="host_embedding",
                    layers=(1, 14),
                    table_bytes_total=1024 * 1024,
                    h2d_bytes_per_token=64.0,
                    hbm_resident=False,
                ),
            ),
        )
    )
    segment_crossing_workload = specs.WorkloadSpec(
        phase="decode",
        batch=4,
        tp=1,
        segment_layers=10,
        dispatch_regime="zero_floor",
    )
    segment_scopes = scope_map(
        advisor.evaluate_scopes(
            host_break_profile, segment_crossing_workload, chip_spec
        )
    )
    assert segment_scopes["layer_group"].feasible is False
    assert segment_scopes["layer_group"].reason == expected_reason
    _, segment_blockers = vmem.evaluate_core_legality(
        "layer_group",
        host_break_profile,
        segment_crossing_workload,
        chip_spec,
        vmem.CoreLegalityContext(active_tokens=4, eff_tp=1, ep_dp=1),
    )
    assert "fusion_break" in segment_blockers

    pipeline_crossing_workload = specs.WorkloadSpec(
        phase="decode",
        batch=4,
        tp=1,
        pp=4,
        dispatch_regime="zero_floor",
    )
    pipeline_scopes = scope_map(
        advisor.evaluate_scopes(
            host_break_profile, pipeline_crossing_workload, chip_spec
        )
    )
    assert pipeline_scopes["layer_group"].feasible is False
    assert pipeline_scopes["layer_group"].reason == expected_reason
    _, pipeline_blockers = vmem.evaluate_core_legality(
        "layer_group",
        host_break_profile,
        pipeline_crossing_workload,
        chip_spec,
        vmem.CoreLegalityContext(active_tokens=4, eff_tp=1, ep_dp=1),
    )
    assert "fusion_break" in pipeline_blockers

    aligned_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="custom-segment-aligned-test",
            num_layers=30,
            hidden_size=256,
            num_attention_heads=4,
            num_kv_heads=2,
            head_dim=64,
            intermediate_size=512,
            weight_dtype="fp8",
            kv_dtype="fp8",
            host_tables=(
                specs.HostTableBreakSpec(
                    name="host_embedding",
                    layers=(10, 20),
                    table_bytes_total=1024 * 1024,
                    h2d_bytes_per_token=64.0,
                    hbm_resident=False,
                ),
            ),
        )
    )
    aligned_segment_workload = specs.WorkloadSpec(
        phase="decode",
        batch=4,
        tp=1,
        segment_layers=10,
        dispatch_regime="zero_floor",
    )
    aligned_scopes = scope_map(
        advisor.evaluate_scopes(aligned_profile, aligned_segment_workload, chip_spec)
    )
    assert aligned_scopes["layer_group"].feasible is True
    _, aligned_blockers = vmem.evaluate_core_legality(
        "layer_group",
        aligned_profile,
        aligned_segment_workload,
        chip_spec,
        vmem.CoreLegalityContext(active_tokens=4, eff_tp=1, ep_dp=1),
    )
    assert "fusion_break" not in aligned_blockers

    ced_aligned_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="custom-ced-break-aligned",
            num_layers=40,
            hidden_size=256,
            num_attention_heads=4,
            num_kv_heads=2,
            head_dim=64,
            intermediate_size=512,
            weight_dtype="fp8",
            kv_dtype="fp8",
            ced_boundary=20,
        )
    )
    ced_pipeline_workload = specs.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=256,
        chunk_size=256,
        tp=1,
        pp=2,
        layout_execution="ced",
        dispatch_regime="zero_floor",
    )
    ced_aligned_scopes = scope_map(
        advisor.evaluate_scopes(ced_aligned_profile, ced_pipeline_workload, chip_spec)
    )
    assert ced_aligned_scopes["layer_group"].feasible is True
    _, ced_aligned_blockers = vmem.evaluate_core_legality(
        "layer_group",
        ced_aligned_profile,
        ced_pipeline_workload,
        chip_spec,
        vmem.CoreLegalityContext(active_tokens=256, eff_tp=1, ep_dp=1),
    )
    assert "fusion_break" not in ced_aligned_blockers

    ced_crossing_profile = replace(ced_aligned_profile, ced_boundary=17)
    ced_crossing_scopes = scope_map(
        advisor.evaluate_scopes(ced_crossing_profile, ced_pipeline_workload, chip_spec)
    )
    assert ced_crossing_scopes["layer_group"].feasible is False
    assert ced_crossing_scopes["layer_group"].reason == expected_reason
    _, ced_crossing_blockers = vmem.evaluate_core_legality(
        "layer_group",
        ced_crossing_profile,
        ced_pipeline_workload,
        chip_spec,
        vmem.CoreLegalityContext(active_tokens=256, eff_tp=1, ep_dp=1),
    )
    assert "fusion_break" in ced_crossing_blockers

    kimi_preset = models.DEPLOYMENT_PRESETS["kimi-k3"]
    synthetic_decode_groups = (30, 30)
    synthetic_saturation_groups = (20, 20, 20)
    assert kimi_preset.saturation is not None
    synthetic_partition_preset = replace(
        kimi_preset,
        decode=replace(kimi_preset.decode, layer_groups=synthetic_decode_groups),
        saturation=replace(
            kimi_preset.saturation, layer_groups=synthetic_saturation_groups
        ),
    )
    monkeypatch.setitem(
        verdict.DEPLOYMENT_PRESETS,
        "synthetic-partition-preset",
        synthetic_partition_preset,
    )
    assert (
        verdict.preset_layer_groups(
            "kimi-k3", specs.WorkloadSpec(phase="prefill", dp=1)
        )
        == kimi_preset.prefill.layer_groups
    )
    assert (
        verdict.preset_layer_groups(
            "synthetic-partition-preset", specs.WorkloadSpec(phase="decode", dp=1)
        )
        == synthetic_decode_groups
    )
    assert (
        verdict.preset_layer_groups(
            "synthetic-partition-preset", specs.WorkloadSpec(phase="decode", dp=4)
        )
        == synthetic_saturation_groups
    )
    assert verdict.preset_layer_groups(
        "kimi-k3", specs.WorkloadSpec(phase="decode", layer_groups=(4, 4))
    ) == (4, 4)
    assert (
        verdict.preset_layer_groups("unknown-model", specs.WorkloadSpec(phase="decode"))
        == ()
    )


def test_sparse_attention_vmem_shards_index_heads_and_omits_window_gather() -> None:
    """Shard non-QSA index heads in VMEM and exclude window tokens from gather."""
    attention_heads = 16
    kv_heads = 8
    head_dimension = 128
    hidden_size = 512
    index_dimension = 64
    tensor_parallel = 8

    active_index_owners = (
        specs.SparseCacheOwner(
            layer=0,
            record_tokens=1.0,
            record_elems=index_dimension,
            elem_bytes=1.0,
            users=(0, 1),
        ),
    )
    active_kv_owners = (
        specs.SparseCacheOwner(
            layer=0,
            record_tokens=1.0,
            record_elems=2 * kv_heads * head_dimension,
            elem_bytes=1.0,
            users=(0, 1),
        ),
    )

    csa_window_only_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="csa-window-only-vmem",
            num_layers=2,
            hidden_size=hidden_size,
            num_attention_heads=attention_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dimension,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=256,
                select_tokens=0,
                index_heads=32,
                index_dim=index_dimension,
                index_owners=active_index_owners,
            ),
        )
    )
    window_only_workload = specs.WorkloadSpec(
        phase="decode", batch=4, tp=tensor_parallel, kv_split=1
    )
    window_only_vmem = vmem.compute_per_token_vmem_bytes(
        csa_window_only_profile, window_only_workload
    )
    local_attention_heads = attention_heads // tensor_parallel
    local_kv_heads_split_one = kv_heads // tensor_parallel
    base_attention_bytes_split_one = (
        2 * (2 * local_attention_heads + 2 * local_kv_heads_split_one) * head_dimension
        + 4 * local_attention_heads * head_dimension
    )
    sharded_index_heads = math.ceil(32 / tensor_parallel)
    expected_window_only_bytes = (
        base_attention_bytes_split_one
        + sharded_index_heads * index_dimension * constants.BF16_BYTES
    )
    assert window_only_vmem["attn_scratch_bytes"] == expected_window_only_bytes

    csa_no_index_owners_profile = models.finalize_model_profile(
        replace(
            csa_window_only_profile,
            name="csa-window-no-index-owners",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=256,
                select_tokens=0,
                index_heads=32,
                index_dim=index_dimension,
                index_owners=(),
            ),
        )
    )
    assert (
        vmem.compute_per_token_vmem_bytes(
            csa_no_index_owners_profile, window_only_workload
        )["attn_scratch_bytes"]
        == base_attention_bytes_split_one
    )

    csa_select_profile = replace(
        csa_window_only_profile,
        name="csa-window-plus-select-vmem",
        sparse_attn=specs.SparseAttnSpec(
            kind="csa",
            window_tokens=256,
            select_tokens=512,
            index_heads=32,
            index_dim=index_dimension,
            kv_owners=active_kv_owners,
            index_owners=active_index_owners,
        ),
    )
    kv_split_degree = 4
    select_workload = specs.WorkloadSpec(
        phase="decode", batch=4, tp=tensor_parallel, kv_split=kv_split_degree
    )
    select_vmem = vmem.compute_per_token_vmem_bytes(csa_select_profile, select_workload)
    local_kv_heads_split_four = math.ceil(
        kv_heads / (tensor_parallel // kv_split_degree)
    )
    base_attention_bytes_split_four = (
        2 * (2 * local_attention_heads + 2 * local_kv_heads_split_four) * head_dimension
        + 4 * local_attention_heads * head_dimension
    )
    expected_select_bytes = (
        base_attention_bytes_split_four
        + sharded_index_heads * index_dimension * constants.BF16_BYTES
        + constants.WORD_ALIGN_BYTES * math.ceil(512 / kv_split_degree)
    )
    assert select_vmem["attn_scratch_bytes"] == expected_select_bytes

    csa_select_no_kv_owners_profile = models.finalize_model_profile(
        replace(
            csa_select_profile,
            name="csa-select-no-kv-owners",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=256,
                select_tokens=512,
                index_heads=32,
                index_dim=index_dimension,
                kv_owners=(),
                index_owners=active_index_owners,
            ),
        )
    )
    assert vmem.compute_per_token_vmem_bytes(
        csa_select_no_kv_owners_profile, select_workload
    )["attn_scratch_bytes"] == (
        base_attention_bytes_split_four
        + sharded_index_heads * index_dimension * constants.BF16_BYTES
    )

    qsa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="qsa-replicated-index-vmem",
            num_layers=2,
            hidden_size=hidden_size,
            num_attention_heads=attention_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dimension,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            sparse_attn=specs.SparseAttnSpec(
                kind="qsa",
                window_tokens=0,
                select_tokens=512,
                index_heads=16,
                index_dim=index_dimension,
            ),
        )
    )
    qsa_vmem = vmem.compute_per_token_vmem_bytes(qsa_profile, window_only_workload)
    expected_qsa_bytes = (
        base_attention_bytes_split_one
        + 16 * index_dimension * constants.BF16_BYTES
        + constants.WORD_ALIGN_BYTES * 512
    )
    assert qsa_vmem["attn_scratch_bytes"] == expected_qsa_bytes


def test_host_table_pp_stage_ranking_uses_io_overlap_and_bottleneck_stage_proj() -> (
    None
):
    """Rank PP I/O stages by concurrent max and bind table params to each peak stage."""
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    hidden_size = 256
    attention_heads = 4
    kv_heads = 2
    head_dimension = 64
    num_layers = 2
    pipeline_stages = 2
    # Two rounded microsecond values enter: advisor estimate and rounded expected.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    # ScopeEstimate.step_weight_gb rounds to 4 decimals; two rounded terms enter.
    step_weight_gb_rounding_bound = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB
    # AdvisorReport.hbm_used_gb rounds to ROUND_GB_DECIMALS; one rounded term enters.
    hbm_used_half_unit_gb = 0.5 * 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    stage0_h2d_us = 100.0

    overlap_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="host-table-overlap-pp",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=attention_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dimension,
            intermediate_size=0,
            weight_dtype="bf16",
            act_dtype="bf16",
            kv_dtype="fp8",
            host_tables=(
                specs.HostTableBreakSpec(
                    name="stage0_h2d",
                    layers=(0,),
                    table_bytes_total=0,
                    h2d_bytes_per_token=stage0_h2d_us
                    * 1e-6
                    * chip_spec.pcie_h2d_bw_bytes_per_s,
                    hbm_resident=False,
                ),
                specs.HostTableBreakSpec(
                    name="stage1_h2d",
                    layers=(1,),
                    table_bytes_total=0,
                    h2d_bytes_per_token=70e-6 * chip_spec.pcie_h2d_bw_bytes_per_s,
                    hbm_resident=False,
                ),
                specs.HostTableBreakSpec(
                    name="stage1_hbm",
                    layers=(1,),
                    table_bytes_total=0,
                    h2d_bytes_per_token=70e-6 * chip_spec.hbm_bw_bytes_per_s,
                    hbm_resident=True,
                ),
            ),
        )
    )
    decode_pp_workload = specs.WorkloadSpec(
        phase="decode",
        batch=1,
        isl=1,
        osl=2,
        tp=1,
        pp=pipeline_stages,
        dispatch_regime="zero_floor",
    )
    overlap_scopes = scope_map(
        advisor.evaluate_scopes(overlap_profile, decode_pp_workload, chip_spec)
    )
    assert overlap_scopes["per_op"].hbm_us == pytest.approx(
        stage0_h2d_us, abs=us_rounding_bound
    )

    projection_tips_io_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="host-table-projection-tips-io-pp",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=attention_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dimension,
            intermediate_size=0,
            weight_dtype="bf16",
            act_dtype="bf16",
            kv_dtype="fp8",
            host_tables=(
                specs.HostTableBreakSpec(
                    name="stage0_h2d",
                    layers=(0,),
                    table_bytes_total=0,
                    h2d_bytes_per_token=50e-6 * chip_spec.pcie_h2d_bw_bytes_per_s,
                    hbm_resident=False,
                    dense_proj_params=0,
                ),
                specs.HostTableBreakSpec(
                    name="stage1_hbm_plus_projection",
                    layers=(1,),
                    table_bytes_total=0,
                    h2d_bytes_per_token=40e-6 * chip_spec.hbm_bw_bytes_per_s,
                    hbm_resident=True,
                    dense_proj_params=round(
                        (60e-6 * chip_spec.hbm_bw_bytes_per_s) / constants.BF16_BYTES
                    ),
                ),
            ),
        )
    )
    projection_tips_scopes = scope_map(
        advisor.evaluate_scopes(
            projection_tips_io_profile, decode_pp_workload, chip_spec
        )
    )
    layers_per_stage = num_layers // pipeline_stages
    residual_streams = 1
    # Decode with isl=1 and osl=2 gives effective context = isl + osl // 2 = 2.
    effective_context = decode_pp_workload.isl + decode_pp_workload.osl // 2
    kv_tensors_per_head = 2
    # In per_op scope each residual stream reads and writes twice per layer (4x).
    per_op_activation_passes_per_layer = 4
    base_stage_attn_params = (
        2 * (attention_heads * head_dimension + kv_heads * head_dimension) * hidden_size
    )
    base_stage_weight_bytes = base_stage_attn_params * float(constants.BF16_BYTES)
    stage1_projection_params = round(
        (60e-6 * chip_spec.hbm_bw_bytes_per_s) / constants.BF16_BYTES
    )
    stage1_projection_bytes = stage1_projection_params * float(constants.BF16_BYTES)
    per_op_activation_bytes = (
        per_op_activation_passes_per_layer
        * residual_streams
        * layers_per_stage
        * hidden_size
        * float(constants.BF16_BYTES)
    )
    stage1_kv_bytes = (
        kv_tensors_per_head
        * kv_heads
        * head_dimension
        * float(constants.DTYPE_BYTES["fp8"])
        * effective_context
    )
    stage1_read_bytes = 40e-6 * chip_spec.hbm_bw_bytes_per_s
    expected_stage1_hbm_us = round(
        (
            (
                base_stage_weight_bytes
                + stage1_projection_bytes
                + stage1_kv_bytes
                + stage1_read_bytes
                + per_op_activation_bytes
            )
            / chip_spec.hbm_bw_bytes_per_s
        )
        * 1e6,
        2,
    )
    assert projection_tips_scopes["per_op"].hbm_us == pytest.approx(
        expected_stage1_hbm_us, abs=us_rounding_bound
    )

    stage0_table_bytes = 20_000_000_000
    stage0_projection_count = 100_000_000
    stage1_projection_count = 2_000_000_000
    split_peak_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="host-table-split-peaks-pp",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=attention_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dimension,
            intermediate_size=0,
            weight_dtype="bf16",
            act_dtype="bf16",
            kv_dtype="fp8",
            host_tables=(
                specs.HostTableBreakSpec(
                    name="stage0_large_hbm",
                    layers=(0,),
                    table_bytes_total=stage0_table_bytes,
                    h2d_bytes_per_token=0.0,
                    hbm_resident=True,
                    dense_proj_params=stage0_projection_count,
                ),
                specs.HostTableBreakSpec(
                    name="stage1_offloaded_projection",
                    layers=(1,),
                    table_bytes_total=0,
                    h2d_bytes_per_token=120e-6 * chip_spec.pcie_h2d_bw_bytes_per_s,
                    hbm_resident=False,
                    dense_proj_params=stage1_projection_count,
                ),
            ),
        )
    )
    split_peak_zero_stage0_profile = models.finalize_model_profile(
        replace(
            split_peak_profile,
            name="host-table-split-peaks-pp-zero-stage0-projection",
            host_tables=(
                replace(split_peak_profile.host_tables[0], dense_proj_params=0),
                split_peak_profile.host_tables[1],
            ),
        )
    )
    split_scopes = scope_map(
        advisor.evaluate_scopes(split_peak_profile, decode_pp_workload, chip_spec)
    )
    split_report = advisor.advise(split_peak_profile, decode_pp_workload, chip_spec)
    split_zero_stage0_report = advisor.advise(
        split_peak_zero_stage0_profile, decode_pp_workload, chip_spec
    )
    expected_step_weight_gb = round(
        (
            base_stage_weight_bytes
            + stage1_projection_count * float(constants.BF16_BYTES)
        )
        / BYTES_PER_GB,
        4,
    )
    stage0_projection_bytes = stage0_projection_count * float(constants.BF16_BYTES)
    expected_hbm_used_gb = (
        base_stage_weight_bytes
        + stage1_kv_bytes
        + stage0_table_bytes
        + stage0_projection_bytes
    ) / BYTES_PER_GB
    # Each attention token does QK and PV matmuls (2x), each 2*context*Q_dim FLOPs.
    attention_matmul_directions = 2
    stage1_dense_flops = (
        2.0 * (base_stage_attn_params + stage1_projection_count)
        + 2.0
        * effective_context
        * attention_matmul_directions
        * attention_heads
        * head_dimension
    )
    expected_compute_us = round(
        (stage1_dense_flops / chip_spec.peak_flops("bf16", "bf16")) * 1e6, 2
    )
    assert split_scopes["per_op"].step_weight_gb == pytest.approx(
        expected_step_weight_gb, abs=step_weight_gb_rounding_bound
    )
    assert split_scopes["per_op"].compute_us == pytest.approx(
        expected_compute_us, abs=us_rounding_bound
    )
    assert split_report.hbm_used_gb == pytest.approx(
        expected_hbm_used_gb, abs=hbm_used_half_unit_gb
    )
    # Two rounded hbm_used_gb terms enter the subtraction.
    assert (
        split_report.hbm_used_gb - split_zero_stage0_report.hbm_used_gb
    ) == pytest.approx(
        stage0_projection_bytes / BYTES_PER_GB, abs=2.0 * hbm_used_half_unit_gb
    )


def test_sparse_pcp_ring_comm_uses_active_kv_owners_and_shared_mqa() -> None:
    """Price sparse PCP ring attention over active KV owners rather than GQA heads."""
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    num_layers = 4
    hidden_size = 512
    attention_heads = 8
    kv_heads = 2
    head_dimension = 128
    chunk_tokens = 1024
    pcp_degree = 4
    record_tokens = 2.0
    record_elements = 128
    owner_count = 2

    csa_pcp_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="csa-shared-mqa-pcp-ring",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=attention_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dimension,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=128,
                select_tokens=256,
                index_heads=8,
                index_dim=64,
                shared_kv_mqa=True,
                kv_owners=(
                    specs.SparseCacheOwner(
                        layer=0,
                        record_tokens=record_tokens,
                        record_elems=record_elements,
                        elem_bytes=1.0,
                        record_overhead_bytes=0.0,
                        replication="per_rank",
                        users=(0, 1),
                    ),
                    specs.SparseCacheOwner(
                        layer=2,
                        record_tokens=record_tokens,
                        record_elems=record_elements,
                        elem_bytes=1.0,
                        record_overhead_bytes=0.0,
                        replication="per_rank",
                        users=(2, 3),
                    ),
                ),
            ),
        )
    )
    pcp_prefill_workload = specs.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=chunk_tokens,
        chunk_size=chunk_tokens,
        tp=1,
        pcp=pcp_degree,
        ep=1,
        dcp=1,
        dispatch_regime="zero_floor",
    )
    pcp_scopes = scope_map(
        advisor.evaluate_scopes(csa_pcp_profile, pcp_prefill_workload, chip_spec)
    )
    local_chunk_tokens = chunk_tokens // pcp_degree
    active_owner_bytes_per_token = owner_count * (record_elements * 1.0 / record_tokens)
    # Two rounded microsecond terms enter: advisor comm_us and rounded expected_comm_us.
    comm_us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    expected_comm_us = round(
        (
            (pcp_degree - 1)
            * local_chunk_tokens
            * active_owner_bytes_per_token
            / chip_spec.ici_link_bw_bytes_per_s
        )
        * 1e6,
        2,
    )
    assert pcp_scopes["per_op"].comm_us == pytest.approx(
        expected_comm_us, abs=comm_us_rounding_bound
    )

    tp_pp_kv_heads = 8
    tensor_parallel = 4
    pipeline_stages = 2
    per_rank_elems = 128
    per_rank_record_tokens = 2.0
    group_elems = 256
    group_record_tokens = 4.0
    mixed_owners_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="csa-tp-pp-mixed-replication-ring",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=attention_heads,
            num_kv_heads=tp_pp_kv_heads,
            head_dim=head_dimension,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=0,
                select_tokens=256,
                index_heads=8,
                index_dim=64,
                kv_owners=(
                    specs.SparseCacheOwner(
                        layer=0,
                        record_tokens=per_rank_record_tokens,
                        record_elems=per_rank_elems,
                        elem_bytes=1.0,
                        record_overhead_bytes=0.0,
                        replication="per_rank",
                        users=(0, 1),
                    ),
                    specs.SparseCacheOwner(
                        layer=2,
                        record_tokens=group_record_tokens,
                        record_elems=group_elems,
                        elem_bytes=1.0,
                        record_overhead_bytes=0.0,
                        replication="kv_head_group",
                        users=(2, 3),
                    ),
                ),
            ),
        )
    )
    mixed_owners_no_kv_profile = models.finalize_model_profile(
        replace(
            mixed_owners_profile,
            name="csa-tp-pp-no-kv-owners",
            sparse_attn=replace(
                cast("specs.SparseAttnSpec", mixed_owners_profile.sparse_attn),
                kv_owners=(),
            ),
        )
    )
    tp_pp_pcp_workload = replace(
        pcp_prefill_workload, tp=tensor_parallel, pp=pipeline_stages
    )
    tp_pp_scopes = scope_map(
        advisor.evaluate_scopes(mixed_owners_profile, tp_pp_pcp_workload, chip_spec)
    )
    tp_pp_empty_scopes = scope_map(
        advisor.evaluate_scopes(
            mixed_owners_no_kv_profile, tp_pp_pcp_workload, chip_spec
        )
    )
    local_layers = math.ceil(num_layers / pipeline_stages)
    pp_layer_fraction = local_layers / num_layers
    local_kv_group_heads = math.ceil(tp_pp_kv_heads / tensor_parallel)
    mixed_owner_bytes_per_token = pp_layer_fraction * (
        (per_rank_elems * 1.0 / per_rank_record_tokens)
        + local_kv_group_heads * (group_elems * 1.0 / group_record_tokens)
    )
    expected_ring_comm_s = (
        (pcp_degree - 1)
        * local_chunk_tokens
        * mixed_owner_bytes_per_token
        / chip_spec.ici_link_bw_bytes_per_s
    )
    token_residual_bytes = (
        local_chunk_tokens * hidden_size * float(constants.BF16_BYTES)
    )
    num_all_reduces = mixed_owners_profile.ar_slots_per_layer * local_layers
    ar_transfer_s = (
        2.0
        * (tensor_parallel - 1)
        / tensor_parallel
        * token_residual_bytes
        / chip_spec.ici_link_bw_bytes_per_s
    )
    ar_latency_s = round(math.log2(tensor_parallel)) * chip_spec.collective_latency_s
    xla_hbm_coll_s = (
        2.0 * num_all_reduces * token_residual_bytes / chip_spec.hbm_bw_bytes_per_s
    )
    pp_stage_s = (
        token_residual_bytes / chip_spec.ici_link_bw_bytes_per_s
        + chip_spec.collective_latency_s
    )
    expected_tp_pp_comm_us = round(
        (
            num_all_reduces * (ar_transfer_s + ar_latency_s)
            + xla_hbm_coll_s
            + pp_stage_s
            + expected_ring_comm_s
        )
        * 1e6,
        2,
    )
    assert tp_pp_scopes["per_op"].comm_us == pytest.approx(
        expected_tp_pp_comm_us, abs=comm_us_rounding_bound
    )
    assert (
        tp_pp_scopes["per_op"].comm_us - tp_pp_empty_scopes["per_op"].comm_us
    ) == pytest.approx(expected_ring_comm_s * 1e6, abs=comm_us_rounding_bound)


def _assert_sparse_wide_dcp_kv_split(
    wide_dcp_profile: models.ModelProfile,
    chip_spec: specs.ChipSpec,
    tensor_parallel: int,
    kv_split_degree: int,
    expected_local_kv_heads: int,
) -> None:
    """Verify sparse wide-DCP pricing honors explicit kv_split beyond DCP=1."""
    head_dim = wide_dcp_profile.head_dim
    hidden_size = wide_dcp_profile.hidden_size
    local_sparse_layers, index_heads, index_kv_heads, index_dim = 4, 8, 1, 64
    select_tokens, sparse_batch, sparse_context = 256, 4, 8192
    tile_tokens = constants.ATTN_TILE_TOKENS
    fp8_bytes = float(constants.DTYPE_BYTES["fp8"])

    sparse_wide_profile = models.finalize_model_profile(
        replace(
            wide_dcp_profile,
            name="wide-dcp-sparse-explicit-kv-split",
            num_layers=local_sparse_layers,
            num_attention_layers=local_sparse_layers,
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=0,
                select_tokens=select_tokens,
                index_heads=index_heads,
                index_dim=index_dim,
            ),
        )
    )
    sparse_kv_split_workload = specs.WorkloadSpec(
        phase="decode",
        batch=sparse_batch,
        isl=sparse_context,
        context=sparse_context,
        tp=tensor_parallel,
        dcp=1,
        kv_split=kv_split_degree,
        dispatch_regime="zero_floor",
    )
    sparse_kv_split_scopes = scope_map(
        advisor.evaluate_scopes(
            sparse_wide_profile, sparse_kv_split_workload, chip_spec
        )
    )
    local_attn_heads = wide_dcp_profile.num_attention_heads // tensor_parallel
    local_kv_weight_heads = math.ceil(wide_dcp_profile.num_kv_heads / tensor_parallel)
    local_attn_params = (
        2 * (local_attn_heads + local_kv_weight_heads) * head_dim * hidden_size
    )
    local_idx_params = (
        math.ceil((index_heads + index_kv_heads) * index_dim / tensor_parallel)
        * hidden_size
    )
    sparse_weight_bytes = (
        local_sparse_layers * (local_attn_params + local_idx_params) * fp8_bytes
    )
    sparse_index_read_bytes = (
        local_sparse_layers
        * sparse_batch
        * (sparse_context / kv_split_degree)
        * index_dim
        * fp8_bytes
    )
    sparse_kv_gather_bytes = (
        local_sparse_layers
        * sparse_batch
        * (select_tokens / (tile_tokens * kv_split_degree))
        * (tile_tokens * 2 * expected_local_kv_heads * head_dim * fp8_bytes)
    )
    # Each layer reads/writes 4x residual activations per token in per_op scope.
    sparse_per_op_activations = (
        4.0 * local_sparse_layers * sparse_batch * hidden_size * constants.BF16_BYTES
        + constants.PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
        * local_sparse_layers
        * sparse_batch
        * (sparse_context / kv_split_degree)
        + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR * sparse_kv_gather_bytes
    )
    expected_sparse_hbm_us = _expected_hbm_us(
        sparse_weight_bytes
        + sparse_index_read_bytes
        + sparse_kv_gather_bytes
        + sparse_per_op_activations,
        chip_spec,
    )
    assert sparse_kv_split_scopes["per_op"].hbm_us == pytest.approx(
        expected_sparse_hbm_us, abs=2.0 * ROUND_HALF_UNIT_US
    )


def test_tp_group_wide_dcp_honors_explicit_kv_split_across_pricing_and_vmem() -> None:
    """Honor explicit kv_split > dcp across VMEM, GQA KV slope, and sparse pricing."""
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    attention_heads = 16
    kv_heads = 4
    head_dimension = 128
    hidden_size = 512
    tensor_parallel = 8
    kv_split_degree = 4

    wide_dcp_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="wide-dcp-explicit-kv-split",
            num_layers=16,
            hidden_size=hidden_size,
            num_attention_heads=attention_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dimension,
            intermediate_size=0,
            weight_dtype="fp8",
            kv_dtype="fp8",
            dcp_span="tp_group",
        )
    )
    kv_split_workload = specs.WorkloadSpec(
        phase="decode",
        batch=4,
        tp=tensor_parallel,
        dcp=1,
        kv_split=kv_split_degree,
        dispatch_regime="zero_floor",
    )
    matching_dcp_workload = specs.WorkloadSpec(
        phase="decode",
        batch=4,
        tp=tensor_parallel,
        dcp=kv_split_degree,
        kv_split=1,
        dispatch_regime="zero_floor",
    )
    kv_split_vmem = vmem.compute_per_token_vmem_bytes(
        wide_dcp_profile, kv_split_workload
    )
    matching_dcp_vmem = vmem.compute_per_token_vmem_bytes(
        wide_dcp_profile, matching_dcp_workload
    )
    local_attention_heads = attention_heads // tensor_parallel
    expected_local_kv_heads = min(
        kv_heads, math.ceil(kv_heads * kv_split_degree / tensor_parallel)
    )
    expected_attn_scratch = (
        2 * (2 * local_attention_heads + 2 * expected_local_kv_heads) * head_dimension
        + 4 * local_attention_heads * head_dimension
    )
    assert kv_split_vmem["attn_scratch_bytes"] == expected_attn_scratch
    assert (
        kv_split_vmem["attn_scratch_bytes"] == matching_dcp_vmem["attn_scratch_bytes"]
    )

    low_context = 4096
    high_context = 65536
    low_context_workload = specs.WorkloadSpec(
        phase="decode",
        batch=1,
        isl=low_context,
        context=low_context,
        tp=tensor_parallel,
        dcp=1,
        kv_split=kv_split_degree,
        dispatch_regime="zero_floor",
    )
    high_context_workload = replace(
        low_context_workload, isl=high_context, context=high_context
    )
    low_context_scopes = scope_map(
        advisor.evaluate_scopes(wide_dcp_profile, low_context_workload, chip_spec)
    )
    high_context_scopes = scope_map(
        advisor.evaluate_scopes(wide_dcp_profile, high_context_workload, chip_spec)
    )
    num_wide_layers = wide_dcp_profile.num_layers
    kv_tensors_per_head = 2
    kv_bytes_per_token_all_layers = (
        num_wide_layers
        * (
            kv_tensors_per_head
            * expected_local_kv_heads
            * head_dimension
            * float(constants.DTYPE_BYTES["fp8"])
        )
        / kv_split_degree
    )
    expected_hbm_delta_us = (
        (high_context - low_context)
        * kv_bytes_per_token_all_layers
        / chip_spec.hbm_bw_bytes_per_s
    ) * 1e6
    observed_hbm_delta_us = (
        high_context_scopes["per_op"].hbm_us - low_context_scopes["per_op"].hbm_us
    )
    # Two rounded hbm_us terms enter the difference vs unrounded expected_hbm_delta_us.
    hbm_delta_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert observed_hbm_delta_us == pytest.approx(
        expected_hbm_delta_us, abs=hbm_delta_rounding_bound
    )

    _assert_sparse_wide_dcp_kv_split(
        wide_dcp_profile,
        chip_spec,
        tensor_parallel,
        kv_split_degree,
        expected_local_kv_heads,
    )


@pytest.mark.parametrize(
    ("num_kv_heads_total", "tp_degree", "expected_local_heads"),
    [
        pytest.param(4, 1, 4, id="kvh4-tp1"),
        pytest.param(5, 1, 5, id="kvh5-tp1"),
        pytest.param(8, 1, 8, id="kvh8-tp1"),
        pytest.param(16, 2, 8, id="kvh16-tp2"),
    ],
)
def test_int4_kv_scale_page_tiles_scale_past_four_local_kv_heads(
    num_kv_heads_total: int,
    tp_degree: int,
    expected_local_heads: int,
) -> None:
    """Verify 4-bit KV scale pages charge ceil(local_kv_heads / 4) tiles per token."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    num_layers = 8
    head_dim = 128
    batch_size = 16
    context_low = 1024
    context_high = 9216
    delta_tokens = num_layers * batch_size * (context_high - context_low)
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    # One 8x128 FP32 scale tile holds K and V scales for 4 local KV heads.
    int4_scale_page_head_capacity = 4
    tile_tokens = constants.ATTN_TILE_TOKENS

    num_attention_heads = max(num_kv_heads_total, tp_degree * 2)
    expected_scale_tiles = math.ceil(
        expected_local_heads / int4_scale_page_head_capacity
    )
    expected_bytes_per_token = (
        2.0
        * expected_local_heads
        * head_dim
        * constants.DTYPE_BYTES["int4_per_token_head"]
        + expected_scale_tiles * constants.INT4_SCALE_PAGE_BYTES_PER_TOK
    )
    expected_delta_gb = (delta_tokens * expected_bytes_per_token) / BYTES_PER_GB

    dense_profile = models.finalize_model_profile(
        models.ModelProfile(
            name=f"int4-dense-kv{num_kv_heads_total}-tp{tp_degree}",
            num_layers=num_layers,
            hidden_size=1024,
            num_attention_heads=num_attention_heads,
            num_kv_heads=num_kv_heads_total,
            head_dim=head_dim,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="int4_per_token_head",
        )
    )
    homogeneous_msa_profile = models.finalize_model_profile(
        replace(
            dense_profile,
            name=f"int4-msa-kv{num_kv_heads_total}-tp{tp_degree}",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=0,
                select_tokens=2048,
                index_heads=0,
                index_dim=0,
            ),
        )
    )
    explicit_kv_owners = tuple(
        specs.SparseCacheOwner(
            layer=layer_index,
            record_tokens=float(tile_tokens),
            record_elems=tile_tokens * 2 * head_dim,
            elem_bytes=None,
            record_overhead_bytes=0.0,
            replication="kv_head_group",
            users=(layer_index,),
        )
        for layer_index in range(num_layers)
    )
    explicit_msa_profile = models.finalize_model_profile(
        replace(
            dense_profile,
            name=f"int4-explicit-msa-kv{num_kv_heads_total}-tp{tp_degree}",
            sparse_attn=specs.SparseAttnSpec(
                kind="msa",
                window_tokens=0,
                select_tokens=2048,
                index_heads=0,
                index_dim=0,
                kv_owners=explicit_kv_owners,
                index_owners=(),
            ),
        )
    )

    workload_low = specs.WorkloadSpec(
        phase="decode",
        batch=batch_size,
        tp=tp_degree,
        dcp=1,
        context=context_low,
    )
    workload_high = replace(workload_low, context=context_high)
    for profile in (dense_profile, homogeneous_msa_profile, explicit_msa_profile):
        observed_delta_gb = (
            advisor.advise(profile, workload_high, tpu7x_chip).hbm_used_gb
            - advisor.advise(profile, workload_low, tpu7x_chip).hbm_used_gb
        )
        assert observed_delta_gb == pytest.approx(
            expected_delta_gb, abs=gb_rounding_bound
        )


@pytest.mark.parametrize(
    ("sparse_kind", "replication", "owner_dims"),
    [
        pytest.param(
            "csa",
            "per_rank",
            (4, 2, 1, float(constants.WORD_ALIGN_BYTES), 4),
            id="csa-per_rank-kvh4",
        ),
        pytest.param(
            "csa",
            "per_rank",
            (8, 2, 1, float(constants.WORD_ALIGN_BYTES), 8),
            id="csa-per_rank-kvh8",
        ),
        pytest.param(
            "msa",
            "tp_sharded",
            (4, 2, 2, 0.0, 2),
            id="msa-tp_sharded-kvh4",
        ),
        pytest.param(
            "msa",
            "tp_sharded",
            (8, 2, 2, 0.0, 4),
            id="msa-tp_sharded-kvh8",
        ),
        pytest.param(
            "msa",
            "tp_sharded",
            (16, 2, 2, 0.0, 8),
            id="msa-tp_sharded-kvh16",
        ),
    ],
)
def test_int4_kv_owner_replication_scale_tiles(
    sparse_kind: constants.SparseAttnKind,
    replication: constants.SparseCacheReplication,
    owner_dims: tuple[int, int, int, float, int],
) -> None:
    """Verify 4-bit KV scale tiles match stored heads for per_rank and tp_sharded."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    num_layers, head_dim, batch_size, context_low, context_high = (
        8,
        128,
        16,
        1024,
        9216,
    )
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    int4_elem_bytes = constants.DTYPE_BYTES["int4_per_token_head"]
    (
        num_kv_heads,
        tp_degree,
        dcp_degree,
        overhead_bytes,
        expected_stored_heads,
    ) = owner_dims
    tp_divisor = float(tp_degree) if replication == "tp_sharded" else 1.0
    record_elems = 2 * num_kv_heads * head_dim
    expected_scale_tiles = max(
        1, math.ceil(expected_stored_heads / constants.INT4_SCALE_PAGE_MAX_KV_HEADS)
    )
    expected_record_bytes = (
        record_elems * int4_elem_bytes + overhead_bytes
    ) / tp_divisor + expected_scale_tiles * constants.INT4_SCALE_PAGE_BYTES_PER_TOK
    stored_tokens_per_rank = (
        num_layers * batch_size * (context_high - context_low)
    ) / float(dcp_degree)
    owner_profile = models.finalize_model_profile(
        models.ModelProfile(
            name=f"int4-{replication}-kv{num_kv_heads}-tp{tp_degree}-dcp{dcp_degree}",
            num_layers=num_layers,
            hidden_size=1024,
            num_attention_heads=max(num_kv_heads, tp_degree * 2),
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="int4_per_token_head",
            sparse_attn=specs.SparseAttnSpec(
                kind=sparse_kind,
                window_tokens=0,
                select_tokens=2048,
                index_heads=0,
                index_dim=0,
                kv_owners=tuple(
                    specs.SparseCacheOwner(
                        layer=layer_index,
                        record_tokens=1.0,
                        record_elems=record_elems,
                        elem_bytes=None,
                        record_overhead_bytes=overhead_bytes,
                        replication=replication,
                        users=(layer_index,),
                    )
                    for layer_index in range(num_layers)
                ),
                index_owners=(),
            ),
        )
    )
    observed_delta_gb = _measure_kv_context_delta_gb(
        owner_profile,
        specs.WorkloadSpec(
            phase="decode",
            batch=batch_size,
            tp=tp_degree,
            dcp=dcp_degree,
            context=context_low,
        ),
        context_high,
        tpu7x_chip,
    )
    assert observed_delta_gb == pytest.approx(
        (stored_tokens_per_rank * expected_record_bytes) / BYTES_PER_GB,
        abs=gb_rounding_bound,
    )


def test_hf_and_preset_parsers_set_replicated_projection_on_ple_tables(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify HF sets replicated_projection on PLE and preset parser validates bool."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    hidden_size = 4096
    ple_embed_dim = 2048
    hyper_connection_streams = 4
    hf_ple_config: dict[str, object] = {
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "dtype": "bfloat16",
            "hidden_size": hidden_size,
            "num_hidden_layers": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 0,
            "hc_count": hyper_connection_streams,
            "ple_layer_ids": [2],
            "ple_embed_dim": ple_embed_dim,
            "ple_conv_kernel_size": 4,
            "ngram_vocab_size_base": 0,
        }
    }
    hf_profile = models.parse_hf_config_profile(
        hf_ple_config, name="hf-ple-replicated-proj"
    )
    assert len(hf_profile.host_tables) == 1
    assert hf_profile.host_tables[0].name == "ple"
    assert hf_profile.host_tables[0].replicated_projection is True

    hf_without_ple = models.finalize_model_profile(replace(hf_profile, host_tables=()))
    tp8_workload = specs.WorkloadSpec(phase="decode", batch=8, tp=8, context=1024)
    weight_with_ple_gb = scope_map(
        advisor.evaluate_scopes(hf_profile, tp8_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    weight_without_ple_gb = scope_map(
        advisor.evaluate_scopes(hf_without_ple, tp8_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    expected_ple_proj_params = (
        1 * (hyper_connection_streams + 1) * hidden_size * ple_embed_dim
    )
    # ScopeEstimate.step_weight_gb rounds weight totals to 4 decimal places; two
    # rounded values enter the subtraction below.
    step_weight_gb_rounding_bound = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB
    expected_replicated_weight_gb = (
        expected_ple_proj_params * float(constants.BF16_BYTES)
    ) / BYTES_PER_GB
    assert (weight_with_ple_gb - weight_without_ple_gb) == pytest.approx(
        expected_replicated_weight_gb, abs=step_weight_gb_rounding_bound
    )

    dense_proj_params = expected_ple_proj_params
    base_preset_table: dict[str, object] = {
        "name": "ple",
        "layers": [1],
        "table_bytes_total": 0,
        "h2d_bytes_per_token": 0.0,
        "hbm_resident": True,
        "shard_axis": "tp",
        "state_bytes_per_request": 0,
        "dense_proj_params": dense_proj_params,
    }
    base_preset_entry: dict[str, object] = {
        "num_layers": 4,
        "hidden_size": hidden_size,
        "num_attention_heads": 32,
        "num_kv_heads": 8,
        "head_dim": 128,
        "intermediate_size": 0,
        "weight_dtype": "bf16",
        "dtype_basis": "config",
    }
    presets_payload = {
        "presets": {
            "preset-default-sharded": {
                **base_preset_entry,
                "host_tables": [dict(base_preset_table)],
            },
            "preset-explicit-replicated": {
                **base_preset_entry,
                "host_tables": [{**base_preset_table, "replicated_projection": True}],
            },
        },
        "aliases": {},
    }
    (tmp_path / "models.json").write_text(json.dumps(presets_payload), encoding="utf-8")
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    loaded_presets, _, _, _ = models.load_model_presets()

    sharded_preset = loaded_presets["preset-default-sharded"]
    replicated_preset = loaded_presets["preset-explicit-replicated"]
    assert sharded_preset.host_tables[0].replicated_projection is False
    assert replicated_preset.host_tables[0].replicated_projection is True

    sharded_weight_gb = scope_map(
        advisor.evaluate_scopes(sharded_preset, tp8_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    replicated_weight_gb = scope_map(
        advisor.evaluate_scopes(replicated_preset, tp8_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    expected_sharding_delta_gb = (
        (dense_proj_params - math.ceil(dense_proj_params / tp8_workload.tp))
        * float(constants.BF16_BYTES)
    ) / BYTES_PER_GB
    assert (replicated_weight_gb - sharded_weight_gb) == pytest.approx(
        expected_sharding_delta_gb, abs=step_weight_gb_rounding_bound
    )

    invalid_payload = {
        "presets": {
            "preset-invalid-flag": {
                **base_preset_entry,
                "host_tables": [{**base_preset_table, "replicated_projection": "true"}],
            }
        },
        "aliases": {},
    }
    (tmp_path / "models.json").write_text(json.dumps(invalid_payload), encoding="utf-8")
    with pytest.raises(
        errors.MegakernelConfigError,
        match=re.escape("host_tables[0].replicated_projection"),
    ):
        models.load_model_presets()


def test_unfinalized_hyper_connection_uses_effective_residual_streams() -> None:
    """Use hyper_connection.num_streams on unfinalized profiles across scopes."""
    hbm_chip = _build_hbm_only_chip(advisor.resolve_chip_spec("tpu7x"))
    num_layers = 4
    hidden_size = 1024
    num_attention_heads = 8
    num_kv_heads = 4
    head_dimension = 128
    num_streams = 4
    lowrank_dim = 64
    context_length = 64

    unfinalized_profile = models.ModelProfile(
        name="unfinalized-hc-streams",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dimension,
        intermediate_size=0,
        num_attention_layers=num_layers,
        num_moe_layers=0,
        weight_dtype="bf16",
        kv_dtype="fp8",
        residual_streams=1,
        hyper_connection=specs.HyperConnectionSpec(
            kind="lowrank", num_streams=num_streams, lowrank_dim=lowrank_dim
        ),
    )
    finalized_profile = models.finalize_model_profile(unfinalized_profile)
    assert unfinalized_profile.residual_streams == 1
    assert finalized_profile.residual_streams == num_streams

    hc_per_sublayer_params = (
        2 * num_streams * hidden_size * lowrank_dim
        + num_streams * num_streams * hidden_size
    )
    hc_params = (
        num_layers * constants.SUBLAYER_BOUNDARIES_PER_LAYER * hc_per_sublayer_params
    )
    attention_params = (
        num_layers
        * hidden_size
        * 2
        * (num_attention_heads * head_dimension + num_kv_heads * head_dimension)
    )
    weight_bytes = (attention_params + hc_params) * float(constants.BF16_BYTES)
    # Two rounded microsecond terms enter: advisor hbm_us and rounded expected hbm_us.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    bytes_per_mb = 1e6

    for batch_size, expect_tiled_whole_step in ((16, False), (2048, True)):
        decode_workload = specs.WorkloadSpec(
            phase="decode",
            batch=batch_size,
            tp=1,
            context=context_length,
            dispatch_regime="zero_floor",
        )
        unfinalized_scopes = scope_map(
            advisor.evaluate_scopes(unfinalized_profile, decode_workload, hbm_chip)
        )
        finalized_scopes = scope_map(
            advisor.evaluate_scopes(finalized_profile, decode_workload, hbm_chip)
        )
        assert (
            unfinalized_scopes["whole_step"].num_vmem_splits > 1
        ) is expect_tiled_whole_step

        kv_read_bytes = (
            num_layers
            * batch_size
            * context_length
            * (2 * num_kv_heads * head_dimension * float(constants.DTYPE_BYTES["fp8"]))
        )
        token_residual_bytes = batch_size * hidden_size * float(constants.BF16_BYTES)
        # per_op: 4x/layer; single_layer & tiled whole_step: 2x/layer; untiled: 2x.
        expected_activation_bytes = {
            "per_op": 4.0 * num_streams * num_layers * token_residual_bytes,
            "single_layer": 2.0 * num_layers * token_residual_bytes * num_streams,
            "whole_step": (
                2.0 * num_streams * num_layers * token_residual_bytes
                if expect_tiled_whole_step
                else 2.0 * token_residual_bytes * num_streams
            ),
        }
        for scope_name, scope_act_bytes in expected_activation_bytes.items():
            assert (
                unfinalized_scopes[scope_name].act_hbm_mb
                == finalized_scopes[scope_name].act_hbm_mb
            )
            assert (
                unfinalized_scopes[scope_name].hbm_us
                == finalized_scopes[scope_name].hbm_us
            )
            assert unfinalized_scopes[scope_name].act_hbm_mb == pytest.approx(
                scope_act_bytes / bytes_per_mb, abs=ROUND_HALF_UNIT_ACT_MB
            )
            expected_hbm_us = round(
                (
                    (weight_bytes + kv_read_bytes + scope_act_bytes)
                    / hbm_chip.hbm_bw_bytes_per_s
                )
                * 1e6,
                2,
            )
            assert unfinalized_scopes[scope_name].hbm_us == pytest.approx(
                expected_hbm_us, abs=us_rounding_bound
            )
        if expect_tiled_whole_step:
            whole_step_vmem_splits = unfinalized_scopes["whole_step"].num_vmem_splits
            expected_saved_activation_bytes = (
                4.0 * num_streams * num_layers * token_residual_bytes
                - expected_activation_bytes["whole_step"]
            )
            # ScopeEstimate.critical_weight_gb rounds to 4 decimal places.
            critical_weight_decimals = 4
            expected_critical_weight_gb = round(
                (expected_saved_activation_bytes / (whole_step_vmem_splits - 1))
                / BYTES_PER_GB,
                critical_weight_decimals,
            )
            # Two rounded 4-decimal critical_weight_gb values enter.
            critical_weight_rounding_bound = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB
            assert (
                unfinalized_scopes["whole_step"].critical_weight_gb
                == finalized_scopes["whole_step"].critical_weight_gb
            )
            assert unfinalized_scopes["whole_step"].critical_weight_gb == pytest.approx(
                expected_critical_weight_gb, abs=critical_weight_rounding_bound
            )


def test_host_table_replicated_projection_controls_tp_sharding_and_validation() -> None:
    """Gate TP sharding on replicated_projection and validate its boolean field."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    tensor_parallel = 8
    projection_params = 80_000_000
    base_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="replicated-projection-flag-test",
            num_layers=4,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=8,
            head_dim=128,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="fp8",
        )
    )
    tp_workload = specs.WorkloadSpec(
        phase="decode", batch=8, tp=tensor_parallel, context=512
    )
    base_weight_gb = scope_map(
        advisor.evaluate_scopes(base_profile, tp_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    # Two rounded 4-decimal step_weight_gb values enter each subtraction.
    step_weight_gb_rounding_bound = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB

    custom_replicated_table = specs.HostTableBreakSpec(
        name="custom_table",
        layers=(1,),
        table_bytes_total=0,
        h2d_bytes_per_token=0.0,
        hbm_resident=True,
        dense_proj_params=projection_params,
        replicated_projection=True,
    )
    custom_replicated_profile = models.finalize_model_profile(
        replace(base_profile, host_tables=(custom_replicated_table,))
    )
    custom_replicated_weight_gb = scope_map(
        advisor.evaluate_scopes(custom_replicated_profile, tp_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    expected_unsharded_gb = (
        projection_params * float(constants.BF16_BYTES)
    ) / BYTES_PER_GB
    assert (custom_replicated_weight_gb - base_weight_gb) == pytest.approx(
        expected_unsharded_gb, abs=step_weight_gb_rounding_bound
    )

    ple_sharded_table = specs.HostTableBreakSpec(
        name="ple",
        layers=(1,),
        table_bytes_total=0,
        h2d_bytes_per_token=0.0,
        hbm_resident=True,
        dense_proj_params=projection_params,
        replicated_projection=False,
    )
    ple_sharded_profile = models.finalize_model_profile(
        replace(base_profile, host_tables=(ple_sharded_table,))
    )
    ple_sharded_weight_gb = scope_map(
        advisor.evaluate_scopes(ple_sharded_profile, tp_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    expected_sharded_gb = (
        math.ceil(projection_params / tensor_parallel) * float(constants.BF16_BYTES)
    ) / BYTES_PER_GB
    assert (ple_sharded_weight_gb - base_weight_gb) == pytest.approx(
        expected_sharded_gb, abs=step_weight_gb_rounding_bound
    )

    for invalid_flag in ("true", 1):
        with pytest.raises(
            errors.MegakernelConfigError,
            match=re.escape("HostTableBreakSpec.replicated_projection"),
        ):
            specs.HostTableBreakSpec(
                name="custom_table",
                layers=(1,),
                table_bytes_total=0,
                h2d_bytes_per_token=0.0,
                replicated_projection=cast("bool", invalid_flag),
            )


def test_host_table_pp_stage_ranking_includes_base_stage_hbm() -> None:
    """Rank PP I/O stages using non-table base stage HBM bytes alongside table I/O."""
    base_chip = advisor.resolve_chip_spec("tpu7x")
    hbm_io_chip = replace(_build_hbm_only_chip(base_chip), collective_latency_s=0.0)
    num_layers = 4
    pipeline_stages = 2
    layers_per_stage = num_layers // pipeline_stages
    hidden_size = 4096
    intermediate_size = 16384
    attention_heads = 32
    kv_heads = 8
    head_dimension = 128

    stage_a_read_bytes = 60e-6 * hbm_io_chip.hbm_bw_bytes_per_s
    stage_b_h2d_bytes = 120e-6 * hbm_io_chip.pcie_h2d_bw_bytes_per_s
    profile = models.finalize_model_profile(
        models.ModelProfile(
            name="host-table-base-hbm-flips-stage",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=attention_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dimension,
            intermediate_size=intermediate_size,
            weight_dtype="bf16",
            act_dtype="bf16",
            kv_dtype="fp8",
            host_tables=(
                specs.HostTableBreakSpec(
                    name="stage_a_hbm_read",
                    layers=(0,),
                    table_bytes_total=0,
                    h2d_bytes_per_token=stage_a_read_bytes,
                    hbm_resident=True,
                ),
                specs.HostTableBreakSpec(
                    name="stage_b_h2d_only",
                    layers=(2,),
                    table_bytes_total=0,
                    h2d_bytes_per_token=stage_b_h2d_bytes,
                    hbm_resident=False,
                ),
            ),
        )
    )
    workload = specs.WorkloadSpec(
        phase="decode",
        batch=1,
        isl=1,
        osl=2,
        tp=1,
        pp=pipeline_stages,
        dispatch_regime="zero_floor",
    )
    scopes = scope_map(advisor.evaluate_scopes(profile, workload, hbm_io_chip))

    attn_params_per_layer = (
        2 * (attention_heads * head_dimension + kv_heads * head_dimension) * hidden_size
    )
    ffn_params_per_layer = 3 * hidden_size * intermediate_size
    base_stage_weight_bytes = (
        layers_per_stage
        * (attn_params_per_layer + ffn_params_per_layer)
        * float(constants.BF16_BYTES)
    )
    effective_context = workload.isl + workload.osl // 2
    kv_tensors_per_head = 2
    base_stage_kv_read_bytes = (
        layers_per_stage
        * kv_tensors_per_head
        * kv_heads
        * head_dimension
        * float(constants.DTYPE_BYTES["fp8"])
        * effective_context
    )
    # In per_op scope each residual stream reads/writes 4x per layer.
    per_op_activation_bytes = (
        4.0 * layers_per_stage * hidden_size * float(constants.BF16_BYTES)
    )
    expected_stage_a_step_bound_us = round(
        (
            (
                base_stage_weight_bytes
                + base_stage_kv_read_bytes
                + stage_a_read_bytes
                + per_op_activation_bytes
            )
            / hbm_io_chip.hbm_bw_bytes_per_s
        )
        * 1e6,
        2,
    )
    # Two rounded microsecond values enter: advisor step_bound_us and rounded expected.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert scopes["per_op"].step_bound_us == pytest.approx(
        expected_stage_a_step_bound_us, abs=us_rounding_bound
    )


def test_compute_attention_params_honors_dcp_for_kv_heads_span() -> None:
    """Honor dcp > kv_split in compute_attention_params when dcp_span is kv_heads."""
    hidden_size = 1024
    attention_heads = 16
    kv_heads = 4
    head_dimension = 128
    tensor_parallel = 8
    kv_split_degree = 1
    dcp_degree = 4

    kv_heads_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="kv-heads-span-dcp-test",
            num_layers=4,
            hidden_size=hidden_size,
            num_attention_heads=attention_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dimension,
            intermediate_size=0,
            dcp_span="kv_heads",
        )
    )
    local_attn_heads, local_kv_heads, q_dim, attention_params = (
        roofline.compute_attention_params(
            kv_heads_profile, tensor_parallel, kv_split_degree, dcp_degree
        )
    )
    expected_local_attn_heads = math.ceil(attention_heads / tensor_parallel)
    effective_seq_split = max(1, kv_split_degree, dcp_degree)
    kv_split_tp = min(effective_seq_split, tensor_parallel)
    expected_local_kv_heads = math.ceil(
        kv_heads / max(1, tensor_parallel // kv_split_tp)
    )
    expected_attention_params = float(
        hidden_size
        * 2
        * (
            expected_local_attn_heads * head_dimension
            + expected_local_kv_heads * head_dimension
        )
    )
    assert local_attn_heads == expected_local_attn_heads
    assert local_kv_heads == expected_local_kv_heads
    assert q_dim == expected_local_attn_heads * head_dimension
    assert attention_params == expected_attention_params

    zero_kv_profile = replace(kv_heads_profile, num_kv_heads=0)
    _, zero_local_kv_heads, _, _ = roofline.compute_attention_params(
        zero_kv_profile, tensor_parallel, kv_split_degree, dcp_degree
    )
    assert zero_local_kv_heads == 0


def test_dense_mixed_phase_dcp_sensitivity_matches_decode_and_hops() -> None:
    """Match mixed-phase DCP sensitivity and sync-boundary count to decode phase."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    num_layers = 4
    tensor_parallel = 8
    dcp_degree = 4
    dcp_hops = round(math.log2(dcp_degree))

    dense_ar_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="dense-mixed-dcp-sensitivity-ar",
            num_layers=num_layers,
            hidden_size=1024,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="fp8",
            ar_slots_per_layer=2,
        )
    )
    dense_no_ar_profile = replace(
        dense_ar_profile,
        name="dense-mixed-dcp-sensitivity-no-ar",
        ar_slots_per_layer=0,
    )

    def _sensitivity_map(
        profile: models.ModelProfile, phase: advisor.Phase, dcp: int
    ) -> dict[str, float]:
        """Return unresolved assumption sensitivities keyed by assumption name."""
        workload = (
            specs.WorkloadSpec(
                phase="decode",
                batch=2,
                tp=tensor_parallel,
                dcp=dcp,
                isl=1,
                context=128,
                dispatch_regime="zero_floor",
            )
            if phase == "decode"
            else specs.WorkloadSpec(
                phase="mixed",
                batch=1,
                tp=tensor_parallel,
                dcp=dcp,
                isl=1,
                chunk_size=1,
                context=128,
                dispatch_regime="zero_floor",
            )
        )
        rep = advisor.advise(profile, workload, tpu7x_chip)
        return {
            str(entry["name"]): float(str(entry["sensitivity_us"]))
            for entry in rep.unresolved_assumptions
        }

    lat_lo_us, lat_hi_us = tpu7x_chip.collective_latency_us_bracket
    expected_dcp_hops = num_layers * constants.DCP_COLLECTIVES_PER_ATTN_LAYER * dcp_hops
    expected_collective_lat_delta_us = round(
        expected_dcp_hops * (lat_hi_us - lat_lo_us), 2
    )
    expected_call_factor_delta_us = round(
        (constants.PER_OP_COLLECTIVE_CALL_FACTOR - 1.0) * expected_dcp_hops * lat_hi_us,
        2,
    )
    # Three rounded terms enter: mixed dcp4, mixed dcp1, and expected delta.
    expected_delta_rounding_bound = 3.0 * ROUND_HALF_UNIT_US
    # Four rounded terms enter: mixed (dcp4, dcp1) and decode (dcp4, dcp1).
    phase_delta_rounding_bound = 4.0 * ROUND_HALF_UNIT_US

    ar_decode_dcp1 = _sensitivity_map(dense_ar_profile, "decode", 1)
    ar_decode_dcp4 = _sensitivity_map(dense_ar_profile, "decode", dcp_degree)
    ar_mixed_dcp1 = _sensitivity_map(dense_ar_profile, "mixed", 1)
    ar_mixed_dcp4 = _sensitivity_map(dense_ar_profile, "mixed", dcp_degree)

    decode_lat_delta = (
        ar_decode_dcp4["collective_latency_us"]
        - ar_decode_dcp1["collective_latency_us"]
    )
    mixed_lat_delta = (
        ar_mixed_dcp4["collective_latency_us"] - ar_mixed_dcp1["collective_latency_us"]
    )
    assert mixed_lat_delta > 0.0
    assert mixed_lat_delta == pytest.approx(
        decode_lat_delta, abs=phase_delta_rounding_bound
    )
    assert mixed_lat_delta == pytest.approx(
        expected_collective_lat_delta_us, abs=expected_delta_rounding_bound
    )

    decode_factor_delta = (
        ar_decode_dcp4["per_op_collective_call_factor"]
        - ar_decode_dcp1["per_op_collective_call_factor"]
    )
    mixed_factor_delta = (
        ar_mixed_dcp4["per_op_collective_call_factor"]
        - ar_mixed_dcp1["per_op_collective_call_factor"]
    )
    assert mixed_factor_delta > 0.0
    assert mixed_factor_delta == pytest.approx(
        decode_factor_delta, abs=phase_delta_rounding_bound
    )
    assert mixed_factor_delta == pytest.approx(
        expected_call_factor_delta_us, abs=expected_delta_rounding_bound
    )

    # Without TP all-reduces, only DCP triggers boundary syncs: single_layer (4 ops,
    # 3 boundaries) minus whole_step (3 ops, 2 boundaries) gives 1 boundary delta.
    boundary_delta = (num_layers - 1) - (3 - 1)
    collective_latency_us = tpu7x_chip.collective_latency_s * 1e6
    expected_boundary_delta_us = round(
        boundary_delta * constants.BOUNDARY_SYNC_HOP_FACTOR * collective_latency_us, 2
    )
    no_ar_decode_dcp1 = _sensitivity_map(dense_no_ar_profile, "decode", 1)
    no_ar_decode_dcp4 = _sensitivity_map(dense_no_ar_profile, "decode", dcp_degree)
    no_ar_mixed_dcp1 = _sensitivity_map(dense_no_ar_profile, "mixed", 1)
    no_ar_mixed_dcp4 = _sensitivity_map(dense_no_ar_profile, "mixed", dcp_degree)

    decode_boundary_delta = (
        no_ar_decode_dcp4["boundary_sync_hop_factor"]
        - no_ar_decode_dcp1["boundary_sync_hop_factor"]
    )
    mixed_boundary_delta = (
        no_ar_mixed_dcp4["boundary_sync_hop_factor"]
        - no_ar_mixed_dcp1["boundary_sync_hop_factor"]
    )
    assert mixed_boundary_delta > 0.0
    assert mixed_boundary_delta == pytest.approx(
        decode_boundary_delta, abs=phase_delta_rounding_bound
    )
    assert mixed_boundary_delta == pytest.approx(
        expected_boundary_delta_us, abs=expected_delta_rounding_bound
    )


def test_dense_mixed_phase_dcp_comm_pricing() -> None:
    """Price dense mixed-phase DCP gather communication identically to decode phase."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    num_layers = 4
    hidden_size = 1024
    attention_heads = 16
    kv_heads = 4
    head_dimension = 128
    tensor_parallel = 8
    dcp_degree = 4

    dense_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="dense-mixed-dcp-comm-pricing",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=attention_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dimension,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="fp8",
        )
    )

    def _per_op_comm_us(phase: advisor.Phase, dcp: int) -> float:
        """Return per_op communication latency in microseconds for a phase and DCP."""
        workload = (
            specs.WorkloadSpec(
                phase="decode",
                batch=2,
                tp=tensor_parallel,
                dcp=dcp,
                isl=1,
                context=128,
                dispatch_regime="zero_floor",
            )
            if phase == "decode"
            else specs.WorkloadSpec(
                phase="mixed",
                batch=1,
                tp=tensor_parallel,
                dcp=dcp,
                isl=1,
                chunk_size=1,
                context=128,
                dispatch_regime="zero_floor",
            )
        )
        return scope_map(advisor.evaluate_scopes(dense_profile, workload, tpu7x_chip))[
            "per_op"
        ].comm_us

    decode_dcp_comm_delta_us = _per_op_comm_us("decode", dcp_degree) - _per_op_comm_us(
        "decode", 1
    )
    mixed_dcp_comm_delta_us = _per_op_comm_us("mixed", dcp_degree) - _per_op_comm_us(
        "mixed", 1
    )
    active_tokens = 2
    local_attention_heads = math.ceil(attention_heads / tensor_parallel)
    bytes_per_head_token = float(constants.BF16_BYTES) * head_dimension + float(
        constants.FP32_BYTES
    ) * (head_dimension + constants.LSE_SCALARS_PER_HEAD)
    dcp_wire_bytes = (
        num_layers
        * (dcp_degree - 1)
        * active_tokens
        * local_attention_heads
        * bytes_per_head_token
    )
    dcp_hops = round(math.log2(dcp_degree))
    # Floor comm_us prices one collective call per boundary (per_op_call_factor=1).
    dcp_calls = num_layers * constants.DCP_COLLECTIVES_PER_ATTN_LAYER * dcp_hops
    expected_dcp_comm_delta_us = (
        dcp_wire_bytes / tpu7x_chip.ici_egress_bw_bytes_per_s
        + dcp_calls * tpu7x_chip.collective_latency_s
    ) * 1e6
    # Two rounded comm_us values enter the difference vs unrounded expected delta.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert mixed_dcp_comm_delta_us > 0.0
    assert mixed_dcp_comm_delta_us == pytest.approx(
        decode_dcp_comm_delta_us, abs=us_rounding_bound
    )
    assert mixed_dcp_comm_delta_us == pytest.approx(
        expected_dcp_comm_delta_us, abs=us_rounding_bound
    )


def test_sparse_zero_window_tokens_keeps_dense_disagg_handoff_wire_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep dense KV wire bytes in disagg handoff when window_tokens is zero."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    num_layers = 4
    hidden_size = 512
    attention_heads = 4
    kv_heads = 4
    head_dimension = 128
    window_bytes_per_token = 512.0
    baseline_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="csa-zero-window-disagg-baseline",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=attention_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dimension,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="bf16",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=0,
                window_bytes_per_token=0.0,
                window_layers=(),
                kv_owners=(),
                shared_kv_mqa=False,
            ),
        )
    )
    degenerate_profiles = (
        models.finalize_model_profile(
            replace(
                baseline_profile,
                name="csa-zero-window-with-layers-disagg",
                sparse_attn=specs.SparseAttnSpec(
                    kind="csa",
                    window_tokens=0,
                    window_bytes_per_token=window_bytes_per_token,
                    window_layers=tuple(range(num_layers)),
                    kv_owners=(),
                    shared_kv_mqa=False,
                ),
            )
        ),
        models.finalize_model_profile(
            replace(
                baseline_profile,
                name="csa-zero-window-empty-layers-disagg",
                sparse_attn=specs.SparseAttnSpec(
                    kind="csa",
                    window_tokens=0,
                    window_bytes_per_token=window_bytes_per_token,
                    window_layers=(),
                    kv_owners=(),
                    shared_kv_mqa=False,
                ),
            )
        ),
    )
    unit_preset = models.DeploymentPreset(
        decode=models.ParallelLayout(tp=1, ep=1),
        prefill=models.ParallelLayout(tp=1, ep=1),
    )
    monkeypatch.setitem(regimes.DEPLOYMENT_PRESETS, baseline_profile.name, unit_preset)
    baseline_handoff = advisor.advise_regimes(
        baseline_profile, tpu7x_chip
    ).disagg_handoff
    assert baseline_handoff is not None

    dense_kv_bytes_per_token_per_layer = (
        2 * kv_heads * head_dimension * float(constants.BF16_BYTES)
    )
    expected_dense_kv_wire_bytes = (
        num_layers * constants.DEFAULT_PREFILL_ISL * dense_kv_bytes_per_token_per_layer
    )
    # DisaggHandoffSpec.kv_wire_mb rounds to 2 decimals; two rounded values enter.
    kv_wire_mb_decimals = 2
    kv_wire_mb_rounding_bound = 2.0 * (0.5 * 10.0 ** (-kv_wire_mb_decimals))
    expected_dense_kv_wire_mb = round(
        expected_dense_kv_wire_bytes / 1e6, kv_wire_mb_decimals
    )

    for degenerate_profile in degenerate_profiles:
        monkeypatch.setitem(
            regimes.DEPLOYMENT_PRESETS, degenerate_profile.name, unit_preset
        )
        handoff = advisor.advise_regimes(degenerate_profile, tpu7x_chip).disagg_handoff
        assert handoff is not None
        assert handoff.kv_wire_mb > 0.0
        assert handoff.kv_wire_mb == pytest.approx(
            expected_dense_kv_wire_mb, abs=kv_wire_mb_rounding_bound
        )
        assert handoff.kv_wire_mb == baseline_handoff.kv_wire_mb


def _assert_disagg_kv_wire_mb(
    monkeypatch: pytest.MonkeyPatch,
    profile: models.ModelProfile,
    expected_kv_bytes: float,
) -> specs.DisaggHandoffSpec:
    """Register unit deployment preset and verify public handoff KV wire MB."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    unit_preset = models.DeploymentPreset(
        decode=models.ParallelLayout(tp=1, ep=1),
        prefill=models.ParallelLayout(tp=1, ep=1),
    )
    bytes_per_mb = 1_000_000.0
    monkeypatch.setitem(regimes.DEPLOYMENT_PRESETS, profile.name, unit_preset)
    handoff = advisor.advise_regimes(profile, tpu7x_chip).disagg_handoff
    assert handoff is not None
    assert handoff.kv_wire_mb == pytest.approx(
        expected_kv_bytes / bytes_per_mb, abs=ROUND_HALF_UNIT_HANDOFF_MB
    )
    return handoff


def test_sparse_attn_disagg_handoff_wire_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P/D handoff KV wire bytes for CSA, QSA, and FP8/INT4 MSA profiles."""
    isl = constants.DEFAULT_PREFILL_ISL
    csa_profile, csa_spec = build_csa_shared_owner_profile()
    expected_csa_kv_wire = (
        sum(
            (isl / owner.record_tokens)
            * (
                owner.record_elems * (owner.elem_bytes or 0.0)
                + owner.record_overhead_bytes
            )
            for owner in (*csa_spec.kv_owners, *csa_spec.index_owners)
        )
        + len(csa_spec.window_layers)
        * min(isl, csa_spec.window_tokens)
        * csa_spec.window_bytes_per_token
        + float(csa_spec.kv_owner_ring_bytes_per_req)
    )
    csa_handoff = _assert_disagg_kv_wire_mb(
        monkeypatch, csa_profile, expected_csa_kv_wire
    )
    assert csa_handoff.state_wire_mb == 0.0

    _, (qsa_profile, _), (msa_profile, _) = build_saturation_test_profiles()
    qsa_sparse = qsa_profile.sparse_attn
    assert qsa_sparse is not None
    expected_qsa_kv_wire = qsa_profile.num_attention_layers * (
        isl
        * 2.0
        * qsa_profile.num_kv_heads
        * qsa_profile.head_dim
        * constants.DTYPE_BYTES["fp8"]
        + (isl / float(qsa_sparse.index_compress_ratio))
        * qsa_sparse.index_dim
        * float(constants.FP32_BYTES)
    )
    _assert_disagg_kv_wire_mb(monkeypatch, qsa_profile, expected_qsa_kv_wire)

    msa_sparse = msa_profile.sparse_attn
    assert msa_sparse is not None
    expected_msa_fp8_kv_wire = (
        msa_profile.num_attention_layers
        * isl
        * (
            2.0
            * msa_profile.num_kv_heads
            * msa_profile.head_dim
            * constants.DTYPE_BYTES["fp8"]
            + msa_sparse.index_dim * constants.DTYPE_BYTES["fp8"]
        )
    )
    _assert_disagg_kv_wire_mb(monkeypatch, msa_profile, expected_msa_fp8_kv_wire)

    msa_window_bytes_per_token = float(
        2
        * msa_profile.num_kv_heads
        * msa_profile.head_dim
        * constants.DTYPE_BYTES["fp8"]
    )
    msa_int4_profile = models.finalize_model_profile(
        replace(
            msa_profile,
            name="synthetic-msa-int4-swa",
            kv_dtype="int4_per_token_head",
            sparse_attn=replace(
                msa_sparse,
                window_bytes_per_token=msa_window_bytes_per_token,
                window_layers=tuple(range(msa_profile.num_attention_layers)),
            ),
        )
    )
    tile_tokens = constants.ATTN_TILE_TOKENS
    scale_tiles = math.ceil(
        msa_int4_profile.num_kv_heads / constants.INT4_SCALE_PAGE_MAX_KV_HEADS
    )
    int4_kv_page_bytes = (
        tile_tokens
        * 2
        * msa_int4_profile.head_dim
        * constants.DTYPE_BYTES["int4_per_token_head"]
        * msa_int4_profile.num_kv_heads
        + scale_tiles * constants.INT4_SCALE_PAGE_BYTES_PER_TOK * tile_tokens
    )
    int4_index_record_bytes = (
        msa_sparse.index_dim * constants.DTYPE_BYTES["int4_per_token_head"]
        + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES
    )
    expected_msa_int4_kv_wire = msa_int4_profile.num_attention_layers * (
        (isl / float(tile_tokens)) * int4_kv_page_bytes
        + isl * int4_index_record_bytes
        + min(isl, msa_sparse.window_tokens) * msa_window_bytes_per_token
    )
    _assert_disagg_kv_wire_mb(monkeypatch, msa_int4_profile, expected_msa_int4_kv_wire)


def test_host_table_state_disagg_handoff_wire_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P/D handoff state wire bytes include linear and host-table state."""
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    unit_preset = models.DeploymentPreset(
        decode=models.ParallelLayout(tp=1, ep=1),
        prefill=models.ParallelLayout(tp=1, ep=1),
    )
    bytes_per_mb = 1_000_000.0
    ple_state_bytes = 250_000
    base_state_profile = models.finalize_model_profile(
        replace(
            build_host_table_profile("handoff-state-base", num_layers=8),
            num_linear_layers=4,
            num_attention_layers=4,
            linear_key_heads=8,
            linear_value_heads=16,
            linear_key_dim=128,
            linear_value_dim=128,
            linear_conv_kernel=4,
            state_dtype="bf16",
        )
    )
    ple_state_table = specs.HostTableBreakSpec(
        name="ple",
        layers=(2,),
        table_bytes_total=1024 * 1024,
        h2d_bytes_per_token=2560.0,
        hbm_resident=True,
        shard_axis="tp",
        state_bytes_per_request=ple_state_bytes,
        dense_proj_params=1024,
        replicated_projection=True,
    )
    table_state_profile = models.finalize_model_profile(
        replace(
            base_state_profile,
            name="handoff-state-with-ple",
            host_tables=(ple_state_table,),
        )
    )
    monkeypatch.setitem(
        regimes.DEPLOYMENT_PRESETS, base_state_profile.name, unit_preset
    )
    monkeypatch.setitem(
        regimes.DEPLOYMENT_PRESETS, table_state_profile.name, unit_preset
    )
    z_dim = base_state_profile.linear_value_heads * base_state_profile.linear_value_dim
    qkv_linear = (
        2 * base_state_profile.linear_key_heads * base_state_profile.linear_key_dim
        + z_dim
    )
    linear_state_bytes = (
        base_state_profile.num_linear_layers
        * (
            z_dim * base_state_profile.linear_key_dim
            + qkv_linear * base_state_profile.linear_conv_kernel
        )
        * constants.DTYPE_BYTES["bf16"]
    )
    base_state_handoff = advisor.advise_regimes(
        base_state_profile, tpu7x_chip
    ).disagg_handoff
    table_state_handoff = advisor.advise_regimes(
        table_state_profile, tpu7x_chip
    ).disagg_handoff
    assert base_state_handoff is not None
    assert table_state_handoff is not None
    assert base_state_handoff.state_wire_mb == pytest.approx(
        linear_state_bytes / bytes_per_mb, abs=ROUND_HALF_UNIT_HANDOFF_MB
    )
    assert table_state_handoff.state_wire_mb == pytest.approx(
        (linear_state_bytes + ple_state_bytes) / bytes_per_mb,
        abs=ROUND_HALF_UNIT_HANDOFF_MB,
    )
    assert table_state_handoff.state_wire_mb > base_state_handoff.state_wire_mb


def _build_window_pcp_test_profile(
    name: str,
    *,
    geometry: tuple[int, int, int],
    window_tokens: int,
    window_bytes_per_token: float,
    kv_owners: tuple[specs.SparseCacheOwner, ...] = (),
) -> models.ModelProfile:
    """Build a finalized sparse profile for sliding-window PCP ring tests."""
    num_layers, kv_heads, head_dimension = geometry
    return models.finalize_model_profile(
        models.ModelProfile(
            name=name,
            num_layers=num_layers,
            hidden_size=512,
            num_attention_heads=4,
            num_kv_heads=kv_heads,
            head_dim=head_dimension,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype="bf16",
            sparse_attn=specs.SparseAttnSpec(
                kind="csa",
                window_tokens=window_tokens,
                window_bytes_per_token=window_bytes_per_token,
                window_layers=tuple(range(num_layers)),
                kv_owners=kv_owners,
                shared_kv_mqa=False,
            ),
        )
    )


@dataclasses.dataclass(frozen=True)
class WindowPcpRingScenario:
    """Parameterized sliding-window PCP ring transfer verification scenario."""

    name: str
    geometry: tuple[int, int, int]
    window_tokens: int
    isl: int
    phase: specs.Phase = "prefill"
    batch: int = 1
    chunk_size: int = 0
    microbatches: int = 0
    tp: int = 1
    pp: int = 1
    pcp: int = 4
    kv_owners: tuple[specs.SparseCacheOwner, ...] = ()
    check_mode: str = ""


WINDOW_PCP_KV_OWNERS = (
    specs.SparseCacheOwner(
        layer=0,
        record_tokens=2.0,
        record_elems=128,
        elem_bytes=1.0,
        record_overhead_bytes=0.0,
        replication="per_rank",
        users=(0, 1),
    ),
    specs.SparseCacheOwner(
        layer=2,
        record_tokens=2.0,
        record_elems=128,
        elem_bytes=1.0,
        record_overhead_bytes=0.0,
        replication="per_rank",
        users=(2, 3),
    ),
)

WINDOW_PCP_RING_CASES = [
    pytest.param(
        WindowPcpRingScenario(
            name="csa-window-only-pcp-activation",
            geometry=(4, 4, 128),
            window_tokens=256,
            isl=1024,
            chunk_size=1024,
            check_mode="pcp1_zero",
        ),
        id="activates_above_one",
    ),
    pytest.param(
        WindowPcpRingScenario(
            name="csa-window-only-pcp-cap",
            geometry=(4, 4, 128),
            window_tokens=2048,
            isl=1024,
            chunk_size=1024,
            check_mode="dense_cap",
        ),
        id="caps_at_dense_form",
    ),
    pytest.param(
        WindowPcpRingScenario(
            name="csa-window-only-two-requests",
            geometry=(4, 4, 128),
            window_tokens=256,
            isl=1024,
            batch=2,
            microbatches=1,
            check_mode="double_batch",
        ),
        id="doubles_for_two_prefill_requests",
    ),
    pytest.param(
        WindowPcpRingScenario(
            name="csa-window-plus-owners-pcp",
            geometry=(4, 4, 128),
            window_tokens=256,
            isl=1024,
            chunk_size=1024,
            kv_owners=WINDOW_PCP_KV_OWNERS,
            check_mode="sum_owners",
        ),
        id="sums_both_terms",
    ),
    pytest.param(
        WindowPcpRingScenario(
            name="csa-window-mixed-phase-pcp",
            geometry=(4, 4, 128),
            window_tokens=128,
            isl=1024,
            phase="mixed",
            batch=8,
            chunk_size=1024,
            check_mode="mixed_batch_invariant",
        ),
        id="uses_chunk_requests",
    ),
    pytest.param(
        WindowPcpRingScenario(
            name="csa-window-tp-pp-pcp",
            geometry=(6, 4, 128),
            window_tokens=256,
            isl=2048,
            tp=2,
            pp=2,
            check_mode="tp_pp_and_decode_verify",
        ),
        id="scales_with_tp_pp_and_zeros_in_decode_verify",
    ),
]


def _expected_window_pcp_comm_us(
    scenario: WindowPcpRingScenario,
    window_bytes_per_token: float,
    chip_spec: specs.ChipSpec,
) -> float:
    """Compute expected PCP sliding-window plus KV-owner ring latency in us."""
    num_layers, kv_heads, _head_dim = scenario.geometry
    if scenario.phase == "mixed":
        tokens_per_rank = scenario.chunk_size // scenario.pcp
        prefill_requests = max(1.0, (tokens_per_rank * scenario.pcp) / scenario.isl)
    else:
        tokens_per_rank = (scenario.batch * scenario.isl) // scenario.pcp
        prefill_requests = float(scenario.batch)
    window_ring_tokens = min(
        prefill_requests * scenario.window_tokens,
        (scenario.pcp - 1) * tokens_per_rank,
    )
    pp_layers = math.ceil(num_layers / scenario.pp)
    head_scale = (kv_heads // scenario.tp) / kv_heads
    window_ring_bytes = (
        window_ring_tokens * pp_layers * window_bytes_per_token * head_scale
    )
    owner_ring_bytes = sum(
        (scenario.pcp - 1)
        * tokens_per_rank
        * (owner.record_elems * (owner.elem_bytes or 0.0) / owner.record_tokens)
        for owner in scenario.kv_owners
    )
    total_us = (
        (window_ring_bytes + owner_ring_bytes) / chip_spec.ici_link_bw_bytes_per_s
    ) * 1e6
    return (
        total_us
        if scenario.check_mode == "tp_pp_and_decode_verify"
        else round(total_us, verdict.ROUND_US_DECIMALS)
    )


def _window_pcp_per_op_comm_us(
    profile: models.ModelProfile,
    workload: specs.WorkloadSpec,
    chip_spec: specs.ChipSpec,
) -> float:
    """Evaluate `per_op.comm_us` for one window-PCP scenario profile and workload."""
    return scope_map(advisor.evaluate_scopes(profile, workload, chip_spec))[
        "per_op"
    ].comm_us


def _assert_window_pcp_tp_pp_and_decode_verify(
    window_profile: models.ModelProfile,
    workload: specs.WorkloadSpec,
    scenario: WindowPcpRingScenario,
    expected_comm_us: float,
) -> None:
    """Assert TP/PP window ring scaling and zero window ring in decode/verify."""
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    baseline_profile = _build_window_pcp_test_profile(
        f"{scenario.name}-baseline",
        geometry=scenario.geometry,
        window_tokens=0,
        window_bytes_per_token=0.0,
    )
    unsharded_workload = replace(workload, tp=1, pp=1)
    sharded_delta_us = _window_pcp_per_op_comm_us(
        window_profile, workload, chip_spec
    ) - _window_pcp_per_op_comm_us(baseline_profile, workload, chip_spec)
    unsharded_delta_us = _window_pcp_per_op_comm_us(
        window_profile, unsharded_workload, chip_spec
    ) - _window_pcp_per_op_comm_us(baseline_profile, unsharded_workload, chip_spec)
    # Two rounded microsecond terms enter each delta subtraction.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert sharded_delta_us == pytest.approx(expected_comm_us, abs=us_rounding_bound)
    # Scaling by (tp * pp) multiplies the unrounded term alongside both deltas.
    scaling_us_bound = float(scenario.tp * scenario.pp + 1) * us_rounding_bound
    assert unsharded_delta_us == pytest.approx(
        scenario.tp * scenario.pp * sharded_delta_us, abs=scaling_us_bound
    )
    for non_prefill_phase, verify_spec_tokens in (("decode", 0), ("verify", 3)):
        phase_workload = specs.WorkloadSpec(
            phase=non_prefill_phase,
            batch=4,
            tp=scenario.tp,
            pp=scenario.pp,
            pcp=scenario.pcp,
            ep=1,
            dcp=1,
            context=scenario.isl,
            spec_tokens=verify_spec_tokens,
            dispatch_regime="zero_floor",
        )
        for check_workload in (phase_workload, replace(phase_workload, tp=1, pp=1)):
            assert _window_pcp_per_op_comm_us(
                window_profile, check_workload, chip_spec
            ) == _window_pcp_per_op_comm_us(baseline_profile, check_workload, chip_spec)


def _assert_window_pcp_extra_check(
    window_profile: models.ModelProfile,
    workload: specs.WorkloadSpec,
    scenario: WindowPcpRingScenario,
    primary_comm_us: float,
) -> None:
    """Assert mode-specific sliding-window PCP ring invariants."""
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    window_bytes_per_token = (
        window_profile.sparse_attn.window_bytes_per_token
        if window_profile.sparse_attn is not None
        else 0.0
    )
    if scenario.check_mode == "pcp1_zero":
        assert (
            _window_pcp_per_op_comm_us(
                window_profile, replace(workload, pcp=1), chip_spec
            )
            == 0.0
        )
    elif scenario.check_mode == "dense_cap":
        assert scenario.window_tokens > (scenario.pcp - 1) * (
            scenario.isl // scenario.pcp
        )
        dense_profile = models.finalize_model_profile(
            replace(window_profile, name="dense-pcp-ring-reference", sparse_attn=None)
        )
        assert primary_comm_us == _window_pcp_per_op_comm_us(
            dense_profile, workload, chip_spec
        )
    elif scenario.check_mode == "double_batch":
        single_comm_us = _window_pcp_per_op_comm_us(
            window_profile, replace(workload, batch=1), chip_spec
        )
        assert primary_comm_us == pytest.approx(
            2.0 * single_comm_us, abs=3.0 * ROUND_HALF_UNIT_US
        )
    elif scenario.check_mode == "sum_owners":
        window_only_profile = _build_window_pcp_test_profile(
            "csa-window-component-only",
            geometry=scenario.geometry,
            window_tokens=scenario.window_tokens,
            window_bytes_per_token=window_bytes_per_token,
            kv_owners=(),
        )
        owners_only_profile = _build_window_pcp_test_profile(
            "csa-owners-component-only",
            geometry=scenario.geometry,
            window_tokens=0,
            window_bytes_per_token=0.0,
            kv_owners=scenario.kv_owners,
        )
        summed_components_us = _window_pcp_per_op_comm_us(
            window_only_profile, workload, chip_spec
        ) + _window_pcp_per_op_comm_us(owners_only_profile, workload, chip_spec)
        assert primary_comm_us == pytest.approx(
            summed_components_us, abs=3.0 * ROUND_HALF_UNIT_US
        )
    elif scenario.check_mode == "mixed_batch_invariant":
        assert primary_comm_us == _window_pcp_per_op_comm_us(
            window_profile, replace(workload, batch=1), chip_spec
        )
    else:
        msg = f"Unknown check_mode: {scenario.check_mode!r}"
        raise ValueError(msg)


@pytest.mark.parametrize("scenario", WINDOW_PCP_RING_CASES)
def test_sparse_window_pcp_ring_comm(scenario: WindowPcpRingScenario) -> None:
    """Verify sliding-window PCP ring bytes, caps, sums, and TP/PP/phase gating."""
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    _num_layers, kv_heads, head_dimension = scenario.geometry
    kv_tensors_per_head = 2
    window_bytes_per_token = float(
        kv_tensors_per_head * kv_heads * head_dimension * float(constants.BF16_BYTES)
    )
    window_profile = _build_window_pcp_test_profile(
        scenario.name,
        geometry=scenario.geometry,
        window_tokens=scenario.window_tokens,
        window_bytes_per_token=window_bytes_per_token,
        kv_owners=scenario.kv_owners,
    )
    workload = specs.WorkloadSpec(
        phase=scenario.phase,
        batch=scenario.batch,
        isl=scenario.isl,
        chunk_size=scenario.chunk_size,
        microbatches=scenario.microbatches,
        tp=scenario.tp,
        pp=scenario.pp,
        pcp=scenario.pcp,
        ep=1,
        dcp=1,
        dispatch_regime="zero_floor",
    )
    expected_comm_us = _expected_window_pcp_comm_us(
        scenario, window_bytes_per_token, chip_spec
    )
    if scenario.check_mode == "tp_pp_and_decode_verify":
        _assert_window_pcp_tp_pp_and_decode_verify(
            window_profile, workload, scenario, expected_comm_us
        )
        return
    primary_comm_us = _window_pcp_per_op_comm_us(window_profile, workload, chip_spec)
    assert primary_comm_us == pytest.approx(
        expected_comm_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    _assert_window_pcp_extra_check(window_profile, workload, scenario, primary_comm_us)


def _build_minimal_moe_hf_config(
    *,
    num_layers: int = 8,
    hidden_size: int = 2048,
    moe_intermediate_size: int = 2048,
    num_experts: int = 16,
    top_k: int = 2,
) -> dict[str, object]:
    """Build a minimal valid MoE HuggingFace config dict for parser tests."""
    return {
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "dtype": "bfloat16",
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_size,
            "intermediate_size": 0,
            "moe_intermediate_size": moe_intermediate_size,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
        }
    }


def _build_minimal_dense_hf_config(num_layers: int = 8) -> dict[str, object]:
    """Build a minimal valid dense HuggingFace config dict for parser tests."""
    return {
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "dtype": "bfloat16",
            "num_hidden_layers": num_layers,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
        }
    }


def test_expert_block_k_resolves_mxfp4_with_dense_block_size() -> None:
    """Verify expert_weight_block_k triggers mxfp4 pricing even with dense block_k."""
    num_layers = 8
    hidden_size = 2048
    moe_inter = 2048
    num_experts = 16
    dense_block_k = 128
    config_mapping = _build_minimal_moe_hf_config(
        num_layers=num_layers,
        hidden_size=hidden_size,
        moe_intermediate_size=moe_inter,
        num_experts=num_experts,
        top_k=2,
    )
    config_mapping["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [dense_block_k, dense_block_k],
        "expert_dtype": "fp4",
        "scale_fmt": "ue8m0",
        "expert_weight_block_k": constants.MXFP4_BLOCK_K,
    }
    parsed_profile = models.parse_hf_config_profile(
        config_mapping, name="dense-128-mxfp4-32"
    )
    assert parsed_profile.weight_block_k == dense_block_k
    assert parsed_profile.expert_weight_block_k == constants.MXFP4_BLOCK_K
    assert parsed_profile.expert_dtype == "mxfp4"

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    decode_workload = specs.WorkloadSpec(
        phase="decode", batch=1, tp=1, ep=1, context=1024
    )
    fp4_profile = models.finalize_model_profile(
        replace(parsed_profile, expert_dtype="fp4")
    )
    mxfp4_report = advisor.advise(parsed_profile, decode_workload, tpu7x_chip)
    fp4_report = advisor.advise(fp4_profile, decode_workload, tpu7x_chip)
    # Routed experts hold gate, up, and down projections of [hidden, moe_inter].
    routed_projections = 3
    routed_expert_params = (
        num_layers * num_experts * routed_projections * hidden_size * moe_inter
    )
    dtype_byte_diff = constants.DTYPE_BYTES["fp4"] - constants.DTYPE_BYTES["mxfp4"]
    expected_hbm_delta_gb = (routed_expert_params * dtype_byte_diff) / BYTES_PER_GB
    hbm_round_tol_gb = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    assert fp4_report.hbm_used_gb - mxfp4_report.hbm_used_gb == pytest.approx(
        expected_hbm_delta_gb, abs=hbm_round_tol_gb
    )


def test_act_and_expert_dtype_overrides_clear_expert_act_dtype() -> None:
    """Verify act_dtype and unquantized expert overrides clear expert_act_dtype.

    Quantized expert_dtype overrides preserve expert_act_dtype.
    """
    num_layers = 4
    hidden_size = 2048
    moe_inter = 2048
    top_k = 2
    config_mapping = _build_minimal_moe_hf_config(
        num_layers=num_layers,
        hidden_size=hidden_size,
        moe_intermediate_size=moe_inter,
        num_experts=2,
        top_k=top_k,
    )
    config_mapping["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "modules_to_not_convert": ["model.layers.*.self_attn.q_proj"],
    }
    base_profile = models.parse_hf_config_profile(config_mapping, name="dyn-moe-fp8")
    assert base_profile.expert_act_dtype == "fp8"

    act_overridden = models.resolve_model_profile(base_profile, act_dtype="bf16")
    assert act_overridden.act_dtype == "bf16"
    assert act_overridden.expert_act_dtype == ""

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    compute_chip = replace(
        tpu7x_chip,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        vector_f32_ops_per_s=UNBOUNDED_RATE,
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
    )
    prefill_isl = 1024
    workload = specs.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=prefill_isl,
        tp=1,
        ep=1,
        dispatch_regime="zero_floor",
    )
    base_compute_us = scope_map(
        advisor.evaluate_scopes(base_profile, workload, compute_chip)
    )["per_op"].compute_us
    act_compute_us = scope_map(
        advisor.evaluate_scopes(act_overridden, workload, compute_chip)
    )["per_op"].compute_us
    routed_projections = 3
    flops_moe = (
        2.0
        * prefill_isl
        * num_layers
        * top_k
        * (routed_projections * hidden_size * moe_inter)
    )
    expected_delta_us = (
        flops_moe
        * (1.0 / tpu7x_chip.bf16_flops_per_s - 1.0 / tpu7x_chip.fp8_flops_per_s)
        * 1e6
    )
    assert act_compute_us - base_compute_us == pytest.approx(
        expected_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )

    base_compute_us = scope_map(
        roofline.evaluate_scopes(base_profile, specs.WorkloadSpec(), "tpu7x")
    )["per_op"].compute_us

    expert_overridden = models.resolve_model_profile(base_profile, expert_dtype="bf16")
    assert expert_overridden.expert_dtype == "bf16"
    assert expert_overridden.expert_act_dtype == ""

    expert_mxfp4 = models.resolve_model_profile(base_profile, expert_dtype="mxfp4")
    assert expert_mxfp4.expert_dtype == "mxfp4"
    assert expert_mxfp4.expert_act_dtype == "fp8"

    expert_same = models.resolve_model_profile(base_profile, expert_dtype="fp8")
    assert expert_same.expert_dtype == "fp8"
    assert expert_same.expert_act_dtype == "fp8"
    assert (
        scope_map(roofline.evaluate_scopes(expert_same, specs.WorkloadSpec(), "tpu7x"))[
            "per_op"
        ].compute_us
        == base_compute_us
    )

    shared_quant_base = replace(base_profile, weight_dtype="fp8")
    cascaded_bf16 = models.resolve_model_profile(shared_quant_base, weight_dtype="bf16")
    assert cascaded_bf16.expert_dtype == "bf16"
    assert cascaded_bf16.expert_act_dtype == ""

    kv_overridden = models.resolve_model_profile(base_profile, kv_dtype="bf16")
    assert kv_overridden.expert_act_dtype == "fp8"


@pytest.mark.parametrize(
    ("field_name", "extra_fields"),
    [
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": ["bad"]},
            id="kv_source-str_elem",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": [True]},
            id="kv_source-bool_elem",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": "0,1"},
            id="kv_source-str",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": 3},
            id="kv_source-int",
        ),
        pytest.param(
            "index_source_layer_ids",
            {"kv_source_layer_ids": [0], "index_source_layer_ids": ["bad"]},
            id="index_source-str_elem",
        ),
        pytest.param(
            "compress_ratios",
            {"kv_source_layer_ids": [0], "compress_ratios": ["bad"]},
            id="compress_ratios-str_elem",
        ),
        pytest.param(
            "ple_layer_ids",
            {"ple_layer_ids": ["bad"]},
            id="ple_layers-str_elem",
        ),
        pytest.param(
            "ple_layer_ids",
            {"ple_layer_ids": [1.5]},
            id="ple_layers-float_elem",
        ),
        pytest.param(
            "engram_layer_ids",
            {"engram_layer_ids": ["bad"]},
            id="engram_layers-str_elem",
        ),
        pytest.param(
            "engram_num_embeddings",
            {"engram_layer_ids": [1], "engram_num_embeddings": ["bad"]},
            id="engram_num_embeddings-str_elem",
        ),
        pytest.param(
            "kda_layers",
            {"linear_attn_config": {"kda_layers": "0,1"}},
            id="kda_layers-str",
        ),
        pytest.param(
            "kda_layers",
            {"linear_attn_config": {"kda_layers": 3}},
            id="kda_layers-int",
        ),
        pytest.param(
            "full_attn_layers",
            {"linear_attn_config": {"full_attn_layers": "0,1"}},
            id="full_attn_layers-str",
        ),
        pytest.param(
            "full_attn_layers",
            {"linear_attn_config": {"full_attn_layers": 3}},
            id="full_attn_layers-int",
        ),
    ],
)
def test_malformed_hf_layer_and_ratio_sequences_fail_instead_of_zeroing(
    field_name: str,
    extra_fields: dict[str, object],
) -> None:
    """Verify malformed sparse and host-table integer sequences fail loudly."""
    config_mapping = _build_minimal_dense_hf_config()
    text_cfg = cast("dict[str, object]", config_mapping["text_config"])
    text_cfg.update(extra_fields)
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(config_mapping, name="bad-seq")


@pytest.mark.parametrize(
    ("extra_fields", "expected_kind"),
    [
        pytest.param(
            {"linear_attn_config": {"kda_layers": None, "full_attn_layers": None}},
            "zero_linear",
            id="absent-none",
        ),
        pytest.param(
            {"linear_attn_config": {"kda_layers": [], "full_attn_layers": []}},
            "zero_linear",
            id="absent-empty",
        ),
        pytest.param(
            {"kv_source_layer_ids": [0, 4]},
            "sparse",
            id="valid-csa-layers",
        ),
    ],
)
def test_hf_layer_and_ratio_sequences_accept_absent_and_valid_lists(
    extra_fields: dict[str, object],
    expected_kind: str,
) -> None:
    """Verify absent linear layer lists parse 0 layers and valid CSA lists parse."""
    config_mapping = _build_minimal_dense_hf_config()
    cast("dict[str, object]", config_mapping["text_config"]).update(extra_fields)
    profile = models.parse_hf_config_profile(config_mapping, name="valid-seq")
    if expected_kind == "sparse":
        assert profile.sparse_attn is not None
    else:
        assert profile.num_linear_layers == 0


def test_msa_zero_blocks_preserved() -> None:
    """Verify explicit zero MSA fields stay 0 instead of falling back to defaults."""
    zero_msa_config = _build_minimal_dense_hf_config()
    cast("dict[str, object]", zero_msa_config["text_config"])[
        "sparse_attention_config"
    ] = {
        "use_sparse_attention": True,
        "sparse_block_size": 128,
        "sparse_local_block": 0,
        "sparse_topk_blocks": 0,
        "sparse_num_index_heads": 0,
        "sparse_index_dim": 0,
    }
    zero_profile = models.parse_hf_config_profile(zero_msa_config, name="msa-zero")
    assert zero_profile.sparse_attn is not None
    assert zero_profile.sparse_attn.window_tokens == 0
    assert zero_profile.sparse_attn.select_tokens == 0
    assert zero_profile.sparse_attn.index_heads == 0
    assert zero_profile.sparse_attn.index_dim == 0


@pytest.mark.parametrize(
    ("field_name", "sparse_config"),
    [
        pytest.param("sparse_attention_config", "bad", id="non_mapping"),
        pytest.param(
            "use_sparse_attention",
            {"use_sparse_attention": "false"},
            id="use_sparse-str",
        ),
        pytest.param(
            "use_sparse_attention",
            {"use_sparse_attention": 1},
            id="use_sparse-int",
        ),
        *[
            pytest.param(
                key,
                {"use_sparse_attention": True, key: bad_value},
                id=f"{key}-{type(bad_value).__name__}_{bad_value}",
            )
            for key in (
                "sparse_local_block",
                "sparse_topk_blocks",
                "sparse_block_size",
                "sparse_num_index_heads",
                "sparse_index_dim",
            )
            for bad_value in (-1, True, False)
        ],
    ],
)
def test_msa_zero_blocks_preserved_and_invalid_fields_rejected(
    field_name: str,
    sparse_config: object,
) -> None:
    """Verify invalid MSA sparse_attention_config shapes and scalar values fail."""
    bad_config = _build_minimal_dense_hf_config()
    cast("dict[str, object]", bad_config["text_config"])["sparse_attention_config"] = (
        sparse_config
    )
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(bad_config, name="bad-msa")


CSA_HOST_LAYER_TEST_LAYERS = 8


@pytest.mark.parametrize(
    ("field_name", "extra_fields"),
    [
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": [-1]},
            id="kv_source-negative",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": [CSA_HOST_LAYER_TEST_LAYERS]},
            id="kv_source-oob",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": [2, 2]},
            id="kv_source-duplicate",
        ),
        pytest.param(
            "index_source_layer_ids",
            {"kv_source_layer_ids": [0], "index_source_layer_ids": [-1]},
            id="index_source-negative",
        ),
        pytest.param(
            "index_source_layer_ids",
            {
                "kv_source_layer_ids": [0],
                "index_source_layer_ids": [CSA_HOST_LAYER_TEST_LAYERS],
            },
            id="index_source-oob",
        ),
        pytest.param(
            "index_source_layer_ids",
            {"kv_source_layer_ids": [0], "index_source_layer_ids": [3, 3]},
            id="index_source-duplicate",
        ),
        pytest.param("ple_layer_ids", {"ple_layer_ids": [0]}, id="ple-layer0"),
        pytest.param(
            "ple_layer_ids",
            {"ple_layer_ids": [CSA_HOST_LAYER_TEST_LAYERS + 1]},
            id="ple-oob",
        ),
        pytest.param("ple_layer_ids", {"ple_layer_ids": [2, 2]}, id="ple-duplicate"),
        pytest.param(
            "engram_layer_ids",
            {"engram_layer_ids": [-1], "engram_num_embeddings": [1000]},
            id="engram-negative",
        ),
        pytest.param(
            "engram_layer_ids",
            {
                "engram_layer_ids": [CSA_HOST_LAYER_TEST_LAYERS],
                "engram_num_embeddings": [1000],
            },
            id="engram-oob",
        ),
        pytest.param(
            "engram_layer_ids",
            {"engram_layer_ids": [1, 1], "engram_num_embeddings": [1000, 1000]},
            id="engram-duplicate",
        ),
        pytest.param(
            "engram_num_embeddings",
            {"engram_layer_ids": [1, 3]},
            id="engram_num_embeddings-missing",
        ),
        pytest.param(
            "engram_num_embeddings",
            {"engram_layer_ids": [1, 3], "engram_num_embeddings": [1000]},
            id="engram_num_embeddings-short",
        ),
        pytest.param(
            "engram_num_embeddings",
            {
                "engram_layer_ids": [1, 3],
                "engram_num_embeddings": [1000, 1000, 1000],
            },
            id="engram_num_embeddings-long",
        ),
        pytest.param(
            "engram_num_embeddings",
            {"engram_layer_ids": [1, 3], "engram_num_embeddings": [-5, 1000]},
            id="engram_num_embeddings-negative",
        ),
        pytest.param(
            "compress_ratios",
            {
                "kv_source_layer_ids": [0],
                "compress_ratios": [-2, *([1] * (CSA_HOST_LAYER_TEST_LAYERS - 1))],
            },
            id="compress_ratios-negative",
        ),
        pytest.param(
            "compress_ratios",
            {
                "kv_source_layer_ids": [0],
                "compress_ratios": [*([1] * CSA_HOST_LAYER_TEST_LAYERS), -1],
            },
            id="compress_ratios-trailing_neg",
        ),
        pytest.param(
            "compress_ratios",
            {
                "kv_source_layer_ids": [0],
                "compress_ratios": [2] * (CSA_HOST_LAYER_TEST_LAYERS - 1),
            },
            id="compress_ratios-short",
        ),
    ],
)
def test_csa_and_host_layers_reject_out_of_bounds_duplicates_and_mismatch(
    field_name: str,
    extra_fields: dict[str, object],
) -> None:
    """Verify CSA/host layer IDs reject out-of-bounds, duplicate, and short lists."""
    config_mapping = _build_minimal_dense_hf_config(
        num_layers=CSA_HOST_LAYER_TEST_LAYERS
    )
    cast("dict[str, object]", config_mapping["text_config"]).update(extra_fields)
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(config_mapping, name="bad-layers")


def test_csa_compress_ratios_accepts_trailing_zeros() -> None:
    """Accept CSA compress_ratios lists padded with trailing zeros beyond num_layers."""
    trailing_config = _build_minimal_dense_hf_config(
        num_layers=CSA_HOST_LAYER_TEST_LAYERS
    )
    cast("dict[str, object]", trailing_config["text_config"]).update(
        {
            "kv_source_layer_ids": [0],
            "compress_ratios": [*([2] * CSA_HOST_LAYER_TEST_LAYERS), 0, 0],
        }
    )
    trailing_profile = models.parse_hf_config_profile(
        trailing_config, name="csa-trailing"
    )
    assert trailing_profile.sparse_attn is not None


NON_KV_DTYPE_SETTERS: dict[
    str, Callable[[models.ModelProfile, str], models.ModelProfile]
] = {
    "weight_dtype": lambda profile, dtype: replace(profile, weight_dtype=dtype),
    "expert_dtype": lambda profile, dtype: replace(profile, expert_dtype=dtype),
    "act_dtype": lambda profile, dtype: replace(profile, act_dtype=dtype),
    "expert_act_dtype": lambda profile, dtype: replace(profile, expert_act_dtype=dtype),
    "state_dtype": lambda profile, dtype: replace(profile, state_dtype=dtype),
}
NON_KV_DTYPE_FIELDS = tuple(NON_KV_DTYPE_SETTERS)


@pytest.mark.parametrize("kv_only_dtype", sorted(constants.KV_ONLY_DTYPES))
def test_kv_only_dtypes_allowed_on_kv_dtype(kv_only_dtype: str) -> None:
    """Allow KV-only dtypes when assigned to `ModelProfile.kv_dtype`."""
    base_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="kv-only-dtype-validation",
            num_layers=4,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
        )
    )
    allowed_profile = models.finalize_model_profile(
        replace(base_profile, kv_dtype=kv_only_dtype)
    )
    assert allowed_profile.kv_dtype == kv_only_dtype


@pytest.mark.parametrize(
    ("kv_only_dtype", "field_name"),
    [
        pytest.param(kv_only_dtype, field_name, id=f"{kv_only_dtype}-{field_name}")
        for kv_only_dtype in sorted(constants.KV_ONLY_DTYPES)
        for field_name in NON_KV_DTYPE_FIELDS
    ],
)
def test_kv_only_dtypes_rejected_for_non_kv_fields_naming_field(
    kv_only_dtype: str,
    field_name: str,
) -> None:
    """Verify KV-only dtypes fail validation on every non-KV field naming the field."""
    base_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="kv-only-dtype-validation",
            num_layers=4,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
        )
    )
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(field_name)):
        models.finalize_model_profile(
            NON_KV_DTYPE_SETTERS[field_name](base_profile, kv_only_dtype)
        )


@pytest.mark.parametrize(
    ("kv_only_dtype", "override_field"),
    [
        pytest.param(
            kv_only_dtype, override_field, id=f"{kv_only_dtype}-{override_field}"
        )
        for kv_only_dtype in sorted(constants.KV_ONLY_DTYPES)
        for override_field in ("act_dtype", "state_dtype")
    ],
)
def test_kv_only_dtypes_rejected_for_resolve_model_overrides(
    kv_only_dtype: str,
    override_field: str,
) -> None:
    """Verify KV-only dtypes fail resolve_model_profile non-KV override checks."""
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(override_field)):
        models.resolve_model_profile("qwen3.5-397b", **{override_field: kv_only_dtype})


@pytest.mark.parametrize(
    ("expected_field", "override_entry"),
    [
        pytest.param("sparse_attn", {"sparse_attn": "csa"}, id="sparse_attn-str"),
        pytest.param("kind", {"sparse_attn": {}}, id="sparse_attn-missing_kind"),
        pytest.param(
            "kv_owners",
            {"sparse_attn": {"kind": "csa", "kv_owners": "bad"}},
            id="kv_owners-str",
        ),
        pytest.param(
            "kv_owners",
            {"sparse_attn": {"kind": "csa", "kv_owners": ["bad"]}},
            id="kv_owners-elem_str",
        ),
        pytest.param(
            "layer",
            {"sparse_attn": {"kind": "csa", "kv_owners": [{}]}},
            id="kv_owners-missing_layer",
        ),
        pytest.param(
            "index_owners",
            {"sparse_attn": {"kind": "csa", "index_owners": 123}},
            id="index_owners-int",
        ),
        pytest.param(
            "index_owners",
            {"sparse_attn": {"kind": "csa", "index_owners": ["bad"]}},
            id="index_owners-elem_str",
        ),
        pytest.param(
            "hyper_connection",
            {"hyper_connection": "lowrank"},
            id="hyper_connection-str",
        ),
        pytest.param(
            "kind", {"hyper_connection": {}}, id="hyper_connection-missing_kind"
        ),
        pytest.param(
            "host_tables",
            {"host_tables": {"name": "ple"}},
            id="host_tables-dict",
        ),
        pytest.param(
            "host_tables", {"host_tables": ["ple"]}, id="host_tables-elem_str"
        ),
        pytest.param(
            "table_bytes_total",
            {"host_tables": [{"name": "ple"}]},
            id="host_tables-missing_bytes",
        ),
        pytest.param(
            "name",
            {"host_tables": [{"table_bytes_total": 1024}]},
            id="host_tables-missing_name",
        ),
        pytest.param(
            "host_tables[0].name",
            {"host_tables": [{"name": 123, "table_bytes_total": 1024}]},
            id="host_tables-non_str_name",
        ),
    ],
)
def test_preset_parsers_reject_wrong_containers_and_missing_keys(
    expected_field: str,
    override_entry: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify preset sub-parsers fail with MegakernelConfigError on bad containers."""
    base_preset_entry: dict[str, object] = {
        "num_layers": 4,
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_kv_heads": 4,
        "head_dim": 128,
        "dtype_basis": "config",
    }
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    payload = {
        "presets": {"bad-preset": {**base_preset_entry, **override_entry}},
        "aliases": {},
    }
    (tmp_path / "models.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(expected_field)):
        models.load_model_presets()


SPEC_NONNEG_TUPLE_BUILDERS: dict[str, Callable[[tuple[int, ...]], object]] = {
    "SparseCacheOwner.users": lambda val: specs.SparseCacheOwner(layer=0, users=val),
    "SparseAttnSpec.window_layers": lambda val: specs.SparseAttnSpec(
        kind="msa", window_layers=val
    ),
    "HostTableBreakSpec.layers": lambda val: specs.HostTableBreakSpec(
        name="ple", layers=val, table_bytes_total=0, h2d_bytes_per_token=0.0
    ),
}


@pytest.mark.parametrize(
    ("field_prefix", "bad_val", "message_suffix"),
    [
        pytest.param(
            field_prefix,
            bad_val,
            message_suffix,
            id=f"{field_prefix}-{val_label}",
        )
        for field_prefix in SPEC_NONNEG_TUPLE_BUILDERS
        for val_label, bad_val, message_suffix in (
            ("list", [0], r" must be a tuple of non-negative ints"),
            ("bool", (True,), r"\[0\] must be an integer"),
            ("float", (1.5,), r"\[0\] must be an integer"),
            ("neg", (-1,), r"\[0\] must be >= 0"),
        )
    ],
)
def test_spec_nonneg_int_tuple_fields_reject_non_tuples_bools_and_negatives(
    field_prefix: str,
    bad_val: object,
    message_suffix: str,
) -> None:
    """Verify spec layer-tuple fields reject non-tuples, non-ints, and negatives."""
    builder = SPEC_NONNEG_TUPLE_BUILDERS[field_prefix]
    with pytest.raises(
        errors.MegakernelConfigError,
        match=rf"{re.escape(field_prefix)}{message_suffix}",
    ):
        builder(cast("tuple[int, ...]", bad_val))


def test_ple_state_bytes_tracks_dilated_conv_window_and_ngram_context() -> None:
    """Verify PLE state bytes track dilated conv history and int32 token context."""
    num_layers = 8
    hidden_size = 2560
    ple_embed_dim = 2560
    ple_conv_kernel_size = 4
    streams_single = 1
    streams_four = 4
    ngram_size_low = 2
    ngram_size_high = 4
    default_ngram_size = 3
    int32_token_bytes = 4

    def _ple_config(
        *,
        ngram_size: int | None,
        hc_count: int | None,
        dtype: str,
    ) -> dict[str, object]:
        """Build a synthetic HF config with one PLE layer and configurable n-gram."""
        text_cfg: dict[str, object] = {
            "model_type": "qwen3_5_moe_text",
            "dtype": dtype,
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_size,
            "intermediate_size": 7680,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 248320,
            "ple_layer_ids": [2],
            "ple_embed_dim": ple_embed_dim,
            "ple_conv_kernel_size": ple_conv_kernel_size,
            "ngram_vocab_size_base": 0,
        }
        if ngram_size is not None:
            text_cfg["ngram_size"] = ngram_size
        if hc_count is not None:
            text_cfg["hc_count"] = hc_count
        return {"text_config": text_cfg}

    # 1 layer * ((4 - 1) * 2 * 2560 * 1 * 2 B + (2 - 1) * 4 B) = 30,724 B.
    expected_ngram2_bytes = (
        ple_conv_kernel_size - 1
    ) * ngram_size_low * hidden_size * streams_single * constants.BF16_BYTES + (
        ngram_size_low - 1
    ) * int32_token_bytes
    ngram2_profile = models.parse_hf_config_profile(
        _ple_config(ngram_size=ngram_size_low, hc_count=None, dtype="bfloat16"),
        name="ple-ngram2-one-stream",
    )
    assert (
        ngram2_profile.host_tables[0].state_bytes_per_request == expected_ngram2_bytes
    )

    # Scaling in ngram_size:
    # 1 layer * ((4 - 1) * 4 * 2560 * 1 * 2 B + (4 - 1) * 4 B) = 61,452 B.
    expected_ngram4_bytes = (
        ple_conv_kernel_size - 1
    ) * ngram_size_high * hidden_size * streams_single * constants.BF16_BYTES + (
        ngram_size_high - 1
    ) * int32_token_bytes
    ngram4_profile = models.parse_hf_config_profile(
        _ple_config(ngram_size=ngram_size_high, hc_count=None, dtype="bfloat16"),
        name="ple-ngram4-one-stream",
    )
    assert (
        ngram4_profile.host_tables[0].state_bytes_per_request == expected_ngram4_bytes
    )
    expected_ngram_delta = (ngram_size_high - ngram_size_low) * (
        (ple_conv_kernel_size - 1) * hidden_size * streams_single * constants.BF16_BYTES
        + int32_token_bytes
    )
    assert (
        ngram4_profile.host_tables[0].state_bytes_per_request
        - ngram2_profile.host_tables[0].state_bytes_per_request
        == expected_ngram_delta
    )

    # Omitted ngram_size defaults to 3 (Qwen4ExpTextConfig); 4 streams -> 184,328 B.
    expected_default_ngram3_bytes = (
        ple_conv_kernel_size - 1
    ) * default_ngram_size * hidden_size * streams_four * constants.BF16_BYTES + (
        default_ngram_size - 1
    ) * int32_token_bytes
    default_ngram_profile = models.parse_hf_config_profile(
        _ple_config(ngram_size=None, hc_count=streams_four, dtype="bfloat16"),
        name="ple-default-ngram3",
    )
    assert (
        default_ngram_profile.host_tables[0].state_bytes_per_request
        == expected_default_ngram3_bytes
    )

    # float32 model dtype doubles conv window; int32 context stays 4 B -> 61,444 B.
    expected_fp32_ngram2_bytes = (
        ple_conv_kernel_size - 1
    ) * ngram_size_low * hidden_size * streams_single * constants.FP32_BYTES + (
        ngram_size_low - 1
    ) * int32_token_bytes
    fp32_ngram2_profile = models.parse_hf_config_profile(
        _ple_config(ngram_size=ngram_size_low, hc_count=None, dtype="float32"),
        name="ple-fp32-ngram2",
    )
    assert (
        fp32_ngram2_profile.host_tables[0].state_bytes_per_request
        == expected_fp32_ngram2_bytes
    )


def test_disagg_handoff_uses_base_workload_kv_page_size() -> None:
    """Verify advise_regimes disagg handoff scales wire bytes with kv_page_size."""
    megabyte_divisor = 1_000_000.0
    round_decimals = 2
    small_page_size = constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[0]
    default_page_size = constants.TURBOQUANT_DEFAULT_PAGE_SIZE
    profile = replace(
        advisor.resolve_model_profile("qwen3.5-397b"),
        kv_dtype="turboquant_4bit_nc",
        sparse_attn=None,
    )
    assert profile.kv_lora_rank == 0
    assert not models.has_dsa_profile(profile)
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    small_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(kv_page_size=small_page_size)
        ),
    )
    default_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(kv_page_size=default_page_size)
        ),
    )
    assert small_sweep.disagg_handoff is not None
    assert default_sweep.disagg_handoff is not None
    # Packed TurboQuant 4-bit slot (head_dim=256): 320 B at page=16, 272 B at page=64.
    small_slot = 320.0
    default_slot = 272.0
    assert small_slot > default_slot
    base_factor = (
        profile.num_attention_layers
        * constants.DEFAULT_PREFILL_ISL
        * profile.num_kv_heads
        * profile.kv_compress_factor
    )
    expected_small_mb = round(
        base_factor * small_slot / megabyte_divisor, round_decimals
    )
    expected_default_mb = round(
        base_factor * default_slot / megabyte_divisor, round_decimals
    )
    assert default_sweep.disagg_handoff.kv_wire_mb == expected_default_mb
    assert small_sweep.disagg_handoff.kv_wire_mb == expected_small_mb
    assert (
        small_sweep.disagg_handoff.kv_wire_mb > default_sweep.disagg_handoff.kv_wire_mb
    )


def test_phase_map_uses_map_phase_for_effective_pcp() -> None:
    """Verify phase map scales prefill chunk by target phase effective PCP."""
    tp_ranks = 8
    pcp_ranks = 4
    first_token_tick = workbench.PHASE_PREFILL_TOKEN_GRID[0]
    first_context_tick = workbench.PHASE_CONTEXT_GRID[0]
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(tp=tp_ranks, pcp=pcp_ranks),
    )
    decode_ref = specs.WorkloadSpec(
        phase="decode", tp=tp_ranks, pcp=pcp_ranks, dp=1, ep=1
    )
    prefill_ref = replace(decode_ref, phase="prefill")
    map_from_decode_ref = workbench.build_phase_map_payload(
        profile,
        chip_spec,
        sweep,
        options=workbench.PhaseMapOptions(phase="prefill", base_workload=decode_ref),
    )
    map_from_prefill_ref = workbench.build_phase_map_payload(
        profile,
        chip_spec,
        sweep,
        options=workbench.PhaseMapOptions(phase="prefill", base_workload=prefill_ref),
    )
    scaled_report = advisor.advise(
        profile,
        replace(
            prefill_ref,
            batch=decode_ref.dp,
            isl=max(first_token_tick * pcp_ranks, first_context_tick),
            context=first_context_tick,
            chunk_size=first_token_tick * pcp_ranks,
        ),
        chip_spec,
    )
    unscaled_report = advisor.advise(
        profile,
        replace(
            prefill_ref,
            batch=decode_ref.dp,
            isl=max(first_token_tick, first_context_tick),
            context=first_context_tick,
            chunk_size=first_token_tick,
        ),
        chip_spec,
    )
    assert scaled_report.recommended_scope != unscaled_report.recommended_scope
    assert map_from_decode_ref["cells"] == map_from_prefill_ref["cells"]
    first_cell = cast("list[dict[str, object]]", map_from_decode_ref["cells"])[0]
    assert first_cell["recommended_scope"] == scaled_report.recommended_scope
    assert first_cell["verdict"] == scaled_report.verdict
    assert first_cell["core_support"] == scaled_report.core_support


def test_tailoring_guide_reports_reference_scope_core_support() -> None:
    """Verify tailoring_guide checks reference_scope.support instead of whole_step."""
    tp_ranks = 8
    tight_vmem_mib = 6.0
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    tight_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            tp=tp_ranks,
            base_workload=specs.WorkloadSpec(vmem_budget_mib=tight_vmem_mib),
        ),
    )
    default_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(tp=tp_ranks),
    )
    med_regime = next(
        entry for entry in tight_sweep.regimes if entry.label.startswith("Decode Med")
    )
    med_scopes = {str(scope["scope"]): scope for scope in med_regime.scopes}
    assert tight_sweep.vmem_reference_scope == "single_layer"
    assert med_scopes["whole_step"]["support"] == "within_core_limits"
    assert med_scopes["single_layer"]["support"] == "outside_core_limits"
    assert (
        "scope='single_layer' (currently outside_core_limits)"
        in (tight_sweep.tailoring_guide[0])
    )
    assert default_sweep.vmem_reference_scope == "whole_step"
    assert "scope='whole_step'" in default_sweep.tailoring_guide[0]
    assert "(currently outside_core_limits)" not in default_sweep.tailoring_guide[0]


def _build_tp_flip_profiles() -> tuple[models.ModelProfile, models.ModelProfile]:
    """Build host-table and 4-bit KV profiles whose HBM-min TP doubles on overrides."""
    large_table_bytes = 900_000_000_000
    tp_sharded_table = replace(
        build_engram_host_table(shard_axis="tp"),
        table_bytes_total=large_table_bytes,
    )
    table_profile = build_host_table_profile(
        "table-hbm-tp-doubling", ced_boundary=20, host_tables=(tp_sharded_table,)
    )
    kv_layers = 38
    kv_heads = 64
    head_dim = 128
    hidden_size = 2048
    intermediate_size = 4096
    kv_profile = replace(
        build_host_table_profile("turboquant-kv-tp-doubling"),
        num_layers=kv_layers,
        num_attention_layers=kv_layers,
        num_attention_heads=kv_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        kv_dtype="turboquant_4bit_nc",
    )
    return table_profile, kv_profile


def test_recommend_parallelism_plumbs_execution_table_overrides_and_kv_page_size() -> (
    None
):
    """Verify recommend_parallelism forwards execution, host-table HBM, and KV page."""
    tp_base = 8
    tp_doubled = 16
    small_page_size = constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[0]
    default_page_size = constants.TURBOQUANT_DEFAULT_PAGE_SIZE
    table_profile, kv_profile = _build_tp_flip_profiles()
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    usable_hbm_bytes = chip_spec.hbm_capacity_bytes * constants.HBM_UTILIZATION_CAP
    table_total_bytes = table_profile.host_tables[0].table_bytes_total
    assert (
        table_total_bytes / tp_base > usable_hbm_bytes > table_total_bytes / tp_doubled
    )

    baseline_table_rec = advisor.recommend_parallelism(table_profile, chip_spec)
    override_table_rec = advisor.recommend_parallelism(
        table_profile,
        chip_spec,
        options=advisor.ParallelismSearchOptions(
            execution="ced",
            host_table_hbm_overrides=(("engram_l1", True),),
        ),
    )
    assert baseline_table_rec.tp == tp_base
    assert override_table_rec.tp == tp_doubled
    assert override_table_rec.execution == "ced"
    assert override_table_rec.host_table_hbm_overrides == (("engram_l1", True),)

    high_kv_tokens = constants.RECOMMEND_HIGH_BATCH * constants.RECOMMEND_HIGH_CTX
    kv_heads_total = kv_profile.num_attention_layers * kv_profile.num_kv_heads
    # Packed TurboQuant 4-bit slot (head_dim=128): 144 B at page=64, 192 B at page=16.
    default_slot = 144.0
    small_slot = 192.0
    assert (
        high_kv_tokens * kv_heads_total * small_slot / tp_base
        > usable_hbm_bytes
        > high_kv_tokens * kv_heads_total * default_slot / tp_base
    )
    default_kv_rec = advisor.recommend_parallelism(
        kv_profile,
        chip_spec,
        options=advisor.ParallelismSearchOptions(kv_page_size=default_page_size),
    )
    small_page_kv_rec = advisor.recommend_parallelism(
        kv_profile,
        chip_spec,
        options=advisor.ParallelismSearchOptions(kv_page_size=small_page_size),
    )
    assert default_kv_rec.tp == tp_base
    assert small_page_kv_rec.tp == tp_doubled


def test_advise_regimes_and_cli_auto_tp_forward_execution_and_table_overrides(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify advise_regimes and CLI auto-TP pass execution, overrides, and page."""
    tp_base = 8
    tp_doubled = 16
    small_page_size = constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[0]
    table_profile, kv_profile = _build_tp_flip_profiles()
    chip_spec = advisor.resolve_chip_spec("tpu7x")

    table_override_sweep = advisor.advise_regimes(
        table_profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            deployment_preset=False,
            base_workload=specs.WorkloadSpec(
                execution="ced",
                host_table_hbm_overrides=(("engram_l1", True),),
            ),
        ),
    )
    assert table_override_sweep.parallelism.tp == tp_doubled
    assert table_override_sweep.parallelism.execution == "ced"
    assert table_override_sweep.parallelism.host_table_hbm_overrides == (
        ("engram_l1", True),
    )

    kv_sweep = advisor.advise_regimes(
        kv_profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            deployment_preset=False,
            base_workload=specs.WorkloadSpec(kv_page_size=small_page_size),
        ),
    )
    assert kv_sweep.parallelism.tp == tp_doubled

    qwen_preset_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        chip_spec,
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(execution="ced")
        ),
    )
    assert qwen_preset_sweep.parallelism.source == "deployment preset"
    assert qwen_preset_sweep.parallelism.execution == "ced"

    monkeypatch.setitem(models.MODEL_PRESETS, table_profile.name, table_profile)
    monkeypatch.setitem(
        models.REGISTERED_MODEL_ALIASES, table_profile.name, table_profile.name
    )
    assert (
        cli.main(
            [
                "--model",
                table_profile.name,
                "--phase",
                "decode",
                "--execution",
                "ced",
                "--host-table-hbm",
                "engram_l1=cpu",
                "--json",
            ]
        )
        == 0
    )
    cpu_payload = json.loads(capsys.readouterr().out)
    assert (
        cli.main(
            [
                "--model",
                table_profile.name,
                "--phase",
                "decode",
                "--execution",
                "ced",
                "--host-table-hbm",
                "engram_l1=hbm",
                "--json",
            ]
        )
        == 0
    )
    hbm_payload = json.loads(capsys.readouterr().out)
    assert cpu_payload["hbm_fits"] is True
    assert hbm_payload["hbm_fits"] is True
    expected_cpu_report = advisor.advise(
        table_profile,
        specs.WorkloadSpec(
            tp=tp_base,
            ep=1,
            dp=1,
            execution="ced",
            host_table_hbm_overrides=(("engram_l1", False),),
        ),
        chip_spec,
    )
    expected_hbm_report = advisor.advise(
        table_profile,
        specs.WorkloadSpec(
            tp=tp_doubled,
            ep=1,
            dp=1,
            execution="ced",
            host_table_hbm_overrides=(("engram_l1", True),),
        ),
        chip_spec,
    )
    assert cpu_payload["hbm_used_gb"] == expected_cpu_report.hbm_used_gb
    assert hbm_payload["hbm_used_gb"] == expected_hbm_report.hbm_used_gb
    assert float(cpu_payload["scopes"][0]["step_weight_gb"]) > float(
        hbm_payload["scopes"][0]["step_weight_gb"]
    )


@dataclasses.dataclass(frozen=True)
class ServeAdviseExpectation:
    """Expected behavior for one `POST /api/advise` HTTP request."""

    request: dict[str, object]
    expected_payload: object | None = None
    expected_hbm_fits: bool | None = None
    expected_hbm_used_gb: float | None = None
    expected_whole_feasible: bool | None = None
    expected_layer_group_ops: int | None = None


@dataclasses.dataclass(frozen=True)
class ServePhaseMapExpectation:
    """Expected behavior for one `POST /api/phase_map` HTTP request."""

    request: dict[str, object]
    expected_cells: object
    disallowed_cells: object | None = None
    cell_fit_check: tuple[int, int, bool] | None = None


@dataclasses.dataclass(frozen=True)
class ServeScenario:
    """End-to-end workbench server precedence and inheritance scenario."""

    profile: models.ModelProfile
    base_workload: specs.WorkloadSpec | None = None
    advise_checks: tuple[ServeAdviseExpectation, ...] = ()
    phase_map_checks: tuple[ServePhaseMapExpectation, ...] = ()
    hbm_lt_pairs: tuple[tuple[int, int], ...] = ()


def _build_serve_inherits_sweep_defaults_scenario(
    monkeypatch: pytest.MonkeyPatch,
) -> ServeScenario:
    """Build scenario verifying serve inherits sweep defaults without base_workload."""
    prefill_batch = 8
    prefill_isl = 4096
    ep_ranks = 8
    dp_ranks = 8
    expected_groups = 2
    engram_l1 = build_engram_host_table()
    profile = build_host_table_profile(
        "preset-server-defaults-test",
        ced_boundary=20,
        sparse_attn=specs.SparseAttnSpec(
            kind="csa", window_tokens=128, select_tokens=512
        ),
        host_tables=(engram_l1,),
    )
    shared_layout = advisor.ParallelLayout(
        tp=1,
        ep=ep_ranks,
        dp=dp_ranks,
        execution="ced",
        host_table_hbm_overrides=(("engram_l1", True),),
    )
    preset = models.DeploymentPreset(decode=shared_layout, prefill=shared_layout)
    monkeypatch.setitem(models.DEPLOYMENT_PRESETS, profile.name, preset)
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    seed = workbench.build_workbench_seed(profile, chip_spec, sweep)
    seed_phase_map = cast("dict[str, object]", seed["phase_map"])
    expected_prefill_map = workbench.build_phase_map_payload(
        profile,
        chip_spec,
        sweep,
        options=workbench.PhaseMapOptions(phase="prefill"),
    )
    expected_workload = specs.WorkloadSpec(
        phase="prefill",
        batch=prefill_batch,
        isl=prefill_isl,
        tp=1,
        dp=dp_ranks,
        ep=ep_ranks,
    ).with_layout(preset.decode)
    expected_payload = json_roundtrip(
        workbench.evaluate_workbench_payload(profile, expected_workload, chip_spec)
    )
    base_advise_req: dict[str, object] = {
        "phase": "prefill",
        "batch": prefill_batch,
        "isl": prefill_isl,
        "tp": 1,
        "dp": dp_ranks,
        "ep": ep_ranks,
    }
    return ServeScenario(
        profile=profile,
        advise_checks=(
            ServeAdviseExpectation(
                request=base_advise_req,
                expected_payload=expected_payload,
                expected_whole_feasible=False,
                expected_layer_group_ops=expected_groups,
            ),
            ServeAdviseExpectation(
                request={**base_advise_req, "execution": "full"},
                expected_whole_feasible=True,
            ),
            ServeAdviseExpectation(
                request={
                    **base_advise_req,
                    "execution": "full",
                    "host_table_hbm_overrides": {"engram_l1": False},
                },
            ),
        ),
        phase_map_checks=(
            ServePhaseMapExpectation(
                request={"phase": "decode", "tp": 1, "dp": dp_ranks, "ep": ep_ranks},
                expected_cells=json_roundtrip(seed_phase_map["cells"]),
            ),
            ServePhaseMapExpectation(
                request={"phase": "prefill", "tp": 1, "dp": dp_ranks, "ep": ep_ranks},
                expected_cells=json_roundtrip(expected_prefill_map["cells"]),
            ),
        ),
        hbm_lt_pairs=((2, 1),),
    )


def _build_serve_kv_page_size_scenario(
    _monkeypatch: pytest.MonkeyPatch,
) -> ServeScenario:
    """Build scenario verifying serve preserves base_workload.kv_page_size."""
    tp_ranks = 8
    batch_size = 512
    isl_tokens = 4096
    small_page_size = constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[0]
    default_page_size = constants.TURBOQUANT_DEFAULT_PAGE_SIZE
    _, kv_profile = _build_tp_flip_profiles()
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    base_req = specs.WorkloadSpec(
        phase="decode",
        batch=batch_size,
        isl=isl_tokens,
        context=isl_tokens,
        tp=tp_ranks,
        ep=1,
    )
    expected_small = workbench.evaluate_workbench_payload(
        kv_profile, replace(base_req, kv_page_size=small_page_size), chip_spec
    )
    expected_default = workbench.evaluate_workbench_payload(
        kv_profile, replace(base_req, kv_page_size=default_page_size), chip_spec
    )
    small_report = cast("dict[str, object]", expected_small["report"])
    default_report = cast("dict[str, object]", expected_default["report"])
    assert small_report["hbm_fits"] is False
    assert default_report["hbm_fits"] is True

    small_sweep = advisor.advise_regimes(
        kv_profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            tp=tp_ranks,
            base_workload=specs.WorkloadSpec(kv_page_size=small_page_size),
        ),
    )
    default_sweep = advisor.advise_regimes(
        kv_profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            tp=tp_ranks,
            base_workload=specs.WorkloadSpec(kv_page_size=default_page_size),
        ),
    )
    small_seed = workbench.build_workbench_seed(kv_profile, chip_spec, small_sweep)
    default_seed = workbench.build_workbench_seed(kv_profile, chip_spec, default_sweep)
    small_seed_cells = cast("dict[str, object]", small_seed["phase_map"])["cells"]
    default_seed_cells = cast("dict[str, object]", default_seed["phase_map"])["cells"]
    advise_req: dict[str, object] = {
        "phase": "decode",
        "batch": batch_size,
        "isl": isl_tokens,
        "context": isl_tokens,
        "tp": tp_ranks,
        "ep": 1,
    }
    return ServeScenario(
        profile=kv_profile,
        base_workload=specs.WorkloadSpec(kv_page_size=small_page_size),
        advise_checks=(
            ServeAdviseExpectation(
                request=advise_req,
                expected_hbm_fits=False,
                expected_hbm_used_gb=cast("float", small_report["hbm_used_gb"]),
            ),
            ServeAdviseExpectation(
                request={**advise_req, "kv_page_size": default_page_size},
                expected_hbm_fits=True,
                expected_hbm_used_gb=cast("float", default_report["hbm_used_gb"]),
            ),
        ),
        phase_map_checks=(
            ServePhaseMapExpectation(
                request={"phase": "decode", "tp": tp_ranks, "ep": 1},
                expected_cells=small_seed_cells,
                disallowed_cells=default_seed_cells,
                cell_fit_check=(isl_tokens, batch_size, False),
            ),
        ),
    )


def _build_serve_prefill_layout_defaults_scenario(
    monkeypatch: pytest.MonkeyPatch,
) -> ServeScenario:
    """Build scenario verifying prefill /api/advise uses prefill_parallelism."""
    engram_l1 = build_engram_host_table()
    profile = build_host_table_profile(
        "distinct-decode-prefill-preset",
        ced_boundary=20,
        sparse_attn=specs.SparseAttnSpec(
            kind="csa", window_tokens=128, select_tokens=512
        ),
        host_tables=(engram_l1,),
    )
    preset = models.DeploymentPreset(
        decode=advisor.ParallelLayout(
            tp=1,
            ep=8,
            dp=8,
            execution="ced",
            host_table_hbm_overrides=(("engram_l1", True),),
        ),
        prefill=advisor.ParallelLayout(
            tp=1,
            ep=8,
            dp=8,
            pcp=2,
            execution="full",
            host_table_hbm_overrides=(("engram_l1", False),),
        ),
    )
    monkeypatch.setitem(models.DEPLOYMENT_PRESETS, profile.name, preset)
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    seed = workbench.build_workbench_seed(
        profile, chip_spec, advisor.advise_regimes(profile, chip_spec)
    )
    regimes_list = cast("list[dict[str, object]]", seed["regimes"])
    evals_list = cast("list[dict[str, object]]", seed["regime_evals"])
    prefill_index = next(
        idx
        for idx, item in enumerate(regimes_list)
        if str(item["label"]).startswith("Long Prefill")
    )
    prefill_workload = cast(
        "dict[str, object]", regimes_list[prefill_index]["workload"]
    )
    return ServeScenario(
        profile=profile,
        advise_checks=(
            ServeAdviseExpectation(
                request={
                    "phase": "prefill",
                    "batch": prefill_workload["batch"],
                    "isl": prefill_workload["isl"],
                    "osl": prefill_workload["osl"],
                    "context": prefill_workload["context"],
                    "tp": preset.prefill.tp,
                    "ep": preset.prefill.ep,
                    "dp": preset.prefill.dp,
                    "pcp": preset.prefill.pcp,
                    "moe_mode": prefill_workload["moe_mode"],
                    "batch_explicit": True,
                    "moe_mode_explicit": True,
                },
                expected_payload=json_roundtrip(evals_list[prefill_index]),
            ),
        ),
    )


def _build_serve_three_layer_precedence_scenario(
    monkeypatch: pytest.MonkeyPatch,
) -> ServeScenario:
    """Build scenario verifying body > base_workload > preset and {} clear."""
    small_page_size = constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[0]
    table_a = build_engram_host_table(
        name="table_a", layers=(1,), table_bytes_total=2_000_000_000
    )
    table_b = build_engram_host_table(
        name="table_b", layers=(2,), table_bytes_total=4_000_000_000
    )
    table_c = build_engram_host_table(
        name="table_c", layers=(3,), table_bytes_total=8_000_000_000
    )
    profile = replace(
        build_host_table_profile(
            "three-layer-precedence-profile",
            ced_boundary=20,
            sparse_attn=specs.SparseAttnSpec(
                kind="csa", window_tokens=128, select_tokens=512
            ),
            host_tables=(table_a, table_b, table_c),
        ),
        kv_dtype="turboquant_4bit_nc",
    )
    shared_layout = advisor.ParallelLayout(
        tp=1,
        ep=8,
        dp=8,
        execution="ced",
        host_table_hbm_overrides=(("table_a", True), ("table_b", True)),
    )
    preset = models.DeploymentPreset(decode=shared_layout, prefill=shared_layout)
    monkeypatch.setitem(models.DEPLOYMENT_PRESETS, profile.name, preset)
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    base_workload = specs.WorkloadSpec(
        host_table_hbm_overrides=(("table_b", False), ("table_c", True)),
        kv_page_size=small_page_size,
    )
    request_base = specs.WorkloadSpec(
        phase="prefill",
        batch=8,
        isl=4096,
        tp=1,
        ep=8,
        dp=8,
        kv_page_size=small_page_size,
    )
    expected_three_layer = json_roundtrip(
        workbench.evaluate_workbench_payload(
            profile,
            replace(
                request_base,
                host_table_hbm_overrides=(("table_b", True), ("table_c", True)),
            ).with_layout(preset.prefill),
            chip_spec,
        )
    )
    expected_cleared = json_roundtrip(
        workbench.evaluate_workbench_payload(
            profile,
            replace(request_base, host_table_hbm_overrides=()).with_layout(
                preset.prefill
            ),
            chip_spec,
        )
    )
    base_body: dict[str, object] = {
        "phase": "prefill",
        "batch": 8,
        "isl": 4096,
        "tp": 1,
        "ep": 8,
        "dp": 8,
    }
    return ServeScenario(
        profile=profile,
        base_workload=base_workload,
        advise_checks=(
            ServeAdviseExpectation(
                request={**base_body, "host_table_hbm_overrides": {"table_b": True}},
                expected_payload=expected_three_layer,
            ),
            ServeAdviseExpectation(
                request={**base_body, "host_table_hbm_overrides": {}},
                expected_payload=expected_cleared,
            ),
        ),
        hbm_lt_pairs=((1, 0),),
    )


def _assert_serve_advise_expectation(
    host: str, port: int, expectation: ServeAdviseExpectation
) -> dict[str, object]:
    """Send `/api/advise` POST and verify payload, fit, and scope assertions."""
    body = post_json_ok(host, port, "/api/advise", expectation.request)
    if expectation.expected_payload is not None:
        assert body == expectation.expected_payload
    report_dict = cast("dict[str, object]", body["report"])
    if expectation.expected_hbm_fits is not None:
        assert report_dict["hbm_fits"] is expectation.expected_hbm_fits
    if expectation.expected_hbm_used_gb is not None:
        assert report_dict["hbm_used_gb"] == expectation.expected_hbm_used_gb
    scopes = {
        str(item["scope"]): item
        for item in cast("list[dict[str, object]]", report_dict["scopes"])
    }
    if expectation.expected_whole_feasible is not None:
        assert scopes["whole_step"]["feasible"] is expectation.expected_whole_feasible
    if expectation.expected_layer_group_ops is not None:
        assert (
            scopes["layer_group"]["ops_per_step"]
            == expectation.expected_layer_group_ops
        )
    return body


def _assert_serve_phase_map_expectation(
    host: str, port: int, expectation: ServePhaseMapExpectation
) -> None:
    """Send `/api/phase_map` POST and verify cell parity and fit invariants."""
    body = post_json_ok(host, port, "/api/phase_map", expectation.request)
    assert body["cells"] == expectation.expected_cells
    if expectation.disallowed_cells is not None:
        assert body["cells"] != expectation.disallowed_cells
    if expectation.cell_fit_check is not None:
        context_val, tokens_val, expected_fit = expectation.cell_fit_check
        target_cell = next(
            cell
            for cell in cast("list[dict[str, object]]", body["cells"])
            if cell["context"] == context_val and cell["tokens"] == tokens_val
        )
        assert target_cell["hbm_fits"] is expected_fit


SERVE_SCENARIO_BUILDERS: dict[str, Callable[[pytest.MonkeyPatch], ServeScenario]] = {
    "inherits_sweep_defaults_without_base_workload": (
        _build_serve_inherits_sweep_defaults_scenario
    ),
    "preserves_base_workload_kv_page_size": _build_serve_kv_page_size_scenario,
    "prefill_uses_prefill_layout_defaults": (
        _build_serve_prefill_layout_defaults_scenario
    ),
    "three_layer_precedence_and_empty_dict_clear": (
        _build_serve_three_layer_precedence_scenario
    ),
}


@pytest.mark.parametrize(
    "scenario_key",
    list(SERVE_SCENARIO_BUILDERS),
)
def test_serve_json_precedence_and_layout_inheritance(
    scenario_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify serve JSON/HTTP precedence, seed parity, and layout inheritance."""
    scenario = SERVE_SCENARIO_BUILDERS[scenario_key](monkeypatch)
    with running_workbench_server(
        scenario.profile, base_workload=scenario.base_workload
    ) as (host, port):
        advise_bodies = [
            _assert_serve_advise_expectation(host, port, expectation)
            for expectation in scenario.advise_checks
        ]
        for phase_map_check in scenario.phase_map_checks:
            _assert_serve_phase_map_expectation(host, port, phase_map_check)
        for lower_idx, higher_idx in scenario.hbm_lt_pairs:
            lower_report = cast("dict[str, object]", advise_bodies[lower_idx]["report"])
            higher_report = cast(
                "dict[str, object]", advise_bodies[higher_idx]["report"]
            )
            assert cast("float", lower_report["hbm_used_gb"]) < cast(
                "float", higher_report["hbm_used_gb"]
            )


@dataclasses.dataclass(frozen=True)
class DotPlotSweepCheck:
    """Expected legend and tooltip assertions for one rendered `AdvisorSweepReport`."""

    sweep: advisor.AdvisorSweepReport
    expected_ref_scope: str
    legend_counts: dict[str, int] = dataclasses.field(default_factory=dict)
    absent_substrings: tuple[str, ...] = ()
    row_tooltips: tuple[tuple[str, str, str | None], ...] = ()
    tooltip_counts: tuple[tuple[str, str, int], ...] = ()
    check_html_tooltips: bool = False


def _regime_scope_vmem_tokens(
    sweep: advisor.AdvisorSweepReport, label_prefix: str, scope_name: str
) -> tuple[str, int]:
    """Return `(regime.label, max_vmem_tokens)` for a regime prefix and scope."""
    regime_entry = next(
        entry for entry in sweep.regimes if entry.label.startswith(label_prefix)
    )
    scope_dict = next(
        scope for scope in regime_entry.scopes if scope["scope"] == scope_name
    )
    return regime_entry.label, int(str(scope_dict["max_vmem_tokens"]))


def _build_dot_plot_checks(case_key: str) -> tuple[DotPlotSweepCheck, ...]:
    """Build sweep-rendering checks for one parameterized dot-plot scenario."""
    tp_ranks = 8
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    if case_key == "reference_scope_legend_and_tooltips":
        layer_group_profile = build_host_table_profile(
            "layer-group-dot-plot-svg",
            host_tables=(build_engram_host_table(shard_axis="tp"),),
        )
        layer_group_sweep = advisor.advise_regimes(
            layer_group_profile,
            chip_spec,
            options=advisor.RegimeSweepOptions(tp=tp_ranks, dp=1),
        )
        whole_sweep = advisor.advise_regimes(
            "qwen3.5-397b", chip_spec, options=advisor.RegimeSweepOptions(tp=tp_ranks)
        )
        return (
            DotPlotSweepCheck(
                sweep=layer_group_sweep,
                expected_ref_scope="layer_group",
                legend_counts={"layer_group VMEM ceiling (this row&#x27;s layout)": 1},
                absent_substrings=("whole_step VMEM ceiling",),
                row_tooltips=(("Decode Med", "layer_group", None),),
                check_html_tooltips=True,
            ),
            DotPlotSweepCheck(
                sweep=whole_sweep,
                expected_ref_scope="whole_step",
                legend_counts={"whole_step VMEM ceiling (this row&#x27;s layout)": 1},
            ),
        )
    if case_key == "single_layer_omits_or_splits_multi_layer_legend":
        tight_sweep = advisor.advise_regimes(
            "qwen3.5-397b",
            chip_spec,
            options=advisor.RegimeSweepOptions(
                tp=tp_ranks, base_workload=specs.WorkloadSpec(vmem_budget_mib=6.0)
            ),
        )
        layer_group_profile = build_host_table_profile(
            "single-ref-with-layer-group-rows",
            host_tables=(build_engram_host_table(shard_axis="tp"),),
        )
        single_ref_sweep = replace(
            advisor.advise_regimes(
                layer_group_profile,
                chip_spec,
                options=advisor.RegimeSweepOptions(tp=tp_ranks, dp=1),
            ),
            vmem_reference_scope="single_layer",
        )
        return (
            DotPlotSweepCheck(
                sweep=tight_sweep,
                expected_ref_scope="single_layer",
                legend_counts={"single_layer VMEM ceiling (this row&#x27;s layout)": 1},
                absent_substrings=(
                    "whole_step VMEM ceiling",
                    "layer_group VMEM ceiling",
                ),
            ),
            DotPlotSweepCheck(
                sweep=single_ref_sweep,
                expected_ref_scope="single_layer",
                legend_counts={
                    "single_layer VMEM ceiling (this row&#x27;s layout)": 1,
                    "layer_group VMEM ceiling (this row&#x27;s layout)": 1,
                },
                row_tooltips=(("Decode Med", "layer_group", None),),
                tooltip_counts=(("Decode Med", "single_layer", 1),),
            ),
        )
    ced_profile = build_host_table_profile(
        "ced-dot-plot-mixed-scopes",
        ced_boundary=20,
        sparse_attn=specs.SparseAttnSpec(
            kind="csa", window_tokens=128, select_tokens=512
        ),
        host_tables=(build_engram_host_table(),),
    )
    ced_sweep = advisor.advise_regimes(
        ced_profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            tp=1,
            dp=8,
            ep=8,
            base_workload=specs.WorkloadSpec(
                execution="ced", host_table_hbm_overrides=(("engram_l1", True),)
            ),
        ),
    )
    return (
        DotPlotSweepCheck(
            sweep=ced_sweep,
            expected_ref_scope="whole_step",
            legend_counts={
                "whole_step / layer_group VMEM ceiling (this row&#x27;s layout)": 1
            },
            row_tooltips=(
                ("Decode Med", "whole_step", "layer_group"),
                ("Mixed Decode+Prefill", "layer_group", "whole_step"),
                ("Long Prefill", "layer_group", "whole_step"),
            ),
        ),
    )


def _assert_dot_plot_sweep(check: DotPlotSweepCheck) -> None:
    """Render SVG/HTML for `check.sweep` and assert legend and tooltip text."""
    assert check.sweep.vmem_reference_scope == check.expected_ref_scope
    svg = report.render_regime_dot_plot_svg(check.sweep)
    html = report.render_advisor_html(check.sweep) if check.check_html_tooltips else ""
    for legend_text, expected_count in check.legend_counts.items():
        assert svg.count(legend_text) == expected_count
    for absent_text in check.absent_substrings:
        assert absent_text not in svg
    for label_prefix, present_scope, absent_scope in check.row_tooltips:
        row_label, max_tokens = _regime_scope_vmem_tokens(
            check.sweep, label_prefix, present_scope
        )
        tooltip = (
            f"{row_label}: {present_scope} VMEM ceiling = {max_tokens:,} tokens/core"
        )
        assert tooltip in svg
        if check.check_html_tooltips:
            assert tooltip in html
        if absent_scope is not None:
            assert f"{row_label}: {absent_scope} VMEM ceiling" not in svg
    for label_prefix, scope_name, expected_count in check.tooltip_counts:
        row_label = next(
            entry.label
            for entry in check.sweep.regimes
            if entry.label.startswith(label_prefix)
        )
        assert svg.count(f"{row_label}: {scope_name} VMEM ceiling =") == expected_count


@pytest.mark.parametrize(
    "case_key",
    [
        "reference_scope_legend_and_tooltips",
        "single_layer_omits_or_splits_multi_layer_legend",
        "mixed_whole_step_and_layer_group_ced",
    ],
)
def test_dot_plot_legend_and_tooltips(case_key: str) -> None:
    """Verify SVG dot plot legend and tooltips across reference and mixed scopes."""
    for sweep_check in _build_dot_plot_checks(case_key):
        _assert_dot_plot_sweep(sweep_check)


def test_workload_spec_from_serialized_unsets_equal_and_keeps_overrides() -> None:
    """Verify serialized workload parsing unsets inherited fields and keeps diffs."""
    ced_hbm_layout = advisor.ParallelLayout(
        tp=1,
        ep=8,
        dp=8,
        execution="ced",
        host_table_hbm_overrides=(("engram_l1", True),),
    )
    full_cpu_layout = advisor.ParallelLayout(
        tp=1,
        ep=8,
        dp=8,
        execution="full",
        host_table_hbm_overrides=(("engram_l1", False),),
    )
    inherited_payload: dict[str, object] = {
        "phase": "decode",
        "execution": "ced",
        "layout_execution": "ced",
        "host_table_hbm_overrides": [["engram_l1", True]],
        "layout_host_table_hbm_overrides": [["engram_l1", True]],
    }
    inherited_spec = specs.workload_spec_from_serialized(inherited_payload)
    assert inherited_spec.execution is None
    assert inherited_spec.host_table_hbm_overrides is None
    relaid = inherited_spec.with_layout(full_cpu_layout)
    assert relaid.effective_execution == "full"
    assert relaid.effective_host_table_hbm_overrides == (("engram_l1", False),)

    cleared_payload: dict[str, object] = {
        "phase": "decode",
        "execution": "full",
        "layout_execution": "ced",
        "host_table_hbm_overrides": [],
        "layout_host_table_hbm_overrides": [["engram_l1", True]],
    }
    cleared_spec = specs.workload_spec_from_serialized(cleared_payload)
    assert cleared_spec.execution == "full"
    assert cleared_spec.host_table_hbm_overrides == ()
    relaid_cleared = cleared_spec.with_layout(ced_hbm_layout)
    assert relaid_cleared.effective_execution == "full"
    assert relaid_cleared.effective_host_table_hbm_overrides == ()

    override_payload: dict[str, object] = {
        "phase": "decode",
        "execution": "full",
        "layout_execution": "ced",
        "host_table_hbm_overrides": [["engram_l1", False]],
        "layout_host_table_hbm_overrides": [["engram_l1", True]],
    }
    override_spec = specs.workload_spec_from_serialized(override_payload)
    assert override_spec.host_table_hbm_overrides == (("engram_l1", False),)
    assert override_spec.with_layout(
        ced_hbm_layout
    ).effective_host_table_hbm_overrides == (("engram_l1", False),)


@pytest.mark.parametrize(
    ("bad_payload", "expected_pattern"),
    [
        pytest.param(
            {"execution": "bogus"},
            "Unsupported execution: 'bogus'",
            id="execution-bogus",
        ),
        pytest.param(
            {"kv_page_size": 0},
            r"WorkloadSpec\.kv_page_size must be >= 1, got 0",
            id="kv_page_size-zero",
        ),
        pytest.param(
            {"kv_page_size": -1},
            r"WorkloadSpec\.kv_page_size must be >= 1, got -1",
            id="kv_page_size-neg1",
        ),
        pytest.param(
            {"kv_page_size": True},
            "kv_page_size must be an integer, got bool",
            id="kv_page_size-bool",
        ),
    ],
)
def test_workload_spec_from_serialized_rejects_invalid_override_fields(
    bad_payload: dict[str, object],
    expected_pattern: str,
) -> None:
    """Verify serialized workload parsing rejects invalid execution or page size."""
    with pytest.raises(errors.MegakernelConfigError, match=expected_pattern):
        specs.workload_spec_from_serialized(bad_payload)


def test_render_advisor_html_rejects_malformed_serialized_execution() -> None:
    """Verify render_advisor_html fails closed on malformed serialized execution."""
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        chip_spec,
        options=advisor.RegimeSweepOptions(tp=8),
    )
    updated_regimes = []
    for entry in sweep.regimes:
        if entry.label.startswith("Decode Med"):
            workload_copy = dict(entry.workload)
            workload_copy["execution"] = "not_an_execution_mode"
            updated_regimes.append(replace(entry, workload=workload_copy))
        else:
            updated_regimes.append(entry)
    bad_sweep = replace(sweep, regimes=tuple(updated_regimes))
    with pytest.raises(errors.MegakernelConfigError, match="execution"):
        report.render_advisor_html(bad_sweep)


def _build_search_options_with_bad_field(
    field_name: str, bad_value: object
) -> regimes.ParallelismSearchOptions:
    """Construct `ParallelismSearchOptions` with one invalid field override."""
    if field_name == "execution":
        return regimes.ParallelismSearchOptions(
            execution=cast("constants.ExecutionMode", bad_value)
        )
    if field_name == "host_table_hbm_overrides":
        return regimes.ParallelismSearchOptions(
            host_table_hbm_overrides=cast("tuple[tuple[str, bool], ...]", bad_value)
        )
    return regimes.ParallelismSearchOptions(kv_page_size=cast("int", bad_value))


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        pytest.param("execution", "bogus", id="execution-bogus"),
        pytest.param("execution", 123, id="execution-int"),
        pytest.param(
            "host_table_hbm_overrides", [["engram_l1", True]], id="overrides-list"
        ),
        pytest.param(
            "host_table_hbm_overrides", (("engram_l1",),), id="overrides-short_pair"
        ),
        pytest.param(
            "host_table_hbm_overrides", (("", True),), id="overrides-empty_name"
        ),
        pytest.param(
            "host_table_hbm_overrides",
            (("engram_l1", "yes"),),
            id="overrides-non_bool",
        ),
        pytest.param("kv_page_size", 0, id="kv_page_size-zero"),
        pytest.param("kv_page_size", -1, id="kv_page_size-neg"),
        pytest.param("kv_page_size", True, id="kv_page_size-bool"),
        pytest.param("kv_page_size", 16.5, id="kv_page_size-float"),
    ],
)
def test_parallelism_search_options_rejects_invalid_override_fields(
    field_name: str,
    bad_value: object,
) -> None:
    """Verify ParallelismSearchOptions rejects invalid execution, tables, and page."""
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(field_name)):
        _build_search_options_with_bad_field(field_name, bad_value)


def test_cli_auto_parallelism_forwards_execution_for_prefill_ced_pcp_legality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CLI auto-TP forwards --execution to recommend_parallelism."""
    table_profile, _ = _build_tp_flip_profiles()
    monkeypatch.setitem(models.MODEL_PRESETS, table_profile.name, table_profile)
    monkeypatch.setitem(
        models.REGISTERED_MODEL_ALIASES, table_profile.name, table_profile.name
    )
    advise_calls: list[specs.WorkloadSpec] = []
    original_advise = cli.advise

    def _recording_advise(
        profile_arg: models.ModelProfile | str,
        workload_arg: specs.WorkloadSpec,
        chip_arg: advisor.ChipSpec | str = constants.DEFAULT_CHIP,
        plan_error: str = "",
        measurements: object = None,
    ) -> advisor.AdvisorReport:
        """Record calls to `cli.advise` before delegating."""
        advise_calls.append(workload_arg)
        return original_advise(
            profile_arg,
            workload_arg,
            chip_arg,
            plan_error=plan_error,
            measurements=cast("specs.MeasurementsData | None", measurements),
        )

    monkeypatch.setattr(cli, "advise", _recording_advise)
    with pytest.raises(
        errors.MegakernelConfigError, match="execution='ced' does not support pcp > 1"
    ):
        cli.main(
            [
                "--model",
                table_profile.name,
                "--phase",
                "prefill",
                "--pcp",
                "2",
                "--execution",
                "ced",
                "--json",
            ]
        )
    assert not advise_calls


def _build_scalar_int_hf_config(
    field_name: str, field_value: object
) -> dict[str, object]:
    """Build an HF config mapping exercising one scalar integer parser field."""
    config_mapping = _build_minimal_moe_hf_config()
    if field_name in ("expert_weight_block_k", "weight_block_k", "block_k"):
        config_mapping["quantization_config"] = {
            "quant_method": "fp8",
            field_name: field_value,
        }
        return config_mapping
    if field_name in ("text_weight_block_k", "text_expert_weight_block_k"):
        cast("dict[str, object]", config_mapping["text_config"])[
            field_name.removeprefix("text_")
        ] = field_value
        return config_mapping
    context_by_field: dict[str, dict[str, object]] = {
        "indexer_budget": {},
        "indexer_compress_ratio": {"indexer_budget": 128},
        "indexer_n_heads": {"indexer_budget": 128},
        "indexer_kv_heads": {"indexer_budget": 128},
        "indexer_head_dim": {"indexer_budget": 128},
        "index_head_dim": {"kv_source_layer_ids": [0]},
        "sliding_window": {"kv_source_layer_ids": [0]},
        "candidate_source_layer_id": {"kv_source_layer_ids": [0]},
        "candidate_topk_blocks": {"kv_source_layer_ids": [0]},
        "candidate_block_size": {"kv_source_layer_ids": [0]},
        "index_topk": {"kv_source_layer_ids": [0]},
        "index_n_heads": {"kv_source_layer_ids": [0]},
        "ple_embed_dim": {"ple_layer_ids": [1]},
        "ple_conv_kernel_size": {"ple_layer_ids": [1]},
        "ngram_size": {"ple_layer_ids": [1]},
        "ngram_vocab_size_base": {"ple_layer_ids": [1]},
        "heads_per_ngram": {"ple_layer_ids": [1], "ngram_vocab_size_base": 100},
        "make_ngram_vocab_size_divisible_by": {
            "ple_layer_ids": [1],
            "ngram_vocab_size_base": 100,
        },
        "hc_count": {"hc_lowrank": 64},
        "hc_lowrank": {"hc_count": 4},
        "hc_mult": {"hc_sinkhorn_iters": 10},
        "hc_sinkhorn_iters": {"hc_mult": 4},
        "engram_max_ngram_size": {
            "engram_layer_ids": [1],
            "engram_num_embeddings": [100],
        },
        "engram_n_heads": {"engram_layer_ids": [1], "engram_num_embeddings": [100]},
        "engram_head_dim": {"engram_layer_ids": [1], "engram_num_embeddings": [100]},
    }
    text_config = cast("dict[str, object]", config_mapping["text_config"])
    text_config.update(context_by_field[field_name])
    text_config[field_name] = field_value
    return config_mapping


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        *[
            pytest.param(field_name, bad_value, id=f"{field_name}-{bad_id}")
            for field_name in (
                "expert_weight_block_k",
                "weight_block_k",
                "block_k",
                "text_weight_block_k",
                "indexer_budget",
                "indexer_compress_ratio",
                "indexer_n_heads",
                "indexer_kv_heads",
                "indexer_head_dim",
                "index_head_dim",
                "sliding_window",
                "candidate_source_layer_id",
                "candidate_topk_blocks",
                "candidate_block_size",
                "index_topk",
                "index_n_heads",
                "ple_embed_dim",
                "ple_conv_kernel_size",
                "ngram_size",
                "ngram_vocab_size_base",
                "heads_per_ngram",
                "make_ngram_vocab_size_divisible_by",
                "hc_count",
                "hc_lowrank",
                "hc_mult",
                "hc_sinkhorn_iters",
                "engram_max_ngram_size",
                "engram_n_heads",
                "engram_head_dim",
            )
            for bad_id, bad_value in (("true", True), ("float", 1.5), ("neg1", -1))
        ],
        pytest.param("indexer_compress_ratio", 0, id="indexer_compress_ratio-zero"),
        pytest.param("indexer_n_heads", 0, id="indexer_n_heads-zero"),
        pytest.param("indexer_kv_heads", 0, id="indexer_kv_heads-zero"),
        pytest.param("indexer_head_dim", 0, id="indexer_head_dim-zero"),
        pytest.param("index_head_dim", 0, id="index_head_dim-zero"),
        pytest.param("ple_embed_dim", 0, id="ple_embed_dim-zero"),
        pytest.param("ple_conv_kernel_size", 0, id="ple_conv_kernel_size-zero"),
        pytest.param("ngram_size", 0, id="ngram_size-zero"),
        pytest.param("heads_per_ngram", 0, id="heads_per_ngram-zero"),
        pytest.param(
            "make_ngram_vocab_size_divisible_by",
            0,
            id="make_ngram_vocab_size_divisible_by-zero",
        ),
        pytest.param("hc_count", 0, id="hc_count-zero"),
        pytest.param("hc_mult", 0, id="hc_mult-zero"),
        pytest.param("engram_max_ngram_size", 0, id="engram_max_ngram_size-zero"),
        pytest.param("engram_max_ngram_size", 1, id="engram_max_ngram_size-one"),
        pytest.param("engram_n_heads", 0, id="engram_n_heads-zero"),
        pytest.param("engram_head_dim", 0, id="engram_head_dim-zero"),
        pytest.param(
            "text_expert_weight_block_k", True, id="text_expert_weight_block_k-true"
        ),
    ],
)
def test_new_hf_scalar_int_fields_reject_bools_floats_and_below_bound_values(
    field_name: str, invalid_value: object
) -> None:
    """Verify new HF scalar int fields reject bools, floats, and out-of-range ints."""
    config_mapping = _build_scalar_int_hf_config(field_name, invalid_value)
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match=re.escape(field_name.removeprefix("text_")),
    ):
        models.parse_hf_config_profile(config_mapping, name="bad-scalar-int")


def _assert_zero_scalar_profile(field_name: str, profile: models.ModelProfile) -> None:
    """Assert expected zero-preservation invariants for one HF scalar field."""
    if field_name in {
        "expert_weight_block_k",
        "weight_block_k",
        "block_k",
        "text_weight_block_k",
    }:
        expected_expert_block_k = 0 if field_name == "expert_weight_block_k" else None
        assert profile.expert_weight_block_k == expected_expert_block_k
        assert profile.weight_block_k == 0
    elif field_name == "indexer_budget":
        assert profile.sparse_attn is None
    elif field_name == "sliding_window":
        assert profile.sparse_attn is not None
        assert profile.sparse_attn.window_tokens == 0
        assert profile.sparse_attn.window_layers == ()
    elif field_name == "ngram_vocab_size_base":
        assert profile.host_tables
        assert profile.host_tables[0].table_bytes_total == 0
    elif field_name in {"hc_lowrank", "hc_sinkhorn_iters"}:
        assert profile.hyper_connection is None
    else:
        msg = f"Unexpected zero-allowed field: {field_name!r}"
        raise ValueError(msg)


@pytest.mark.parametrize(
    "field_name",
    [
        "expert_weight_block_k",
        "weight_block_k",
        "block_k",
        "text_weight_block_k",
        "indexer_budget",
        "sliding_window",
        "ngram_vocab_size_base",
        "hc_lowrank",
        "hc_sinkhorn_iters",
    ],
)
def test_new_hf_scalar_int_zero_allowed_fields_preserve_zero(
    field_name: str,
) -> None:
    """Verify explicit zero is accepted for zero-allowed HF scalar int fields."""
    profile = models.parse_hf_config_profile(
        _build_scalar_int_hf_config(field_name, 0),
        name=f"zero-{field_name}",
    )
    _assert_zero_scalar_profile(field_name, profile)


@pytest.mark.parametrize(
    ("extra_fields", "expected_select_tokens", "expected_scan_records"),
    [
        pytest.param(
            {"index_topk": 0, "index_n_heads": 0},
            0,
            32,
            id="index_zero",
        ),
        pytest.param(
            {"candidate_topk_blocks": 0},
            None,
            None,
            id="candidate_topk_zero",
        ),
        pytest.param(
            {"candidate_block_size": 0},
            None,
            None,
            id="candidate_block_size_zero",
        ),
    ],
)
def test_hf_csa_zero_index_and_candidate_bounds(
    extra_fields: dict[str, int],
    expected_select_tokens: int | None,
    expected_scan_records: int | None,
) -> None:
    """Verify zero CSA index and candidate fields preserve zero or disable scan cap."""
    config = _build_minimal_moe_hf_config()
    cast("dict[str, object]", config["text_config"]).update(
        {
            "kv_source_layer_ids": [0, 2],
            "index_source_layer_ids": [0, 2],
            "candidate_source_layer_id": 0,
            "candidate_topk_blocks": 4,
            "candidate_block_size": 8,
            **extra_fields,
        }
    )
    profile = models.parse_hf_config_profile(config, name="csa-zero-bounds")
    assert profile.sparse_attn is not None
    if expected_select_tokens is not None:
        assert profile.sparse_attn.select_tokens == expected_select_tokens
        assert profile.sparse_attn.index_heads == expected_select_tokens
    assert profile.sparse_attn.index_owners[0].max_scan_records is None
    assert profile.sparse_attn.index_owners[1].max_scan_records == expected_scan_records


def _write_single_preset_json(
    preset_dir: Path, entry_overrides: dict[str, object]
) -> None:
    """Write a minimal `models.json` fixture with one preset entry."""
    preset_entry: dict[str, object] = {
        "num_layers": 4,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "num_kv_heads": 2,
        "head_dim": 32,
        "dtype_basis": "config",
    }
    preset_entry.update(entry_overrides)
    payload = {
        "schema": 1,
        "presets": {"demo-model": preset_entry},
        "aliases": {},
    }
    (preset_dir / "models.json").write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize(
    ("expected_field", "apply_profile_override", "preset_overrides"),
    [
        pytest.param(
            "window_layers",
            lambda profile: replace(
                profile,
                sparse_attn=specs.SparseAttnSpec(kind="msa", window_layers=(4,)),
            ),
            {"sparse_attn": {"kind": "msa", "window_layers": [4]}},
            id="window_layers-oob",
        ),
        pytest.param(
            "window_layers",
            lambda profile: replace(
                profile,
                sparse_attn=specs.SparseAttnSpec(kind="msa", window_layers=(1, 1)),
            ),
            {"sparse_attn": {"kind": "msa", "window_layers": [1, 1]}},
            id="window_layers-duplicate",
        ),
        pytest.param(
            "kv_owners",
            lambda profile: replace(
                profile,
                sparse_attn=specs.SparseAttnSpec(
                    kind="csa",
                    kv_owners=(specs.SparseCacheOwner(layer=4, users=(0,)),),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "kv_owners": [{"layer": 4, "users": [0]}],
                }
            },
            id="kv_owners-layer_oob",
        ),
        pytest.param(
            "kv_owners",
            lambda profile: replace(
                profile,
                sparse_attn=specs.SparseAttnSpec(
                    kind="csa",
                    kv_owners=(
                        specs.SparseCacheOwner(layer=0, users=(0,)),
                        specs.SparseCacheOwner(layer=0, users=(1,)),
                    ),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "kv_owners": [
                        {"layer": 0, "users": [0]},
                        {"layer": 0, "users": [1]},
                    ],
                }
            },
            id="kv_owners-layer_duplicate",
        ),
        pytest.param(
            "kv_owners",
            lambda profile: replace(
                profile,
                sparse_attn=specs.SparseAttnSpec(
                    kind="csa",
                    kv_owners=(specs.SparseCacheOwner(layer=0, users=(4,)),),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "kv_owners": [{"layer": 0, "users": [4]}],
                }
            },
            id="kv_owners-user_oob",
        ),
        pytest.param(
            "kv_owners",
            lambda profile: replace(
                profile,
                sparse_attn=specs.SparseAttnSpec(
                    kind="csa",
                    kv_owners=(specs.SparseCacheOwner(layer=0, users=(1, 1)),),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "kv_owners": [{"layer": 0, "users": [1, 1]}],
                }
            },
            id="kv_owners-user_duplicate",
        ),
        pytest.param(
            "index_owners",
            lambda profile: replace(
                profile,
                sparse_attn=specs.SparseAttnSpec(
                    kind="csa",
                    index_owners=(specs.SparseCacheOwner(layer=4, users=(0,)),),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "index_owners": [{"layer": 4, "users": [0]}],
                }
            },
            id="index_owners-layer_oob",
        ),
        pytest.param(
            "index_owners",
            lambda profile: replace(
                profile,
                sparse_attn=specs.SparseAttnSpec(
                    kind="csa",
                    index_owners=(
                        specs.SparseCacheOwner(layer=0, users=(0,)),
                        specs.SparseCacheOwner(layer=0, users=(1,)),
                    ),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "index_owners": [
                        {"layer": 0, "users": [0]},
                        {"layer": 0, "users": [1]},
                    ],
                }
            },
            id="index_owners-layer_duplicate",
        ),
        pytest.param(
            "index_owners",
            lambda profile: replace(
                profile,
                sparse_attn=specs.SparseAttnSpec(
                    kind="csa",
                    index_owners=(specs.SparseCacheOwner(layer=0, users=(4,)),),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "index_owners": [{"layer": 0, "users": [4]}],
                }
            },
            id="index_owners-user_oob",
        ),
        pytest.param(
            "index_owners",
            lambda profile: replace(
                profile,
                sparse_attn=specs.SparseAttnSpec(
                    kind="csa",
                    index_owners=(specs.SparseCacheOwner(layer=0, users=(2, 2)),),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "index_owners": [{"layer": 0, "users": [2, 2]}],
                }
            },
            id="index_owners-user_duplicate",
        ),
        pytest.param(
            "host_tables",
            lambda profile: replace(
                profile,
                host_tables=(
                    specs.HostTableBreakSpec(
                        name="ple",
                        layers=(4,),
                        table_bytes_total=64,
                        h2d_bytes_per_token=16.0,
                    ),
                ),
            ),
            {
                "host_tables": [
                    {
                        "name": "ple",
                        "layers": [4],
                        "table_bytes_total": 64,
                        "h2d_bytes_per_token": 16.0,
                    }
                ]
            },
            id="host_tables-layer_oob",
        ),
        pytest.param(
            "host_tables",
            lambda profile: replace(
                profile,
                host_tables=(
                    specs.HostTableBreakSpec(
                        name="ple",
                        layers=(1, 1),
                        table_bytes_total=64,
                        h2d_bytes_per_token=16.0,
                    ),
                ),
            ),
            {
                "host_tables": [
                    {
                        "name": "ple",
                        "layers": [1, 1],
                        "table_bytes_total": 64,
                        "h2d_bytes_per_token": 16.0,
                    }
                ]
            },
            id="host_tables-layer_duplicate",
        ),
    ],
)
def test_finalize_and_preset_reject_out_of_bounds_and_duplicate_layer_refs(
    expected_field: str,
    apply_profile_override: Callable[[models.ModelProfile], models.ModelProfile],
    preset_overrides: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify finalize_model_profile and presets reject invalid layer IDs."""
    base_profile = models.parse_hf_config_profile(
        _build_minimal_dense_hf_config(num_layers=4), name="direct-layer-check"
    )
    bad_direct_profile = apply_profile_override(base_profile)
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(expected_field)):
        models.finalize_model_profile(bad_direct_profile)

    _write_single_preset_json(tmp_path, preset_overrides)
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(expected_field)):
        models.load_model_presets()


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        pytest.param("ngram_size", 0, id="ngram_zero"),
        pytest.param("ngram_size", -1, id="ngram_negative"),
        pytest.param("dtype", "bogus", id="dtype_bogus"),
        pytest.param("dtype", "int4", id="dtype_int4"),
    ],
)
def test_ple_state_bytes_rejects_invalid_ngram_and_dtype(
    field_name: str,
    bad_value: object,
) -> None:
    """Verify PLE state sizing rejects non-positive ngram_size and invalid dtype."""
    config = _build_minimal_dense_hf_config()
    text_section = cast("dict[str, object]", config["text_config"])
    text_section["ple_layer_ids"] = [1]
    text_section[field_name] = bad_value
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(config, name="bad-ple")


def test_ple_state_bytes_accepts_torch_prefix() -> None:
    """Verify PLE state sizing strips `torch.` prefix identically to bare dtype."""
    bare_dtype_config = _build_minimal_dense_hf_config()
    bare_text = cast("dict[str, object]", bare_dtype_config["text_config"])
    bare_text["ple_layer_ids"] = [1]
    bare_text["dtype"] = "bfloat16"
    bare_profile = models.parse_hf_config_profile(bare_dtype_config, name="ple-bf16")

    prefixed_dtype_config = _build_minimal_dense_hf_config()
    prefixed_text = cast("dict[str, object]", prefixed_dtype_config["text_config"])
    prefixed_text["ple_layer_ids"] = [1]
    prefixed_text["dtype"] = "torch.bfloat16"
    prefixed_profile = models.parse_hf_config_profile(
        prefixed_dtype_config, name="ple-torch-bf16"
    )
    assert prefixed_profile.host_tables
    assert bare_profile.host_tables
    assert (
        prefixed_profile.host_tables[0].state_bytes_per_request
        == bare_profile.host_tables[0].state_bytes_per_request
    )


def test_hf_o_lora_rank_and_o_groups_accept_valid_bounds() -> None:
    """Accept o_lora_rank=0 and o_groups=2 in HF config parsing."""
    valid_zero_config = _build_minimal_dense_hf_config()
    valid_text = cast("dict[str, object]", valid_zero_config["text_config"])
    valid_text["o_lora_rank"] = 0
    valid_text["o_groups"] = 2
    valid_profile = models.parse_hf_config_profile(
        valid_zero_config, name="valid-o-lora-zero"
    )
    assert valid_profile.o_lora_rank == 0
    expected_o_groups = 2
    assert valid_profile.o_groups == expected_o_groups


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        pytest.param("o_lora_rank", True, id="o_lora_rank-true"),
        pytest.param("o_lora_rank", False, id="o_lora_rank-false"),
        pytest.param("o_lora_rank", 1.5, id="o_lora_rank-float"),
        pytest.param("o_lora_rank", -1, id="o_lora_rank-neg"),
        pytest.param("o_groups", 0, id="o_groups-zero"),
        pytest.param("o_groups", True, id="o_groups-true"),
        pytest.param("o_groups", False, id="o_groups-false"),
        pytest.param("o_groups", 1.5, id="o_groups-float"),
        pytest.param("o_groups", -1, id="o_groups-neg"),
    ],
)
def test_hf_o_lora_rank_and_o_groups_validate_scalar_bounds(
    field_name: str,
    bad_value: object,
) -> None:
    """Reject bool, float, and out-of-range HF o_lora_rank and o_groups values."""
    bad_config = _build_minimal_dense_hf_config()
    bad_text = cast("dict[str, object]", bad_config["text_config"])
    bad_text[field_name] = bad_value
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(bad_config, name="bad-o-lora-groups")


def test_serve_phase_map_prefill_inherits_prefill_parallelism_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /api/phase_map inherits prefill_parallelism layout for prefill phase."""
    engram_table = specs.HostTableBreakSpec(
        name="engram_l1",
        layers=(1,),
        table_bytes_total=1024 * 1024**3,
        h2d_bytes_per_token=1024.0,
        hbm_resident=False,
        shard_axis="dp_local",
        dense_proj_params=0,
    )
    profile = build_host_table_profile(
        "serve-phase-map-prefill-layout",
        ced_boundary=20,
        sparse_attn=specs.SparseAttnSpec(
            kind="csa",
            window_tokens=128,
            window_bytes_per_token=2 * 4 * 128 * 2.0,
            window_layers=tuple(range(40)),
            select_tokens=512,
            index_heads=8,
            index_dim=128,
        ),
        host_tables=(engram_table,),
    )
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    base_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(tp=1, dp=8, ep=8),
    )
    decode_layout = replace(
        base_sweep.parallelism,
        execution="full",
        host_table_hbm_overrides=(),
    )
    prefill_layout = replace(
        base_sweep.parallelism,
        execution="ced",
        host_table_hbm_overrides=(("engram_l1", True),),
    )
    patched_sweep = replace(
        base_sweep,
        parallelism=decode_layout,
        prefill_parallelism=prefill_layout,
    )

    def _fixed_advise_regimes(
        *_args: object, **_kwargs: object
    ) -> advisor.AdvisorSweepReport:
        """Return sweep with distinct decode and prefill default layouts."""
        return patched_sweep

    monkeypatch.setattr(serve, "advise_regimes", _fixed_advise_regimes)
    base_workload = specs.WorkloadSpec(phase="prefill", tp=1, dp=8, ep=8)
    with running_workbench_server(profile, base_workload=base_workload) as (
        host,
        port,
    ):
        prefill_map = post_json_ok(
            host,
            port,
            "/api/phase_map",
            {"phase": "prefill", "tp": 1, "dp": 8, "ep": 8},
        )
        decode_map = post_json_ok(
            host,
            port,
            "/api/phase_map",
            {"phase": "decode", "tp": 1, "dp": 8, "ep": 8},
        )
    prefill_cells = cast("list[dict[str, object]]", prefill_map["cells"])
    decode_cells = cast("list[dict[str, object]]", decode_map["cells"])
    assert prefill_cells
    assert decode_cells
    assert all(cell["hbm_fits"] is False for cell in prefill_cells)
    assert all(cell["hbm_fits"] is True for cell in decode_cells)


def test_msa_homogeneous_owners_scale_with_index_kv_heads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MSA index owners scale HBM and wire bytes with index_kv_heads."""
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    num_layers = 16
    num_kv_heads = 4
    head_dim = 128
    index_dim = 256
    batch_size = 64
    tp_degree = 4
    ctx_low = 1024
    ctx_high = 65536
    delta_tokens = num_layers * batch_size * (ctx_high - ctx_low)
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)

    def _make_homogeneous_msa(index_kv_heads: int) -> models.ModelProfile:
        """Build finalized homogeneous MSA profile with `index_kv_heads`."""
        return models.finalize_model_profile(
            models.ModelProfile(
                name=f"msa-homo-idx-kvh-{index_kv_heads}",
                num_layers=num_layers,
                hidden_size=2048,
                num_attention_heads=16,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                intermediate_size=0,
                kv_dtype="fp8",
                sparse_attn=specs.SparseAttnSpec(
                    kind="msa",
                    window_tokens=0,
                    select_tokens=1024,
                    index_heads=8,
                    index_kv_heads=index_kv_heads,
                    index_dim=index_dim,
                ),
            )
        )

    profile_kvh1 = _make_homogeneous_msa(1)
    profile_kvh2 = _make_homogeneous_msa(2)
    assert profile_kvh1.sparse_attn is not None
    assert profile_kvh2.sparse_attn is not None
    _, idx_owners_kvh1 = vmem.synthesize_homogeneous_owners(
        profile_kvh1.sparse_attn, profile_kvh1, num_layers
    )
    _, idx_owners_kvh2 = vmem.synthesize_homogeneous_owners(
        profile_kvh2.sparse_attn, profile_kvh2, num_layers
    )
    assert idx_owners_kvh1[0].record_elems == index_dim
    assert idx_owners_kvh2[0].record_elems == 2 * index_dim

    low_workload = specs.WorkloadSpec(
        phase="decode", batch=batch_size, tp=tp_degree, context=ctx_low
    )
    delta_kvh1_gb = _measure_kv_context_delta_gb(
        profile_kvh1, low_workload, ctx_high, chip_spec
    )
    delta_kvh2_gb = _measure_kv_context_delta_gb(
        profile_kvh2, low_workload, ctx_high, chip_spec
    )
    expected_extra_index_gb = (delta_tokens * index_dim * 1.0) / BYTES_PER_GB
    assert (delta_kvh2_gb - delta_kvh1_gb) == pytest.approx(
        expected_extra_index_gb, abs=2.0 * gb_rounding_bound
    )

    high_workload = replace(low_workload, context=ctx_high)
    per_op_kvh1 = scope_map(
        advisor.advise(profile_kvh1, high_workload, chip_spec).scopes
    )["per_op"]
    per_op_kvh2 = scope_map(
        advisor.advise(profile_kvh2, high_workload, chip_spec).scopes
    )["per_op"]
    assert per_op_kvh2.hbm_us > per_op_kvh1.hbm_us

    unit_preset = models.DeploymentPreset(
        decode=models.ParallelLayout(tp=1, ep=1),
        prefill=models.ParallelLayout(tp=1, ep=1),
    )
    monkeypatch.setitem(regimes.DEPLOYMENT_PRESETS, profile_kvh1.name, unit_preset)
    monkeypatch.setitem(regimes.DEPLOYMENT_PRESETS, profile_kvh2.name, unit_preset)
    handoff_kvh1 = advisor.advise_regimes(profile_kvh1, chip_spec).disagg_handoff
    handoff_kvh2 = advisor.advise_regimes(profile_kvh2, chip_spec).disagg_handoff
    assert handoff_kvh1 is not None
    assert handoff_kvh2 is not None
    expected_wire_delta_mb = (
        num_layers * constants.DEFAULT_PREFILL_ISL * index_dim * 1.0
    ) / 1_000_000.0
    assert (handoff_kvh2.kv_wire_mb - handoff_kvh1.kv_wire_mb) == pytest.approx(
        expected_wire_delta_mb, abs=2.0 * ROUND_HALF_UNIT_HANDOFF_MB
    )


def test_hf_moe_layer_freq_accepts_booleans_and_rejects_malformed_entries() -> None:
    """Verify moe_layer_freq counts boolean entries and rejects malformed types."""
    valid_bool_config = _build_minimal_moe_hf_config(num_layers=4)
    cast("dict[str, object]", valid_bool_config["text_config"])["moe_layer_freq"] = [
        False,
        True,
        True,
        True,
    ]
    parsed_profile = models.parse_hf_config_profile(
        valid_bool_config, name="moe-bool-freq"
    )
    expected_moe_layers = 3
    assert parsed_profile.num_moe_layers == expected_moe_layers


@pytest.mark.parametrize(
    "bad_moe_freq",
    [
        pytest.param([0, "bad", 1, 1], id="str"),
        pytest.param([0, 1.5, 1, 1], id="float"),
        pytest.param([0, -1, 1, 1], id="neg1"),
        pytest.param([0, None, 1, 1], id="none"),
    ],
)
def test_hf_moe_layer_freq_rejects_malformed_entries(
    bad_moe_freq: list[object],
) -> None:
    """Reject non-bool, float, negative, and None entries in HF moe_layer_freq."""
    bad_config = _build_minimal_moe_hf_config(num_layers=4)
    cast("dict[str, object]", bad_config["text_config"])["moe_layer_freq"] = (
        bad_moe_freq
    )
    with pytest.raises(models.UnsupportedArchitectureError, match="moe_layer_freq"):
        models.parse_hf_config_profile(bad_config, name="bad-moe-freq")


@pytest.mark.parametrize(
    "bad_ced_boundary",
    [
        pytest.param("bad", id="str"),
        pytest.param(True, id="bool_true"),
        pytest.param(False, id="bool_false"),
        pytest.param(1.5, id="float"),
        pytest.param(-1, id="neg1"),
        pytest.param(4, id="oob"),
    ],
)
def test_hf_csa_ced_boundary_rejects_malformed_scalars_with_arch_error(
    bad_ced_boundary: object,
) -> None:
    """Reject invalid HF CSA ced_boundary values with UnsupportedArchitectureError."""
    config = _build_csa_hf_config(4, model_type="glm_moe_dsa")
    cast("dict[str, object]", config["text_config"])["ced_boundary"] = bad_ced_boundary
    with pytest.raises(models.UnsupportedArchitectureError, match="ced_boundary"):
        models.parse_hf_config_profile(config, name="bad-ced-boundary")


@pytest.mark.parametrize(
    ("apply_invalid_override", "finalize_match", "validate_match"),
    [
        pytest.param(
            lambda profile: replace(profile, dcp_span=cast("constants.DcpSpan", "bad")),
            "dcp_span",
            r"^Invalid parallelism, layers, or dtype$",
            id="dcp_span-bad",
        ),
        pytest.param(
            lambda profile: replace(profile, o_groups=0),
            "o_groups",
            r"^Dimensions and parallelism must be >= 1$",
            id="o_groups-zero",
        ),
        pytest.param(
            lambda profile: replace(profile, o_lora_rank=-1),
            "o_lora_rank",
            r"^Dimensions and parallelism must be >= 1$",
            id="o_lora_rank-neg1",
        ),
        pytest.param(
            lambda profile: replace(profile, expert_weight_block_k=-1),
            "expert_weight_block_k",
            r"^Dimensions and parallelism must be >= 1$",
            id="expert_weight_block_k-neg1",
        ),
        pytest.param(
            lambda profile: replace(profile, ced_boundary=-1),
            "ced_boundary",
            r"^Dimensions and parallelism must be >= 1$",
            id="ced_boundary-neg1",
        ),
        pytest.param(
            lambda profile: replace(profile, ced_boundary=profile.num_layers),
            "ced_boundary",
            r"^Invalid parallelism, layers, or dtype$",
            id="ced_boundary-oob",
        ),
    ],
)
def test_finalize_and_validate_reject_invalid_sparse_o_lora_and_ced_fields(
    apply_invalid_override: Callable[[models.ModelProfile], models.ModelProfile],
    finalize_match: str,
    validate_match: str,
) -> None:
    """Verify finalize_model_profile and validate_advise_inputs reject bad fields."""
    valid_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="direct-scalar-bounds",
            num_layers=8,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
        )
    )
    bad_profile = apply_invalid_override(valid_profile)
    workload = specs.WorkloadSpec(phase="decode", batch=8, tp=4, context=2048)
    with pytest.raises(errors.MegakernelConfigError, match=finalize_match):
        models.finalize_model_profile(bad_profile)
    with pytest.raises(errors.MegakernelConfigError, match=validate_match):
        vmem.validate_advise_inputs(bad_profile, workload)


def test_hf_engram_small_head_dim_rounds_up_scale_bytes() -> None:
    """Verify engram_head_dim < ENGRAM_SCALE_BLOCK_SIZE still reserves 1 scale byte."""
    config = _build_minimal_dense_hf_config(num_layers=4)
    text_section = cast("dict[str, object]", config["text_config"])
    num_embeddings = 1024
    small_engram_head_dim = 16
    text_section["engram_layer_ids"] = [1]
    text_section["engram_num_embeddings"] = [num_embeddings]
    text_section["engram_head_dim"] = small_engram_head_dim
    profile = models.parse_hf_config_profile(config, name="small-engram-hd")
    assert len(profile.host_tables) == 1
    expected_row_bytes = small_engram_head_dim + math.ceil(
        small_engram_head_dim / constants.ENGRAM_SCALE_BLOCK_SIZE
    )
    assert profile.host_tables[0].table_bytes_total == (
        num_embeddings * expected_row_bytes
    )
