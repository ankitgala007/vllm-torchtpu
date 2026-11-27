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
"""Capability-driven shared helpers for megakernel advisor test suites."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import http.client
import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, Unpack

from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import constants, models, serve, specs, verdict

if TYPE_CHECKING:
    from collections.abc import Iterator

DEFAULT_MAX_CORE_RANK = max(constants.CORE_LIMITS.verified_ranks)
DEFAULT_DECODE_REPLICA_BATCH = 16
DEFAULT_PREFILL_REPLICA_BATCH = 1
ADVISOR_DATA_DIR = Path(__file__).resolve().parent / "data" / "advisor"
HF_CONFIG_DIR = ADVISOR_DATA_DIR / "hf_configs"
UNBOUNDED_RATE = 1e30
BYTES_PER_GB = verdict.BYTES_PER_GB
# 2-decimal rounding of reported microsecond fields (`verdict.ROUND_US_DECIMALS`).
ROUND_HALF_UNIT_US = 0.5 * 10.0 ** (-verdict.ROUND_US_DECIMALS)
# 4-decimal rounding of `step_weight_gb` and `critical_weight_gb` in `roofline.py`.
ROUND_HALF_UNIT_WEIGHT_GB = 0.00005
# 3-decimal rounding of `ScopeEstimate.act_hbm_mb`.
ROUND_HALF_UNIT_ACT_MB = 0.0005
# 2-decimal rounding of `DisaggHandoffSpec.{kv,state}_wire_mb`.
ROUND_HALF_UNIT_HANDOFF_MB = 0.005
HTTP_STATUS_OK = 200
HTTP_STATUS_BAD_REQUEST = 400


def minimal_valid_core_layout(
    layout: advisor.ParallelLayout,
    *,
    max_rank: int = DEFAULT_MAX_CORE_RANK,
) -> advisor.ParallelLayout:
    """Return a valid core-sized layout preserving EP/DP coupling and modes.

    Returns:
        `ParallelLayout` clamped to `max_rank` with valid DP when `tp % ep != 0`.
    """
    tp_ranks = min(layout.tp, max_rank)
    ep_ranks = min(layout.ep, max_rank)
    dp_ranks = layout.dp if tp_ranks % max(1, ep_ranks) != 0 else 1
    return advisor.ParallelLayout(
        tp=tp_ranks,
        ep=ep_ranks,
        dp=dp_ranks,
        pp=1,
        dcp=1,
        pcp=1,
        execution=layout.execution,
        host_table_hbm_overrides=layout.host_table_hbm_overrides,
    )


class PresetWorkloadOverrides(TypedDict, total=False):
    """Optional keyword overrides accepted by `build_preset_workload`."""

    per_replica_batch: int | None
    use_decode_layout: bool
    batch: int | None
    isl: int | None
    osl: int | None
    context: int | None
    spec_tokens: int | None
    chunk_size: int | None
    pp: int | None
    pcp: int | None
    layer_groups: tuple[int, ...] | None


def build_preset_workload(
    model_slug: str,
    phase: advisor.Phase,
    **overrides: Unpack[PresetWorkloadOverrides],
) -> advisor.WorkloadSpec:
    """Build a DP-aligned WorkloadSpec projected from a shipped deployment preset.

    Returns:
        Configured `WorkloadSpec` instance with layout and explicit overrides applied
        verbatim.
    """
    unknown_keys = set(overrides) - set(PresetWorkloadOverrides.__annotations__)
    if unknown_keys:
        msg = f"Unexpected workload overrides: {sorted(unknown_keys)}"
        raise TypeError(msg)
    per_replica_batch = overrides.get("per_replica_batch")
    use_decode_layout = overrides.get("use_decode_layout", False)
    batch = overrides.get("batch")
    isl = overrides.get("isl")
    osl = overrides.get("osl")
    context = overrides.get("context")
    spec_tokens = overrides.get("spec_tokens")
    chunk_size = overrides.get("chunk_size")
    pp_override = overrides.get("pp")
    pcp = overrides.get("pcp")
    layer_groups = overrides.get("layer_groups")
    if batch is not None and per_replica_batch is not None:
        msg = "Pass at most one of batch and per_replica_batch"
        raise ValueError(msg)
    preset = advisor.DEPLOYMENT_PRESETS[model_slug]
    layout = (
        preset.decode
        if use_decode_layout or phase in ("decode", "verify")
        else preset.prefill
    )
    replica_batch = (
        per_replica_batch
        if per_replica_batch is not None
        else (
            DEFAULT_PREFILL_REPLICA_BATCH
            if phase == "prefill"
            else DEFAULT_DECODE_REPLICA_BATCH
        )
    )
    resolved_batch = (
        specs.align_batch_to_dp(batch, layout.dp)
        if batch is not None
        else replica_batch * layout.dp
    )
    default_spec_tokens = (
        (
            layout.spec_tokens
            or preset.decode.spec_tokens
            or constants.DEFAULT_SPEC_TOKENS
        )
        if phase in ("verify", "mixed")
        else 0
    )
    base = advisor.WorkloadSpec(
        phase=phase,
        batch=resolved_batch,
        spec_tokens=default_spec_tokens,
    ).with_layout(layout)
    return dataclasses.replace(
        base,
        isl=base.isl if isl is None else isl,
        osl=base.osl if osl is None else osl,
        context=base.context if context is None else context,
        spec_tokens=base.spec_tokens if spec_tokens is None else spec_tokens,
        chunk_size=base.chunk_size if chunk_size is None else chunk_size,
        pp=base.pp if pp_override is None else pp_override,
        pcp=base.pcp if pcp is None else pcp,
        layer_groups=base.layer_groups if layer_groups is None else layer_groups,
    )


def scope_by_name(
    report_or_scopes: advisor.AdvisorReport | tuple[advisor.ScopeEstimate, ...],
    scope_name: str,
) -> advisor.ScopeEstimate:
    """Return the ScopeEstimate matching scope_name from a report or scope tuple."""
    scopes = (
        report_or_scopes.scopes
        if isinstance(report_or_scopes, advisor.AdvisorReport)
        else report_or_scopes
    )
    return next(estimate for estimate in scopes if estimate.scope == scope_name)


def scope_map(
    report_or_scopes: advisor.AdvisorReport | tuple[advisor.ScopeEstimate, ...],
) -> dict[str, advisor.ScopeEstimate]:
    """Index ScopeEstimate records by scope name from a report or scope tuple."""
    scopes = (
        report_or_scopes.scopes
        if isinstance(report_or_scopes, advisor.AdvisorReport)
        else report_or_scopes
    )
    return {estimate.scope: estimate for estimate in scopes}


def post_json(
    host: str,
    port: int,
    path: str,
    payload: dict[str, object],
    *,
    timeout_s: float = 30.0,
) -> tuple[int, dict[str, object]]:
    """Send a JSON HTTP POST request and return status code and decoded JSON body."""
    body = json.dumps(payload).encode("utf-8")
    connection = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        connection.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read().decode("utf-8"))
    finally:
        connection.close()


def post_json_ok(
    host: str,
    port: int,
    path: str,
    payload: dict[str, object],
    *,
    timeout_s: float = 30.0,
) -> dict[str, object]:
    """Send a JSON HTTP POST request, assert HTTP 200 OK, and return the body."""
    status, body = post_json(host, port, path, payload, timeout_s=timeout_s)
    assert status == HTTP_STATUS_OK, f"{path} returned {status}: {body}"
    return body


@contextlib.contextmanager
def running_workbench_server(
    model: models.ModelProfile | str,
    *,
    chip: str = "tpu7x",
    base_workload: specs.WorkloadSpec | None = None,
) -> Iterator[tuple[str, int]]:
    """Start an ephemeral workbench server on a daemon thread and stop on exit."""
    server = serve.create_workbench_server(
        model=model,
        chip=chip,
        port=0,
        base_workload=base_workload,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield str(server.server_address[0]), server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def json_roundtrip(payload: object) -> object:
    """Serialize and parse `payload` through JSON to match HTTP wire types."""
    return json.loads(json.dumps(payload))


def load_all_hf_snapshots() -> dict[str, dict[str, object]]:
    """Load all checked-in HuggingFace config snapshots keyed by file stem."""
    return {
        snapshot_path.stem: json.loads(snapshot_path.read_text(encoding="utf-8"))
        for snapshot_path in sorted(HF_CONFIG_DIR.glob("*.json"))
    }


def load_preset_hf_snapshots() -> dict[str, dict[str, object]]:
    """Load checked-in HuggingFace config snapshots for shipped presets only."""
    return {
        slug: payload
        for slug, payload in load_all_hf_snapshots().items()
        if slug in models.MODEL_PRESETS
    }


def load_hf_snapshot(slug: str) -> dict[str, object]:
    """Load one checked-in HuggingFace config snapshot payload by model slug."""
    snapshot_payload = json.loads(
        (HF_CONFIG_DIR / f"{slug}.json").read_text(encoding="utf-8")
    )
    if not isinstance(snapshot_payload, dict):
        error_message = f"Expected dict snapshot payload for {slug!r}"
        raise TypeError(error_message)
    return snapshot_payload


def load_hf_snapshot_config(slug: str) -> dict[str, object]:
    """Return a deep copy of the HuggingFace config mapping for one model slug."""
    snapshot_payload = load_hf_snapshot(slug)
    config_mapping = snapshot_payload["config"]
    if not isinstance(config_mapping, dict):
        error_message = f"Expected dict config in snapshot {slug!r}"
        raise TypeError(error_message)
    return copy.deepcopy(config_mapping)


def build_csa_shared_owner_profile() -> tuple[
    models.ModelProfile, specs.SparseAttnSpec
]:
    """Build a synthetic 40-layer CSA profile sharing KV and index cache owners."""
    candidate_source_layer = 20
    num_layers = 40
    kv_owners_rate2 = tuple(
        specs.SparseCacheOwner(
            layer=layer_idx,
            record_tokens=2.0,
            record_elems=512,
            elem_bytes=1.0,
            record_overhead_bytes=4.0,
            replication="per_rank",
            users=tuple(range(layer_idx, layer_idx + 6)),
        )
        for layer_idx in (2, 8, 14)
    )
    kv_owners_rate1 = (
        specs.SparseCacheOwner(
            layer=candidate_source_layer,
            record_tokens=1.0,
            record_elems=512,
            elem_bytes=1.0,
            record_overhead_bytes=4.0,
            replication="per_rank",
            users=tuple(range(candidate_source_layer, num_layers)),
        ),
    )
    index_owners_rate2 = tuple(
        specs.SparseCacheOwner(
            layer=layer_idx,
            record_tokens=2.0,
            record_elems=128,
            elem_bytes=1.0,
            record_overhead_bytes=4.0,
            replication="per_rank",
            users=tuple(range(layer_idx, layer_idx + 6)),
        )
        for layer_idx in (2, 8, 14)
    )
    index_owners_rate1 = tuple(
        specs.SparseCacheOwner(
            layer=layer_idx,
            record_tokens=1.0,
            record_elems=128,
            elem_bytes=1.0,
            record_overhead_bytes=4.0,
            replication="per_rank",
            users=tuple(range(layer_idx, min(num_layers, layer_idx + 4))),
            max_scan_records=16384 if layer_idx > candidate_source_layer else None,
        )
        for layer_idx in (20, 24, 28, 32, 36)
    )
    csa_spec = specs.SparseAttnSpec(
        kind="csa",
        window_tokens=128,
        window_bytes_per_token=1024.0,
        window_layers=tuple(range(num_layers)),
        select_tokens=512,
        index_heads=32,
        index_kv_heads=1,
        index_dim=128,
        kv_owners=(*kv_owners_rate2, *kv_owners_rate1),
        index_owners=(*index_owners_rate2, *index_owners_rate1),
        shared_kv_mqa=True,
        kv_owner_ring_bytes_per_req=12288,
    )
    csa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="synthetic-csa",
            num_layers=num_layers,
            hidden_size=5120,
            num_attention_heads=64,
            num_kv_heads=1,
            head_dim=512,
            q_lora_rank=1280,
            o_lora_rank=1024,
            o_groups=8,
            index_topk=512,
            index_n_heads=32,
            index_head_dim=128,
            sparse_attn=csa_spec,
        )
    )
    return csa_profile, csa_spec


def build_saturation_test_profiles() -> tuple[tuple[models.ModelProfile, int], ...]:
    """Build (profile, saturation_context_cap) fixtures for SWA, QSA, and MSA."""
    csa_profile, csa_spec = build_csa_shared_owner_profile()
    swa_only_profile = models.finalize_model_profile(
        dataclasses.replace(
            csa_profile,
            sparse_attn=dataclasses.replace(
                csa_spec, select_tokens=0, kv_owners=(), index_owners=()
            ),
        )
    )
    qsa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="synthetic-qsa",
            num_layers=12,
            hidden_size=2560,
            num_attention_heads=24,
            num_kv_heads=2,
            head_dim=256,
            sparse_attn=specs.SparseAttnSpec(
                kind="qsa",
                window_tokens=0,
                select_tokens=2051,
                index_heads=4,
                index_kv_heads=1,
                index_dim=128,
                index_compress_ratio=4,
            ),
        )
    )
    msa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="synthetic-msa",
            num_layers=12,
            hidden_size=4096,
            num_attention_heads=32,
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
            ),
        )
    )
    return (swa_only_profile, 128), (qsa_profile, 2051), (msa_profile, 2176)


def build_engram_host_table(
    *,
    name: str = "engram_l1",
    layers: tuple[int, ...] = (1,),
    table_bytes_total: int = 101_377_628_352,
    shard_axis: constants.HostTableShardAxis = "dp_local",
) -> specs.HostTableBreakSpec:
    """Build an offloaded Engram HostTableBreakSpec fixture."""
    return specs.HostTableBreakSpec(
        name=name,
        layers=layers,
        table_bytes_total=table_bytes_total,
        h2d_bytes_per_token=6336.0,
        hbm_resident=False,
        shard_axis=shard_axis,
    )


def build_host_table_profile(
    name: str,
    *,
    num_layers: int = 40,
    ced_boundary: int = 0,
    sparse_attn: specs.SparseAttnSpec | None = None,
    host_tables: tuple[specs.HostTableBreakSpec, ...] = (),
) -> models.ModelProfile:
    """Build a finalized profile with shared geometry and optional host tables."""
    return models.finalize_model_profile(
        models.ModelProfile(
            name=name,
            num_layers=num_layers,
            hidden_size=4096,
            num_attention_heads=32,
            num_kv_heads=8,
            head_dim=128,
            ced_boundary=ced_boundary,
            sparse_attn=sparse_attn,
            host_tables=host_tables,
        )
    )
