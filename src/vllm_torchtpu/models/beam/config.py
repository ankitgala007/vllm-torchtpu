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
"""Config checks for the TPU Beam text model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu import envs
from vllm_torchtpu.models.config_checks import reject_common_unsupported

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class TPUBeamConfig(VerifyAndUpdateConfig):
    """Rejects the configurations the TPU Beam model does not support.

    Upstream Beam has no config hook; it rejects EPLB, sequence-parallel MoE
    and tied embeddings in BeamForCausalLM.__init__, and clears
    ``cache_config.sliding_window`` in BeamModel.__init__. Both run here, so the
    checks fail before the weights load and the model leaves the config alone.

    On TPU, sequence-parallel MoE is rejected by its flag (in
    reject_common_unsupported), so the DP + EP layouts upstream rejects run.
    """

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        reject_common_unsupported(vllm_config, "Beam")
        _check_features(vllm_config)
        _check_parallelism(vllm_config)
        _check_checkpoint(vllm_config)
        # Beam sets the window per layer from `layer_types` (None on the
        # full-attention layers); Attention.__init__ falls back to
        # `cache_config.sliding_window` for those and would give them a window.
        vllm_config.cache_config.sliding_window = None


def _check_features(vllm_config: VllmConfig) -> None:
    """Rejects engine features and TPU flags the model does not support."""
    # register() imports this module and must not import torch.
    import torch

    dtype = vllm_config.model_config.dtype
    if dtype != torch.bfloat16:
        # The TPU GateLinear's fp32-accurate router needs bf16 activations.
        raise NotImplementedError(
            f"Beam on TPU runs in bfloat16, got {dtype}; serve with --dtype bfloat16."
        )
    if vllm_config.lora_config is not None:
        raise NotImplementedError(
            "Beam on TPU does not support LoRA; run without --enable-lora."
        )
    # The plugin refuses this too, but only at KV-cache initialization after
    # the weights load, and not at all with --disable-hybrid-kv-cache-manager.
    if envs.VLLM_TPU_BLOCK_MAJOR_KV:
        raise NotImplementedError(
            "Beam on TPU does not support VLLM_TPU_BLOCK_MAJOR_KV=1 with its "
            "mix of sliding-window and full-attention KV caches; unset "
            "VLLM_TPU_BLOCK_MAJOR_KV."
        )
    # The runner refuses this too, but only after the weights load.
    if envs.TPU_GREEDY_TOP_TOKENS:
        raise NotImplementedError(
            "Beam on TPU does not support TPU_GREEDY_TOP_TOKENS=1: the runner "
            "refuses models with a TPU-specific compute_logits; unset "
            "TPU_GREEDY_TOP_TOKENS."
        )


def _check_parallelism(vllm_config: VllmConfig) -> None:
    """Rejects parallel layouts the model does not support."""
    parallel_config = vllm_config.parallel_config
    hf_config = vllm_config.model_config.hf_config
    if parallel_config.enable_eplb:
        # Expert parallelism is validated; expert rebalancing is not.
        raise NotImplementedError(
            "Beam on TPU has not been validated with EPLB; run without --enable-eplb."
        )
    # The merged QKV + output-gate projection shards whole KV heads (upstream's
    # separate projections for TP above the KV head count are not ported).
    # The query heads are a multiple of the KV heads, so they divide too.
    tp_size = parallel_config.tensor_parallel_size
    num_kv_heads = hf_config.num_key_value_heads
    if num_kv_heads % tp_size != 0:
        valid_tp_sizes = [
            n for n in range(1, num_kv_heads + 1) if num_kv_heads % n == 0
        ]
        raise NotImplementedError(
            "Beam on TPU requires tensor_parallel_size to divide "
            f"num_key_value_heads ({num_kv_heads}): use one of {valid_tp_sizes}, "
            f"got {tp_size}."
        )


def _check_checkpoint(vllm_config: VllmConfig) -> None:
    """Rejects checkpoint configs the model does not implement."""
    hf_config = vllm_config.model_config.hf_config
    if hf_config.hidden_act != "silu":
        raise NotImplementedError(
            "Beam on TPU supports only hidden_act='silu', got "
            f"{hf_config.hidden_act!r}; use a checkpoint with SiLU MLPs."
        )
    rope_type = (hf_config.rope_parameters or {}).get("rope_type", "default")
    if rope_type != "default":
        # BeamAttention sizes get_rope to max_model_len, which is exact only
        # for unscaled ("default") RoPE.
        raise NotImplementedError(
            "Beam on TPU supports only rope_type='default', got "
            f"{rope_type!r}; use a checkpoint with unscaled RoPE."
        )
    if hf_config.tie_word_embeddings:
        raise NotImplementedError(
            "Beam on TPU requires tie_word_embeddings=False; use a checkpoint "
            "with a separate lm_head."
        )
