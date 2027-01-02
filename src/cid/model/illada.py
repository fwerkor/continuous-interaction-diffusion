from __future__ import annotations

from dataclasses import dataclass
from types import MethodType

import torch
from torch import nn

from cid.defaults import DEFAULT_ALLOCATION_THRESHOLD, DEFAULT_MAX_ALLOCATIONS_PER_STEP
from cid.grounding import AnchorKind, LinkRelation, ObjectKind
from cid.lifecycle import MODELED_LIFECYCLES
from cid.model.ar import (
    AR_CID_MODEL_TYPES,
    bidirectional_ar_hidden_states,
    prepare_ar_backbone_for_cid,
)
from cid.model.components import CIDExternalFusion, CIDOutputHeads
from cid.model.identity_path import IdentityPreservingPath
from cid.model.native_joint import NativeJointPath
from cid.model.tensors import CIDTensorBatch, CIDTensorOutput, live_slot_occupancy

ILLADA_8B_BASE = "GSAI-ML/iLLaDA-8B-Base"
ILLADA_8B_BASE_REVISION = "a1b5b5f8a31a3854a46205ee584178c04b45ec9a"
ILLADA_MASK_TOKEN_ID = 5
ILLADA_EOS_TOKEN_ID = 2
LLADA_MOE_7B_A1B_BASE = "inclusionAI/LLaDA-MoE-7B-A1B-Base"
LLADA_MOE_7B_A1B_BASE_REVISION = "daccaf1ccbf263a427bc9ac2a23b0b004fb275bf"
LLADA_MOE_MASK_TOKEN_ID = 156895
LLADA_MOE_EOS_TOKEN_ID = 156892
DEFAULT_DISPLAY_CANVAS_TOKENS = 64
DEFAULT_MAX_DISPLAY_TOKENS = 1536


def _chunked_illada_mlp_forward(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    chunk_size = int(module._cid_mlp_chunk_size)
    dropout = getattr(module, "dropout", None)

    def run_chunk(chunk: torch.Tensor) -> torch.Tensor:
        output = module.down_proj(module.act_fn(module.gate_proj(chunk)) * module.up_proj(chunk))
        return dropout(output) if dropout is not None else output

    min_tokens = int(getattr(module, "_cid_mlp_chunk_min_tokens", 0))
    if x.ndim != 3 or x.shape[1] <= max(chunk_size, min_tokens):
        return run_chunk(x)
    outputs = []
    for start in range(0, x.shape[1], chunk_size):
        chunk = x[:, start : start + chunk_size]
        outputs.append(run_chunk(chunk))
    return torch.cat(outputs, dim=1)


def _chunked_lfm2_mlp_forward(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    chunk_size = int(module._cid_mlp_chunk_size)

    def run_chunk(chunk: torch.Tensor) -> torch.Tensor:
        return module.w2(torch.nn.functional.silu(module.w1(chunk)) * module.w3(chunk))

    min_tokens = int(getattr(module, "_cid_mlp_chunk_min_tokens", 0))
    if x.ndim != 3 or x.shape[1] <= max(chunk_size, min_tokens):
        return run_chunk(x)
    outputs = []
    for start in range(0, x.shape[1], chunk_size):
        outputs.append(run_chunk(x[:, start : start + chunk_size]))
    return torch.cat(outputs, dim=1)


def _chunked_illada_rms_norm_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    # Modern PyTorch dispatches rms_norm to a fused backend that avoids the large
    # FP32 intermediate which originally forced token chunking.  Keep the legacy
    # chunked implementation only for older supported Torch builds.
    rms_norm = getattr(torch.nn.functional, "rms_norm", None)
    if rms_norm is not None:
        normalized = rms_norm(
            hidden_states.to(torch.float32),
            (hidden_states.shape[-1],),
            None,
            module.variance_epsilon,
        ).to(hidden_states.dtype)
        return module.weight * normalized

    chunk_size = int(module._cid_norm_chunk_size)
    if hidden_states.ndim != 3 or hidden_states.shape[1] <= chunk_size:
        input_dtype = hidden_states.dtype
        values = hidden_states.to(torch.float32)
        variance = values.pow(2).mean(-1, keepdim=True)
        values = values * torch.rsqrt(variance + module.variance_epsilon)
        return module.weight * values.to(input_dtype)
    outputs = []
    for start in range(0, hidden_states.shape[1], chunk_size):
        chunk = hidden_states[:, start : start + chunk_size]
        input_dtype = chunk.dtype
        values = chunk.to(torch.float32)
        variance = values.pow(2).mean(-1, keepdim=True)
        values = values * torch.rsqrt(variance + module.variance_epsilon)
        outputs.append(module.weight * values.to(input_dtype))
    return torch.cat(outputs, dim=1)


def _rotate_half(hidden_states: torch.Tensor) -> torch.Tensor:
    half = hidden_states.shape[-1] // 2
    return torch.cat((-hidden_states[..., half:], hidden_states[..., :half]), dim=-1)


def _apply_rotary(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (
        query_states * cos + _rotate_half(query_states) * sin,
        key_states * cos + _rotate_half(key_states) * sin,
    )


def _repeat_kv(hidden_states: torch.Tensor, groups: int) -> torch.Tensor:
    if groups == 1:
        return hidden_states
    batch, kv_heads, sequence, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, kv_heads, groups, sequence, head_dim)
        .reshape(batch, kv_heads * groups, sequence, head_dim)
    )


def _llada_moe_sdpa_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    past_key_value: object | None = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: torch.Tensor | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **_: object,
) -> tuple[torch.Tensor, None, object | None]:
    """SDPA attention that restores CID key masks dropped by upstream LLaDA-MoE."""
    del position_ids, cache_position
    if output_attentions:
        raise RuntimeError("CID LLaDA-MoE attention does not expose attention weights")
    if use_cache or past_key_value is not None:
        raise RuntimeError("CID diffusion attention does not support KV caching")
    if position_embeddings is None:
        raise RuntimeError("LLaDA-MoE decoder must provide rotary position embeddings")

    batch_size, sequence_length, _ = hidden_states.shape
    query_states = module.q_proj(hidden_states)
    key_states = module.k_proj(hidden_states)
    if hasattr(module, "q_norm"):
        query_states = module.q_norm(query_states.reshape(-1, module.head_dim)).reshape(
            batch_size, sequence_length, -1
        )
        key_states = module.k_norm(key_states.reshape(-1, module.head_dim)).reshape(
            batch_size, sequence_length, -1
        )
    value_states = module.v_proj(hidden_states)

    clip_qkv = getattr(module.config, "clip_qkv", None)
    if clip_qkv is not None:
        query_states = query_states.clamp(min=-clip_qkv, max=clip_qkv)
        key_states = key_states.clamp(min=-clip_qkv, max=clip_qkv)
        value_states = value_states.clamp(min=-clip_qkv, max=clip_qkv)

    query_states = query_states.view(
        batch_size, sequence_length, module.num_heads, module.head_dim
    ).transpose(1, 2)
    key_states = key_states.view(
        batch_size, sequence_length, module.num_key_value_heads, module.head_dim
    ).transpose(1, 2)
    value_states = value_states.view(
        batch_size, sequence_length, module.num_key_value_heads, module.head_dim
    ).transpose(1, 2)
    query_states, key_states = _apply_rotary(
        query_states, key_states, *position_embeddings
    )
    key_states = _repeat_kv(key_states, module.num_key_value_groups)
    value_states = _repeat_kv(value_states, module.num_key_value_groups)

    key_mask = getattr(module, "_cid_key_padding_mask", attention_mask)
    sdpa_mask = None
    if key_mask is not None:
        if key_mask.ndim == 2:
            sdpa_mask = key_mask[:, None, None, : key_states.shape[-2]].bool()
        elif key_mask.ndim == 4:
            sdpa_mask = key_mask[..., : key_states.shape[-2]]
        else:
            raise ValueError("CID LLaDA-MoE attention mask must be rank 2 or rank 4")
        # Ascend FlashAttentionScore does not support an implicit broadcast over
        # the query axis ([B, 1, 1, K]).  PyTorch SDPA does, so materialize
        # the equivalent [B, 1, Q, K] mask only for NPU dispatch.
        if hidden_states.device.type == "npu" and sdpa_mask.shape[-2] == 1:
            sdpa_mask = sdpa_mask.expand(-1, -1, query_states.shape[-2], -1).contiguous()
        if hidden_states.device.type == "cuda":
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

    dropout_p = module.attention_dropout if module.training else 0.0
    query_chunk_size = int(getattr(module, "_cid_query_chunk_size", 0))
    if query_chunk_size > 0 and query_states.shape[-2] > query_chunk_size:
        if dropout_p != 0.0:
            raise RuntimeError("exact LLaDA-MoE attention query chunking requires zero dropout")
        attention_chunks = []
        for start in range(0, query_states.shape[-2], query_chunk_size):
            end = min(start + query_chunk_size, query_states.shape[-2])
            chunk_mask = sdpa_mask
            if (
                sdpa_mask is not None
                and sdpa_mask.ndim == 4
                and sdpa_mask.shape[-2] != 1
            ):
                chunk_mask = sdpa_mask[..., start:end, :]
            attention_chunks.append(
                torch.nn.functional.scaled_dot_product_attention(
                    query_states[..., start:end, :],
                    key_states,
                    value_states,
                    attn_mask=chunk_mask,
                    dropout_p=0.0,
                    is_causal=False,
                )
            )
        attention_output = torch.cat(attention_chunks, dim=-2)
    else:
        attention_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=sdpa_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
    attention_output = attention_output.transpose(1, 2).contiguous().view(
        batch_size, sequence_length, module.hidden_size
    )
    return module.o_proj(attention_output), None, past_key_value


def _install_llada_moe_attention_mask_support(backbone: nn.Module) -> tuple[nn.Module, ...]:
    decoder = backbone.get_decoder()
    layers = getattr(decoder, "layers", None)
    if layers is None or not layers:
        raise RuntimeError("LLaDA-MoE decoder does not expose layers")
    attention_modules = []
    for layer in layers:
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            raise RuntimeError("LLaDA-MoE decoder layer does not expose self attention")
        required = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "num_heads",
            "num_key_value_heads",
            "num_key_value_groups",
            "head_dim",
            "hidden_size",
        )
        if any(not hasattr(attention, name) for name in required):
            raise RuntimeError("unsupported LLaDA-MoE attention implementation")
        attention.forward = MethodType(_llada_moe_sdpa_forward, attention)
        attention_modules.append(attention)
    return tuple(attention_modules)


def _llada_moe_routing(
    module: nn.Module,
    hidden_states: torch.Tensor,
) -> tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    flat_hidden = hidden_states.reshape(-1, hidden_dim)
    router_logits = module.gate(flat_hidden)
    routing_weights = torch.softmax(router_logits, dim=1, dtype=torch.float32)
    if module.expert_bias is not None:
        routing_weights = routing_weights + module.expert_bias
    routing_weights, selected_experts = torch.topk(
        routing_weights, module.top_k, dim=-1
    )
    if module.norm_topk_prob:
        routing_weights = routing_weights / routing_weights.sum(
            dim=-1, keepdim=True
        )
    routing_weights = routing_weights.to(flat_hidden.dtype)
    return (
        batch_size,
        sequence_length,
        hidden_dim,
        flat_hidden,
        routing_weights,
        selected_experts,
    )


def _grouped_llada_moe_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Evaluate frozen LLaDA-MoE experts with three grouped GEMMs per layer."""
    (
        batch_size,
        sequence_length,
        hidden_dim,
        flat_hidden,
        routing_weights,
        selected_experts,
    ) = _llada_moe_routing(module, hidden_states)

    token_count = flat_hidden.shape[0]
    token_indices = (
        torch.arange(token_count, device=flat_hidden.device)[:, None]
        .expand(-1, module.top_k)
        .reshape(-1)
    )
    flat_experts = selected_experts.reshape(-1)
    order = torch.argsort(flat_experts, stable=True)
    sorted_tokens = token_indices[order]
    sorted_weights = routing_weights.reshape(-1)[order]
    expert_counts = torch.bincount(
        flat_experts, minlength=module.num_experts
    )
    offsets = expert_counts.cumsum(dim=0, dtype=torch.int32)

    # ``_grouped_mm`` does not participate in autocast.  Stage A keeps CID
    # projections in FP32 while the frozen MoE expert weights remain BF16, so
    # mirror the dtype conversion that nn.Linear/matmul receives under the
    # surrounding autocast context before entering the grouped kernel.
    routed = flat_hidden[sorted_tokens].to(dtype=module._cid_gate_weights.dtype)
    gate = torch._grouped_mm(routed, module._cid_gate_weights, offsets)
    up = torch._grouped_mm(routed, module._cid_up_weights, offsets)
    routed = module._cid_act_fn(gate) * up
    routed = torch._grouped_mm(routed, module._cid_down_weights, offsets)
    routed = routed * sorted_weights[:, None]

    output = torch.zeros_like(flat_hidden)
    output.index_add_(0, sorted_tokens, routed)
    return output.reshape(batch_size, sequence_length, hidden_dim)


def _packed_llada_moe_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Evaluate packed frozen experts when PyTorch has no grouped GEMM kernel."""
    (
        batch_size,
        sequence_length,
        hidden_dim,
        flat_hidden,
        routing_weights,
        selected_experts,
    ) = _llada_moe_routing(module, hidden_states)

    output = torch.zeros_like(flat_hidden)
    expert_mask = torch.nn.functional.one_hot(
        selected_experts,
        num_classes=module.num_experts,
    ).permute(2, 1, 0)
    for expert_idx in range(module.num_experts):
        route_idx, token_idx = torch.where(expert_mask[expert_idx])
        current = flat_hidden[None, token_idx].reshape(-1, hidden_dim)
        gate = current @ module._cid_gate_weights[expert_idx]
        up = current @ module._cid_up_weights[expert_idx]
        current = module._cid_act_fn(gate) * up
        current = current @ module._cid_down_weights[expert_idx]
        current = current * routing_weights[token_idx, route_idx, None]
        output.index_add_(0, token_idx, current.to(flat_hidden.dtype))
    return output.reshape(batch_size, sequence_length, hidden_dim)


class _FrozenNPUGroupedMatmul(torch.autograd.Function):
    """Autograd wrapper for torch_npu grouped matmul with frozen weights.

    torch_npu 2.1 exposes ``npu_grouped_matmul`` without an autograd kernel. Stage A
    freezes the MoE experts, so its backward only needs the input gradient. Reusing
    the same grouped kernel with transposed expert weights keeps the optimized path
    differentiable without changing the Stage A objective.
    """

    @staticmethod
    def forward(
        ctx: object,
        inputs: torch.Tensor,
        weights: torch.Tensor,
        group_list: tuple[int, ...],
    ) -> torch.Tensor:
        import torch_npu

        ctx.save_for_backward(weights)
        ctx.group_list = group_list
        ctx.input_dtype = inputs.dtype
        compute_inputs = inputs.to(dtype=weights.dtype)
        return torch_npu.npu_grouped_matmul(
            [compute_inputs],
            list(weights.unbind(0)),
            group_list=list(group_list),
            split_item=3,
        )[0]

    @staticmethod
    def backward(
        ctx: object,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None]:
        import torch_npu

        (weights,) = ctx.saved_tensors
        grad_inputs = torch_npu.npu_grouped_matmul(
            [grad_output.to(dtype=weights.dtype).contiguous()],
            list(weights.transpose(1, 2).unbind(0)),
            group_list=list(ctx.group_list),
            split_item=3,
        )[0]
        return grad_inputs.to(dtype=ctx.input_dtype), None, None


def _npu_grouped_llada_moe_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Evaluate frozen LLaDA-MoE experts with Ascend grouped matmul."""
    (
        batch_size,
        sequence_length,
        hidden_dim,
        flat_hidden,
        routing_weights,
        selected_experts,
    ) = _llada_moe_routing(module, hidden_states)

    token_count = flat_hidden.shape[0]
    token_indices = (
        torch.arange(token_count, device=flat_hidden.device)[:, None]
        .expand(-1, module.top_k)
        .reshape(-1)
    )
    flat_experts = selected_experts.reshape(-1)
    order = torch.argsort(flat_experts)
    sorted_tokens = token_indices[order]
    sorted_weights = routing_weights.reshape(-1)[order]
    expert_counts = torch.bincount(flat_experts, minlength=module.num_experts)
    # torch_npu 2.1 accepts group_list only as a host IntArray. This introduces one
    # synchronization per MoE layer, replacing 64 expert Python loops and thousands
    # of tiny GEMM launches in the upstream implementation.
    group_list = tuple(
        int(value)
        for value in expert_counts.cumsum(dim=0, dtype=torch.int32).cpu().tolist()
    )

    routed = flat_hidden[sorted_tokens]
    gate = _FrozenNPUGroupedMatmul.apply(routed, module._cid_gate_weights, group_list)
    up = _FrozenNPUGroupedMatmul.apply(routed, module._cid_up_weights, group_list)
    routed = module._cid_act_fn(gate) * up
    routed = _FrozenNPUGroupedMatmul.apply(routed, module._cid_down_weights, group_list)
    routed = routed * sorted_weights[:, None]

    output = torch.zeros_like(flat_hidden)
    output.index_add_(0, sorted_tokens, routed)
    return output.reshape(batch_size, sequence_length, hidden_dim)


def _chunked_frozen_llada_moe_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Evaluate packed frozen MoE experts in exact token chunks when requested."""
    implementations = {
        "torch-grouped": _grouped_llada_moe_forward,
        "torch": _packed_llada_moe_forward,
        "npu": _npu_grouped_llada_moe_forward,
    }
    backend = module._cid_moe_backend
    implementation = implementations[backend]
    chunk_size = int(getattr(module, "_cid_moe_chunk_size", 0))
    min_tokens = int(getattr(module, "_cid_mlp_chunk_min_tokens", 0))
    if (
        hidden_states.ndim != 3
        or chunk_size <= 0
        or hidden_states.shape[1] <= max(chunk_size, min_tokens)
    ):
        return implementation(module, hidden_states)
    return torch.cat(
        [
            implementation(module, hidden_states[:, start : start + chunk_size])
            for start in range(0, hidden_states.shape[1], chunk_size)
        ],
        dim=1,
    )


def _pack_frozen_llada_moe_layer(
    module: nn.Module,
    *,
    backend: str,
) -> None:
    experts = tuple(module.experts)
    if not experts:
        raise RuntimeError("LLaDA-MoE layer does not expose experts")
    if any(parameter.requires_grad for expert in experts for parameter in expert.parameters()):
        raise RuntimeError("grouped LLaDA-MoE packing requires frozen expert weights")
    required = ("gate_proj", "up_proj", "down_proj", "act_fn")
    if any(any(not hasattr(expert, name) for name in required) for expert in experts):
        raise RuntimeError("unsupported LLaDA-MoE expert implementation")

    module.register_buffer(
        "_cid_gate_weights",
        torch.stack([expert.gate_proj.weight.detach().T for expert in experts])
        .contiguous(),
        persistent=False,
    )
    module.register_buffer(
        "_cid_up_weights",
        torch.stack([expert.up_proj.weight.detach().T for expert in experts])
        .contiguous(),
        persistent=False,
    )
    module.register_buffer(
        "_cid_down_weights",
        torch.stack([expert.down_proj.weight.detach().T for expert in experts])
        .contiguous(),
        persistent=False,
    )
    module._cid_act_fn = experts[0].act_fn
    module.experts = nn.ModuleList()
    if backend not in {"torch-grouped", "torch", "npu"}:
        raise ValueError(f"unsupported grouped MoE backend: {backend}")
    module._cid_moe_backend = backend
    module.forward = MethodType(_chunked_frozen_llada_moe_forward, module)


def _pack_trainable_llada_moe_layer(module: nn.Module) -> None:
    """Pack trainable LLaDA-MoE expert weights for grouped GEMM execution.

    Stage B needs gradients for the expert matrices, so unlike the Stage A
    packing path these tensors remain registered ``nn.Parameter`` objects.
    The parameterization changes from 64 independent Linear weights to three
    dense expert stacks while preserving the exact values, parameter count,
    routing function, and gradients. FSDP can then shard/gather the three
    packed parameters as part of the surrounding decoder layer.
    """

    experts = tuple(module.experts)
    if not experts:
        raise RuntimeError("LLaDA-MoE layer does not expose experts")
    if any(not parameter.requires_grad for expert in experts for parameter in expert.parameters()):
        raise RuntimeError("trainable grouped LLaDA-MoE packing requires trainable expert weights")
    required = ("gate_proj", "up_proj", "down_proj", "act_fn")
    if any(any(not hasattr(expert, name) for name in required) for expert in experts):
        raise RuntimeError("unsupported LLaDA-MoE expert implementation")

    gate_weights = nn.Parameter(
        torch.stack([expert.gate_proj.weight.detach().T for expert in experts]).contiguous()
    )
    up_weights = nn.Parameter(
        torch.stack([expert.up_proj.weight.detach().T for expert in experts]).contiguous()
    )
    down_weights = nn.Parameter(
        torch.stack([expert.down_proj.weight.detach().T for expert in experts]).contiguous()
    )
    module.experts = nn.ModuleList()
    module.register_parameter("_cid_gate_weights", gate_weights)
    module.register_parameter("_cid_up_weights", up_weights)
    module.register_parameter("_cid_down_weights", down_weights)
    module._cid_act_fn = experts[0].act_fn
    module.forward = MethodType(_grouped_llada_moe_forward, module)


def _moe_load_balancing_loss(
    router_logits: tuple[torch.Tensor, ...] | None,
    *,
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Compute LLaDA-MoE router balancing without micro-batch packing drift.

    CID calls the hidden decoder directly so it can inject TCT embeddings, bypassing
    ``LLaDAMoEModelLM.forward()`` where upstream normally adds router supervision.
    With a CID attention mask we evaluate the same load/probability product per valid
    example and then average examples. This keeps the auxiliary gradient invariant to
    how examples are packed into micro-batches or data-parallel ranks, matching the
    trainer's per-example normalization contract. A maskless call retains the upstream
    batch-level reduction for compatibility.
    """

    if not router_logits:
        return None
    compute_device = router_logits[0].device
    layer_logits = tuple(logits.to(compute_device) for logits in router_logits)

    if attention_mask is None:
        concatenated = torch.cat(layer_logits, dim=0)
        routing_weights = torch.softmax(concatenated, dim=-1, dtype=torch.float32)
        _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
        expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=num_experts)
        tokens_per_expert = expert_mask.float().mean(dim=0)
        router_prob_per_expert = routing_weights.mean(dim=0)
        return torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0)) * num_experts

    batch_size, sequence_length = attention_mask.shape
    expected_tokens = batch_size * sequence_length
    if any(logits.shape != (expected_tokens, num_experts) for logits in layer_logits):
        raise ValueError("MoE router logits do not match CID batch geometry")

    stacked = torch.stack(
        tuple(logits.reshape(batch_size, sequence_length, num_experts) for logits in layer_logits),
        dim=0,
    )
    routing_weights = torch.softmax(stacked, dim=-1, dtype=torch.float32)
    _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
    expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=num_experts).float()

    token_mask = attention_mask.to(device=compute_device, dtype=torch.bool)
    valid_rows = token_mask.any(dim=1)
    if not bool(valid_rows.any()):
        return (routing_weights * 0.0).sum()

    layer_count = stacked.shape[0]
    token_denominator = token_mask.sum(dim=1).to(dtype=torch.float32) * layer_count
    expert_weight = token_mask[None, :, :, None, None].to(dtype=torch.float32)
    tokens_per_expert = (expert_mask * expert_weight).sum(dim=(0, 2))
    tokens_per_expert = tokens_per_expert / token_denominator[:, None, None].clamp_min(1.0)

    router_weight = token_mask[None, :, :, None].to(dtype=torch.float32)
    router_prob_per_expert = (routing_weights * router_weight).sum(dim=(0, 2))
    router_prob_per_expert = router_prob_per_expert / token_denominator[:, None].clamp_min(1.0)

    per_example = (
        tokens_per_expert * router_prob_per_expert[:, None, :]
    ).sum(dim=(1, 2)) * num_experts
    return per_example[valid_rows].mean()


@dataclass(frozen=True, slots=True)
class ILLaDACIDConfig:
    max_thought_slots: int = 128
    max_display_tokens: int = DEFAULT_MAX_DISPLAY_TOKENS
    display_canvas_tokens: int | None = None
    num_roles: int = 6
    num_lifecycles: int = len(MODELED_LIFECYCLES)
    num_anchor_kinds: int = len(AnchorKind)
    num_link_relations: int = len(LinkRelation)
    num_object_kinds: int = len(ObjectKind)
    num_refresh_actions: int = 3
    max_need_slots: int = 4
    max_argument_slots: int = 4
    max_anchor_slots: int = 4
    max_link_slots: int = 8
    external_dropout: float = 0.0
    semantic_head_version: int = 1  # Legacy checkpoints omit this field.
    backbone_protocol: str = "cid"
    interaction_architecture: str = "joint"
    display_initialization: str | None = None
    identity_initial_mask_tokens: int = 8
    identity_allocation_threshold: float = DEFAULT_ALLOCATION_THRESHOLD
    identity_max_allocations_per_step: int = DEFAULT_MAX_ALLOCATIONS_PER_STEP

    thought_tokens: int = 0  # Old checkpoints have summary-only cells.
    # Explicitly opt in: historical ordered checkpoints used promoted FP32 seeds.
    ordered_preserve_backbone_dtype: bool = False

    def __post_init__(self) -> None:
        if self.thought_tokens < 0 or self.thought_tokens == 1:
            raise ValueError("thought_tokens must be zero or at least two including EOS")
        if self.thought_tokens and (
            self.backbone_protocol not in {"lfm-native", "cid-ordered"}
            or self.interaction_architecture != "joint"
        ):
            raise ValueError("ordered Thought requires joint lfm-native or cid-ordered")
        if self.backbone_protocol == "cid-ordered" and not self.thought_tokens:
            raise ValueError("cid-ordered requires at least two Thought tokens")
        if self.ordered_preserve_backbone_dtype and self.backbone_protocol != "cid-ordered":
            raise ValueError("ordered backbone dtype preservation requires cid-ordered")
        if self.backbone_protocol not in {"cid", "cid-answer", "lfm-native", "cid-ordered"}:
            raise ValueError("unsupported CID backbone protocol")
        if self.max_thought_slots <= 0 or self.max_display_tokens <= 0:
            raise ValueError("thought and display capacities must be positive")
        canvas = self.display_canvas_tokens
        if canvas is None:
            canvas = min(DEFAULT_DISPLAY_CANVAS_TOKENS, self.max_display_tokens)
            object.__setattr__(self, "display_canvas_tokens", canvas)
        if not 1 < canvas <= self.max_display_tokens:
            raise ValueError("display canvas must fit within configured display capacity")
        if self.num_lifecycles != len(MODELED_LIFECYCLES):
            raise ValueError("lifecycle head predicts ACTIVE/WAITING/STABLE/RETIRED only")
        if self.num_anchor_kinds != len(AnchorKind):
            raise ValueError("num_anchor_kinds must match the typed grounding ABI")
        if self.num_link_relations != len(LinkRelation):
            raise ValueError("num_link_relations must match the typed grounding ABI")
        if self.num_object_kinds != len(ObjectKind):
            raise ValueError("num_object_kinds must match the typed grounding ABI")
        if self.max_need_slots <= 0:
            raise ValueError("information-need slot capacity must be positive")
        if self.max_argument_slots <= 0:
            raise ValueError("argument slot capacity must be positive")
        if self.max_anchor_slots <= 0 or self.max_link_slots <= 0:
            raise ValueError("grounding slot capacities must be positive")
        if not 0.0 <= self.external_dropout < 1.0:
            raise ValueError("external_dropout must be in [0, 1)")
        if self.semantic_head_version not in (1, 2):
            raise ValueError("semantic_head_version must be 1 or 2")
        if self.interaction_architecture not in {"joint", "identity-preserving"}:
            raise ValueError("interaction_architecture must be joint or identity-preserving")
        if self.display_initialization is None:
            object.__setattr__(
                self, "display_initialization",
                "preallocated"
                if self.backbone_protocol in {"lfm-native", "cid-ordered"}
                or self.interaction_architecture == "identity-preserving"
                else "legacy",
            )
        if self.display_initialization not in {"legacy", "window", "preallocated"}:
            raise ValueError("display_initialization must be legacy, window or preallocated")
        if (
            self.backbone_protocol in {"lfm-native", "cid-ordered"}
            and self.display_initialization != "preallocated"
        ):
            raise ValueError("ordered joint protocol requires preallocated Display")
        if self.identity_initial_mask_tokens <= 0:
            raise ValueError("identity_initial_mask_tokens must be positive")
        if not 0.0 <= self.identity_allocation_threshold <= 1.0:
            raise ValueError("identity_allocation_threshold must be in [0, 1]")
        if self.identity_max_allocations_per_step <= 0:
            raise ValueError("identity_max_allocations_per_step must be positive")

    def initial_display_mask_tokens(self, canvas_length: int) -> int:
        if canvas_length < 2:
            raise ValueError("Display bootstrap needs MASK and EOS positions")
        if self.display_initialization == "preallocated":
            return canvas_length - 1
        if self.display_initialization == "window":
            return min(self.identity_initial_mask_tokens, canvas_length - 1)
        return 1


class ILLaDACIDAdapter(nn.Module):
    """CID bridge shared by supported full-sequence diffusion backbones."""

    def __init__(
        self,
        backbone: nn.Module,
        config: ILLaDACIDConfig | None = None,
        *,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.config = config or ILLaDACIDConfig()

        backbone_config = backbone.config
        model_type = str(backbone_config.model_type)
        self.backbone_family = model_type
        self.is_llada_moe = model_type == "llada" and int(
            getattr(backbone_config, "num_experts", 0)
        ) > 0
        if model_type not in {"illada", "lfm2", *AR_CID_MODEL_TYPES} and not self.is_llada_moe:
            raise ValueError(
                "expected an iLLaDA, LLaDA-MoE, bidirectional LFM2, Llama, or Qwen3 backbone, "
                f"got {backbone_config.model_type!r}"
            )
        self.d_model = int(backbone_config.hidden_size)
        self.vocab_size = int(backbone_config.vocab_size)
        self.max_position_embeddings = int(backbone_config.max_position_embeddings)
        default_mask_token_id = (
            LLADA_MOE_MASK_TOKEN_ID if self.is_llada_moe else ILLADA_MASK_TOKEN_ID
        )
        configured_mask_token_id = getattr(backbone_config, "mask_token_id", None)
        if model_type in {"lfm2", *AR_CID_MODEL_TYPES} and configured_mask_token_id is None:
            raise ValueError(f"{model_type} CID backbone must define mask_token_id")
        self.mask_token_id = int(
            default_mask_token_id if configured_mask_token_id is None else configured_mask_token_id
        )
        if not 0 <= self.mask_token_id < self.vocab_size:
            raise ValueError("backbone mask token ID must be inside its vocabulary")
        if self.config.backbone_protocol in {"cid-answer", "lfm-native"} and model_type != "lfm2":
            raise ValueError("LFM native and CID-answer protocols require an LFM2 backbone")
        self.eos_token_id = int(
            getattr(
                backbone_config,
                "eos_token_id",
                LLADA_MOE_EOS_TOKEN_ID if self.is_llada_moe else ILLADA_EOS_TOKEN_ID,
            )
        )
        self.router_aux_loss_coef = (
            float(getattr(backbone_config, "router_aux_loss_coef", 0.0))
            if self.is_llada_moe
            else 0.0
        )
        self._router_aux_loss_enabled = False
        self._capture_router_logits = False
        self._captured_router_logits: list[torch.Tensor] = []
        self.validate_device_values = True
        self._llada_moe_attention_modules = (
            _install_llada_moe_attention_mask_support(backbone)
            if self.is_llada_moe
            else ()
        )
        if self.is_llada_moe:
            layers = getattr(self.hidden_backbone(), "layers", ())
            for layer in layers:
                gate = getattr(getattr(layer, "mlp", None), "gate", None)
                if gate is not None:
                    gate.register_forward_hook(self._capture_router_gate_output)
        num_heads = int(backbone_config.num_attention_heads)
        if self.d_model % num_heads:
            raise ValueError("backbone hidden size must be divisible by its attention head count")

        self.native_joint = None
        if self.config.backbone_protocol in {"lfm-native", "cid-ordered"} and (
            self.config.interaction_architecture == "joint"
        ):
            self.native_joint = NativeJointPath(self.config, self.d_model)
        else:
            self.channel_embedding = nn.Embedding(3, self.d_model)
            self.role_projection = nn.Linear(self.config.num_roles, self.d_model, bias=False)
            self.lifecycle_projection = nn.Linear(
                self.config.num_lifecycles, self.d_model, bias=False
            )
            self.scalar_projection = nn.Linear(2, self.d_model, bias=False)
            self.occupancy_projection = nn.Linear(1, self.d_model, bias=False)
            self.display_noise_projection = nn.Linear(1, self.d_model, bias=False)
            self.external_fusion = CIDExternalFusion(
                self.d_model,
                num_heads,
                dropout=self.config.external_dropout,
                normalize_output=False,
                gate_init_bias=-6.0,
                zero_output_init=True,
            )
            nn.init.zeros_(self.channel_embedding.weight)
            nn.init.zeros_(self.role_projection.weight)
            nn.init.zeros_(self.lifecycle_projection.weight)
            nn.init.zeros_(self.scalar_projection.weight)
            nn.init.zeros_(self.occupancy_projection.weight)
            nn.init.zeros_(self.display_noise_projection.weight)
        self.output_heads = CIDOutputHeads(
            d_model=self.d_model,
            num_roles=self.config.num_roles,
            num_lifecycles=self.config.num_lifecycles,
            num_anchor_kinds=self.config.num_anchor_kinds,
            num_link_relations=self.config.num_link_relations,
            num_object_kinds=self.config.num_object_kinds,
            num_refresh_actions=self.config.num_refresh_actions,
            max_need_slots=self.config.max_need_slots,
            max_argument_slots=self.config.max_argument_slots,
            max_anchor_slots=self.config.max_anchor_slots,
            max_link_slots=self.config.max_link_slots,
            semantic_head_version=self.config.semantic_head_version,
        )
        # Stage C is an optional, Display-only output residual.  It never changes
        # the shared backbone or the T/Need/control heads.
        self.stage_c_display: nn.Module | None = None
        self.identity_path = (
            IdentityPreservingPath(
                self.d_model, num_heads, self.config.max_thought_slots,
                dropout=self.config.external_dropout,
            ) if self.config.interaction_architecture == "identity-preserving" else None
        )

        nn.init.zeros_(self.output_heads.thought_delta.weight)
        nn.init.zeros_(self.output_heads.thought_delta.bias)
        self._place_cid_modules_with_embeddings()
        if self.identity_path is not None:
            # These legacy input perturbation modules are absent from the new
            # computation graph. Freeze them to avoid unused FSDP/DDP gradients.
            for module in (
                self.channel_embedding, self.occupancy_projection,
                self.display_noise_projection, self.external_fusion,
            ):
                module.requires_grad_(False)
        self.set_backbone_trainable(not freeze_backbone)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = ILLADA_8B_BASE,
        *,
        config: ILLaDACIDConfig | None = None,
        freeze_backbone: bool = False,
        **from_pretrained_kwargs: object,
    ) -> ILLaDACIDAdapter:
        from transformers import AutoModelForCausalLM

        from_pretrained_kwargs.setdefault("trust_remote_code", True)
        if model_name_or_path == ILLADA_8B_BASE:
            from_pretrained_kwargs.setdefault("revision", ILLADA_8B_BASE_REVISION)
        elif model_name_or_path == LLADA_MOE_7B_A1B_BASE:
            from_pretrained_kwargs.setdefault("revision", LLADA_MOE_7B_A1B_BASE_REVISION)
            from_pretrained_kwargs.setdefault("attn_implementation", "sdpa")
        backbone = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            **from_pretrained_kwargs,
        )
        if str(backbone.config.model_type) in AR_CID_MODEL_TYPES:
            from transformers import AutoTokenizer

            tokenizer_kwargs: dict[str, object] = {
                "trust_remote_code": bool(from_pretrained_kwargs.get("trust_remote_code", True))
            }
            revision = from_pretrained_kwargs.get("revision")
            if revision is not None:
                tokenizer_kwargs["revision"] = revision
            tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **tokenizer_kwargs)
            prepare_ar_backbone_for_cid(backbone, tokenizer)
        return cls(backbone, config=config, freeze_backbone=freeze_backbone)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(trainable)
        self._router_aux_loss_enabled = self.is_llada_moe and trainable

    def _capture_router_gate_output(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        if self._capture_router_logits:
            self._captured_router_logits.append(output)

    def set_cid_modules_dtype(self, dtype: torch.dtype) -> None:
        """Change CID-only module precision without recasting the backbone."""

        for module in self._cid_modules():
            module.to(dtype=dtype)

    def set_device_value_validation(self, enabled: bool) -> None:
        """Enable value checks that synchronize accelerator tensors with the host."""
        self.validate_device_values = bool(enabled)

    def hidden_backbone(self) -> nn.Module:
        if self.backbone_family == "lfm2":
            hidden = getattr(self.backbone, "lfm2", None)
            if hidden is None:
                raise RuntimeError("LFM2 masked-LM wrapper does not expose .lfm2")
            return hidden
        get_decoder = getattr(self.backbone, "get_decoder", None)
        if get_decoder is None:
            raise RuntimeError("diffusion backbone does not expose a hidden-state model")
        return get_decoder()

    def replace_hidden_backbone(self, replacement: nn.Module) -> None:
        current = self.hidden_backbone()
        if self.backbone_family == "lfm2":
            self.backbone.lfm2 = replacement
            return
        for name, child in self.backbone.named_children():
            if child is current:
                setattr(self.backbone, name, replacement)
                if self.hidden_backbone() is not replacement:
                    raise RuntimeError("backbone decoder replacement did not take effect")
                return
        raise RuntimeError("diffusion backbone decoder is not a direct child module")

    def pack_frozen_moe_experts(self) -> int:
        """Pack frozen MoE experts for compact Stage A execution.

        CUDA uses PyTorch grouped GEMM when available, Ascend uses its grouped-matmul
        kernel, and other environments retain the same packed weights with a portable
        expert-loop fallback. Packed weights are non-persistent because Stage A
        checkpoints already contain only trainable CID parameters.
        """
        if not self.is_llada_moe:
            return 0
        layers = getattr(self.hidden_backbone(), "layers", None)
        if layers is None:
            raise RuntimeError("LLaDA-MoE decoder does not expose layers")
        first_moe = next(
            (
                getattr(layer, "mlp", None)
                for layer in layers
                if hasattr(getattr(layer, "mlp", None), "experts")
            ),
            None,
        )
        if first_moe is None:
            return 0
        first_parameter = next(first_moe.parameters(), None)
        backend = None
        if first_parameter is not None and first_parameter.device.type == "npu":
            try:
                import torch_npu
            except ImportError:
                torch_npu = None
            if torch_npu is not None and hasattr(torch_npu, "npu_grouped_matmul"):
                backend = "npu"
        if backend is None:
            device_type = first_parameter.device.type if first_parameter is not None else "cpu"
            backend = (
                "torch-grouped"
                if device_type == "cuda" and hasattr(torch, "_grouped_mm")
                else "torch"
            )
        packed = 0
        for layer in layers:
            moe = getattr(layer, "mlp", None)
            if moe is None or not hasattr(moe, "experts"):
                continue
            _pack_frozen_llada_moe_layer(moe, backend=backend)
            packed += 1
        return packed

    def pack_trainable_moe_experts(self) -> int:
        """Pack trainable CUDA LLaDA-MoE experts for Stage B grouped GEMM.

        PyTorch 2.9+ provides CUDA grouped GEMM with gradients for both inputs
        and expert weights on Ampere and newer GPUs. Packing occurs before
        optimizer construction and FSDP wrapping so the packed matrices are the
        canonical trainable parameters and participate normally in AdamW,
        mixed-precision FSDP, checkpoint save, and checkpoint resume.
        """

        if not self.is_llada_moe or not hasattr(torch, "_grouped_mm"):
            return 0
        layers = getattr(self.hidden_backbone(), "layers", None)
        if layers is None:
            raise RuntimeError("LLaDA-MoE decoder does not expose layers")
        packed = 0
        for layer in layers:
            moe = getattr(layer, "mlp", None)
            if moe is None or not hasattr(moe, "experts"):
                continue
            _pack_trainable_llada_moe_layer(moe)
            packed += 1
        return packed

    def set_gradient_checkpointing(
        self,
        enabled: bool,
        *,
        use_reentrant: bool | None = None,
    ) -> None:
        method_name = (
            "gradient_checkpointing_enable" if enabled else "gradient_checkpointing_disable"
        )
        method = getattr(self.backbone, method_name, None)
        if method is None:
            raise RuntimeError("backbone does not expose gradient checkpointing controls")
        if enabled and use_reentrant is not None:
            method(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
        else:
            method()

    def set_attention_query_chunk_size(self, chunk_size: int | None) -> None:
        """Chunk non-causal LLaDA-MoE attention queries without changing key context."""
        if chunk_size is None:
            return
        if chunk_size <= 0:
            raise ValueError("attention query chunk size must be positive")
        if not self.is_llada_moe:
            return
        if float(getattr(self.backbone.config, "attention_dropout", 0.0)) != 0.0:
            raise RuntimeError("exact attention query chunking requires zero attention dropout")
        for attention in self._llada_moe_attention_modules:
            attention._cid_query_chunk_size = int(chunk_size)

    def set_mlp_chunk_size(self, chunk_size: int | None, *, min_tokens: int = 0) -> None:
        """Chunk token-wise iLLaDA MLP evaluation without changing its function."""
        if chunk_size is None:
            return
        if chunk_size <= 0:
            raise ValueError("MLP chunk size must be positive")
        if min_tokens < 0:
            raise ValueError("MLP chunk minimum sequence length cannot be negative")
        if self.is_llada_moe:
            decoder = self.hidden_backbone()
            layers = getattr(decoder, "layers", None)
            if layers is None or len(layers) == 0:
                raise RuntimeError("LLaDA-MoE decoder does not expose layers for MLP chunking")
            for layer in layers:
                moe = getattr(layer, "mlp", None)
                if moe is not None and hasattr(moe, "experts"):
                    moe._cid_moe_chunk_size = int(chunk_size)
                    moe._cid_mlp_chunk_min_tokens = int(min_tokens)
            return
        if self.backbone_family == "lfm2":
            decoder = self.hidden_backbone()
            layers = getattr(decoder, "layers", None)
            if layers is None or len(layers) == 0:
                raise RuntimeError("LFM2 decoder does not expose layers for MLP chunking")
            for layer in layers:
                mlp = getattr(layer, "feed_forward", None)
                if mlp is None or any(not hasattr(mlp, name) for name in ("w1", "w2", "w3")):
                    raise RuntimeError("LFM2 decoder layer does not expose the expected MLP")
                mlp._cid_mlp_chunk_size = int(chunk_size)
                mlp._cid_mlp_chunk_min_tokens = int(min_tokens)
                mlp.forward = MethodType(_chunked_lfm2_mlp_forward, mlp)
            return
        decoder = self.hidden_backbone()
        layers = getattr(decoder, "layers", None)
        if layers is None or len(layers) == 0:
            raise RuntimeError("iLLaDA decoder does not expose layers for MLP chunking")
        is_ar_backbone = self.backbone_family in AR_CID_MODEL_TYPES
        if not is_ar_backbone:
            resid_pdrop = float(getattr(self.backbone.config, "resid_pdrop", 0.0))
            if resid_pdrop != 0.0:
                raise RuntimeError("exact MLP chunking requires zero residual dropout")
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            required = ("gate_proj", "up_proj", "down_proj", "act_fn")
            if not is_ar_backbone:
                required = (*required, "dropout")
            if mlp is None or any(not hasattr(mlp, name) for name in required):
                raise RuntimeError("iLLaDA decoder layer does not expose the expected MLP")
            mlp._cid_mlp_chunk_size = int(chunk_size)
            mlp._cid_mlp_chunk_min_tokens = int(min_tokens)
            mlp.forward = MethodType(_chunked_illada_mlp_forward, mlp)

    def set_norm_chunk_size(self, chunk_size: int | None) -> None:
        """Chunk token-wise iLLaDA RMSNorm evaluation without changing its function."""
        if chunk_size is None:
            return
        if chunk_size <= 0:
            raise ValueError("norm chunk size must be positive")
        if self.backbone_family in {"lfm2", *AR_CID_MODEL_TYPES}:
            return
        decoder = self.hidden_backbone()
        layers = getattr(decoder, "layers", None)
        if layers is None or len(layers) == 0:
            raise RuntimeError("iLLaDA decoder does not expose layers for norm chunking")
        norms = [getattr(decoder, "norm", None)]
        for layer in layers:
            norms.extend(
                (
                    getattr(layer, "input_layernorm", None),
                    getattr(layer, "post_attention_layernorm", None),
                )
            )
        for norm in norms:
            if norm is None or not hasattr(norm, "variance_epsilon") or not hasattr(norm, "weight"):
                raise RuntimeError("exact norm chunking requires iLLaDA RMSNorm modules")
            norm._cid_norm_chunk_size = int(chunk_size)
            norm.forward = MethodType(_chunked_illada_rms_norm_forward, norm)

    @property
    def input_embeddings(self) -> nn.Module:
        return self.backbone.get_input_embeddings()

    @property
    def output_embeddings(self) -> nn.Module:
        return self.backbone.get_output_embeddings()

    def backbone_display_ids(self, display_ids: torch.Tensor) -> torch.Tensor:
        if self.config.backbone_protocol not in {"cid-answer", "lfm-native"}:
            return display_ids
        return torch.where(
            display_ids.eq(self.eos_token_id), self.mask_token_id, display_ids
        )

    def forward_backbone(
        self,
        seed_hidden: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        sample_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the native diffusion/converted-AR decoder with CID masks and router loss."""
        decoder_kwargs: dict[str, object] = {
            "inputs_embeds": seed_hidden,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "return_dict": True,
        }
        if self._router_aux_loss_enabled:
            decoder_kwargs["output_router_logits"] = True
        for attention in self._llada_moe_attention_modules:
            attention._cid_key_padding_mask = attention_mask
        if self._router_aux_loss_enabled:
            self._captured_router_logits.clear()
            self._capture_router_logits = True
        try:
            if self.backbone_family in AR_CID_MODEL_TYPES:
                hidden = bidirectional_ar_hidden_states(
                    self.hidden_backbone(),
                    inputs_embeds=seed_hidden,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
                decoder_output = None
            else:
                decoder_output = self.hidden_backbone()(
                    **decoder_kwargs,
                )
                hidden = decoder_output.last_hidden_state
        finally:
            self._capture_router_logits = False
        if self._router_aux_loss_enabled:
            router_attention_mask = attention_mask
            if sample_mask is not None:
                if sample_mask.shape != (attention_mask.shape[0],):
                    raise ValueError("CID sample mask must have shape [batch]")
                router_attention_mask = attention_mask * sample_mask[:, None].to(
                    device=attention_mask.device,
                    dtype=attention_mask.dtype,
                )
            router_logits = (
                tuple(self._captured_router_logits)
                if self._captured_router_logits
                else getattr(decoder_output, "router_logits", None)
            )
            raw_router_loss = _moe_load_balancing_loss(
                router_logits,
                num_experts=int(self.backbone.config.num_experts),
                top_k=int(self.backbone.config.num_experts_per_tok),
                attention_mask=router_attention_mask,
            )
            if raw_router_loss is not None:
                return hidden, raw_router_loss * self.router_aux_loss_coef
        return hidden, None

    def forward(self, batch: CIDTensorBatch) -> CIDTensorOutput:
        if self.native_joint is not None:
            return self.native_joint(self, batch)
        if self.identity_path is not None:
            return self.identity_path(self, batch)
        batch_size, thought_slots, prompt_length, display_length = self._validate_batch(batch)
        model_dtype = self.input_embeddings.weight.dtype
        thought = batch.thought_semantic.to(dtype=model_dtype)
        role_features = batch.role_features.to(dtype=model_dtype)
        uncertainty = batch.uncertainty.to(dtype=model_dtype)
        local_noise = batch.local_noise.to(dtype=model_dtype)
        slot_occupancy = batch.slot_occupancy.to(dtype=model_dtype)
        lifecycle_features = (
            torch.zeros(
                (*batch.thought_semantic.shape[:2], self.config.num_lifecycles),
                device=batch.thought_semantic.device,
                dtype=model_dtype,
            )
            if batch.lifecycle_features is None
            else batch.lifecycle_features.to(dtype=model_dtype)
        )
        display_noise = batch.display_noise.to(dtype=model_dtype)
        fact_memory = batch.fact_memory.to(dtype=model_dtype)
        percept_memory = batch.percept_memory.to(dtype=model_dtype)
        source_memory = batch.source_memory.to(dtype=model_dtype)

        physical_occupancy = slot_occupancy.clamp(0.0, 1.0)
        neural_occupancy = live_slot_occupancy(physical_occupancy, lifecycle_features)
        t_scalars = torch.cat((uncertainty, local_noise), dim=-1)
        thought_content = (
            thought
            + self.role_projection(role_features)
            + self.lifecycle_projection(lifecycle_features)
            + self.scalar_projection(t_scalars)
        )
        occupancy_marker = self.occupancy_projection(physical_occupancy) * physical_occupancy
        thought_hidden = (
            thought_content * neural_occupancy
            + occupancy_marker
            + self.channel_embedding.weight[0][None, None, :]
        )
        prompt_hidden = (
            self.input_embeddings(batch.prompt_ids)
            + self.channel_embedding.weight[1][None, None, :]
        )
        display_hidden = (
            self.input_embeddings(self.backbone_display_ids(batch.display_ids))
            + self.display_noise_projection(display_noise)
            + self.channel_embedding.weight[2][None, None, :]
        )
        seed_hidden = torch.cat((thought_hidden, prompt_hidden, display_hidden), dim=1)

        prompt_keys = self._valid_keys(
            batch.prompt_padding_mask,
            batch_size=batch_size,
            length=prompt_length,
            device=batch.display_ids.device,
        )
        display_keys = self._valid_keys(
            batch.display_padding_mask,
            batch_size=batch_size,
            length=display_length,
            device=batch.display_ids.device,
        )
        attention_mask = torch.cat(
            (physical_occupancy.squeeze(-1).bool(), prompt_keys, display_keys),
            dim=1,
        )
        position_ids = self._logical_position_ids(
            thought_slots=thought_slots,
            prompt_keys=prompt_keys,
            display_keys=display_keys,
        )
        hidden, auxiliary_loss = self.forward_backbone(
            seed_hidden, attention_mask, position_ids, sample_mask=batch.sample_mask,
        )

        thought_weight = neural_occupancy
        prompt_weight = prompt_keys.to(dtype=thought_weight.dtype).unsqueeze(-1)
        display_weight = display_keys.to(dtype=thought_weight.dtype).unsqueeze(-1)
        hidden = self.external_fusion(
            hidden,
            seed_hidden=seed_hidden,
            context_weight=torch.cat((thought_weight, prompt_weight, display_weight), dim=1),
            facts=fact_memory,
            percepts=percept_memory,
            fact_padding_mask=batch.fact_padding_mask,
            percept_padding_mask=batch.percept_padding_mask,
            percept_query_mask=self._percept_query_mask(
                batch,
                thought_slots=thought_slots,
                prompt_length=prompt_length,
                display_length=display_length,
            ),
        )

        t_hidden = hidden[:, :thought_slots]
        y_hidden = hidden[:, thought_slots + prompt_length :]
        display_logits = self.output_embeddings(y_hidden)
        if self.stage_c_display is not None:
            display_logits = display_logits + self.stage_c_display(y_hidden)
        output = self.output_heads(
            base_thought=thought,
            thought_hidden=t_hidden,
            thought_occupancy=neural_occupancy,
            display_hidden=y_hidden,
            display_logits=display_logits,
            source_memory=source_memory,
            source_padding_mask=batch.source_padding_mask,
        )
        output.auxiliary_loss = auxiliary_loss
        return output

    def _percept_query_mask(
        self,
        batch: CIDTensorBatch,
        *,
        thought_slots: int,
        prompt_length: int,
        display_length: int,
    ) -> torch.Tensor | None:
        if batch.percept_thought_mask is None and batch.percept_display_mask is None:
            return None
        batch_size = batch.thought_semantic.shape[0]
        percept_count = batch.percept_memory.shape[1]
        if batch.percept_thought_mask is None:
            thought_mask = torch.ones(
                (batch_size, thought_slots, percept_count),
                dtype=torch.bool,
                device=batch.thought_semantic.device,
            )
        else:
            expected = (batch_size, thought_slots, percept_count)
            if batch.percept_thought_mask.shape != expected:
                raise ValueError(
                    f"percept_thought_mask must have shape {expected}"
                )
            thought_mask = batch.percept_thought_mask.to(
                device=batch.thought_semantic.device, dtype=torch.bool
            )

        prompt_mask = torch.zeros(
            (batch_size, prompt_length, percept_count),
            dtype=torch.bool,
            device=batch.thought_semantic.device,
        )
        if batch.percept_display_mask is None:
            display_mask = torch.ones(
                (batch_size, display_length, percept_count),
                dtype=torch.bool,
                device=batch.thought_semantic.device,
            )
        else:
            expected = (batch_size, display_length, percept_count)
            if batch.percept_display_mask.shape != expected:
                raise ValueError(
                    f"percept_display_mask must have shape {expected}"
                )
            display_mask = batch.percept_display_mask.to(
                device=batch.thought_semantic.device, dtype=torch.bool
            )
        return torch.cat((thought_mask, prompt_mask, display_mask), dim=1)

    def _validate_batch(self, batch: CIDTensorBatch) -> tuple[int, int, int, int]:
        thought = batch.thought_semantic
        if thought.ndim != 3:
            raise ValueError("thought_semantic must have shape [batch, thought_slots, hidden]")
        batch_size, thought_slots, width = thought.shape
        if width != self.d_model:
            raise ValueError(
                f"thought_semantic width {width} does not match backbone hidden size {self.d_model}"
            )
        if thought_slots > self.config.max_thought_slots:
            raise ValueError("thought slot count exceeds configured maximum")
        if batch.slot_occupancy.shape != (batch_size, thought_slots, 1):
            raise ValueError("slot_occupancy must have shape [batch, thought_slots, 1]")
        if batch.role_features.shape != (batch_size, thought_slots, self.config.num_roles):
            raise ValueError("role_features shape does not match the configured cognitive roles")
        if batch.uncertainty.shape != (batch_size, thought_slots, 1):
            raise ValueError("uncertainty must have shape [batch, thought_slots, 1]")
        if batch.local_noise.shape != (batch_size, thought_slots, 1):
            raise ValueError("local_noise must have shape [batch, thought_slots, 1]")
        if batch.lifecycle_features is not None and batch.lifecycle_features.shape != (
            batch_size, thought_slots, self.config.num_lifecycles
        ):
            raise ValueError("lifecycle_features shape does not match modeled lifecycle states")

        if batch.prompt_ids.ndim != 2 or batch.prompt_ids.shape[0] != batch_size:
            raise ValueError("prompt_ids must have shape [batch, prompt_tokens]")
        prompt_length = batch.prompt_ids.shape[1]
        self._validate_padding_mask(
            batch.prompt_padding_mask,
            batch_size=batch_size,
            length=prompt_length,
            name="prompt_padding_mask",
        )
        if self.validate_device_values and bool(
            ((batch.prompt_ids < 0) | (batch.prompt_ids >= self.vocab_size)).any()
        ):
            raise ValueError("prompt contains token IDs outside the backbone vocabulary")
        if batch.display_ids.ndim != 2 or batch.display_ids.shape[0] != batch_size:
            raise ValueError("display_ids must have shape [batch, display_tokens]")
        display_length = batch.display_ids.shape[1]
        self._validate_padding_mask(
            batch.display_padding_mask,
            batch_size=batch_size,
            length=display_length,
            name="display_padding_mask",
        )
        if display_length > self.config.max_display_tokens:
            raise ValueError("display length exceeds configured maximum")
        prompt_keys = self._valid_keys(
            batch.prompt_padding_mask,
            batch_size=batch_size,
            length=prompt_length,
            device=batch.prompt_ids.device,
        )
        display_keys = self._valid_keys(
            batch.display_padding_mask,
            batch_size=batch_size,
            length=display_length,
            device=batch.display_ids.device,
        )
        logical_lengths = (
            self.config.max_thought_slots
            + prompt_keys.sum(dim=1)
            + display_keys.sum(dim=1)
        )
        if self.validate_device_values and bool(
            (logical_lengths > self.max_position_embeddings).any()
        ):
            raise ValueError(
                "combined TCT, prompt, and display length exceeds backbone context capacity"
            )
        if batch.display_noise.shape != (batch_size, display_length, 1):
            raise ValueError("display_noise must have shape [batch, display_tokens, 1]")

        for name, memory in (
            ("fact_memory", batch.fact_memory),
            ("percept_memory", batch.percept_memory),
            ("source_memory", batch.source_memory),
        ):
            if memory.ndim != 3 or memory.shape[0] != batch_size or memory.shape[2] != self.d_model:
                raise ValueError(
                    f"{name} must have shape [batch, items, {self.d_model}]"
                )
        return batch_size, thought_slots, prompt_length, display_length

    @staticmethod
    def _validate_padding_mask(
        mask: torch.Tensor | None,
        *,
        batch_size: int,
        length: int,
        name: str,
    ) -> None:
        if mask is not None and mask.shape != (batch_size, length):
            raise ValueError(f"{name} must have shape [batch, tokens]")

    @staticmethod
    def _valid_keys(
        padding_mask: torch.Tensor | None,
        *,
        batch_size: int,
        length: int,
        device: torch.device,
    ) -> torch.Tensor:
        if padding_mask is None:
            return torch.ones((batch_size, length), dtype=torch.bool, device=device)
        return ~padding_mask.to(device=device, dtype=torch.bool)

    def _logical_position_ids(
        self,
        *,
        thought_slots: int,
        prompt_keys: torch.Tensor,
        display_keys: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = prompt_keys.shape[0]
        device = prompt_keys.device
        thought_positions = torch.arange(thought_slots, device=device).expand(batch_size, -1)

        prompt_offsets = prompt_keys.long().cumsum(dim=1) - 1
        prompt_positions = self.config.max_thought_slots + prompt_offsets
        prompt_positions = torch.where(
            prompt_keys,
            prompt_positions,
            torch.zeros_like(prompt_positions),
        )

        prompt_lengths = prompt_keys.sum(dim=1, keepdim=True).long()
        display_offsets = display_keys.long().cumsum(dim=1) - 1
        display_positions = (
            self.config.max_thought_slots + prompt_lengths + display_offsets
        )
        display_positions = torch.where(
            display_keys,
            display_positions,
            torch.zeros_like(display_positions),
        )
        return torch.cat((thought_positions, prompt_positions, display_positions), dim=1)

    def _cid_modules(self) -> tuple[nn.Module, ...]:
        if self.native_joint is not None:
            return self.native_joint, self.output_heads
        return (
            self.channel_embedding,
            self.role_projection,
            self.lifecycle_projection,
            self.scalar_projection,
            self.occupancy_projection,
            self.display_noise_projection,
            self.external_fusion,
            self.output_heads,
            *((self.identity_path,) if self.identity_path is not None else ()),
        )

    def _place_cid_modules_with_embeddings(self) -> None:
        weight = self.input_embeddings.weight
        for module in self._cid_modules():
            module.to(device=weight.device, dtype=weight.dtype)
