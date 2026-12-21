"""A single native masked-LM pass over live TCT slots and the text canvas."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from cid.model.allocation import prefix_allocation_mask
from cid.model.tensors import CIDTensorBatch, CIDTensorOutput, live_slot_occupancy


def _packed_forward(decoder, seed: Tensor, valid: Tensor) -> Tensor:
    """Keep physical slot IDs outside LFM's local convolutions and rotary positions."""
    lengths = valid.sum(1)
    width = int(lengths.max())
    if not width or bool((lengths == 0).any()):
        raise ValueError("each joint sequence needs at least one live input")
    # A masked hole inside the prompt or prefix still breaks a short convolution.
    # Compact each row, apply one common forward, then restore the original slots.
    order = valid.long().argsort(dim=1, descending=True, stable=True)[:, :width]
    indices = order.unsqueeze(-1).expand(-1, -1, seed.size(-1))
    positions = torch.arange(width, device=seed.device).expand(seed.size(0), -1).contiguous()
    keys = positions < lengths[:, None]
    packed = seed.gather(1, indices).masked_fill(~keys.unsqueeze(-1), 0)
    result = decoder(
        inputs_embeds=packed, attention_mask=keys, position_ids=positions, return_dict=True,
    ).last_hidden_state
    result = result.masked_fill(~keys.unsqueeze(-1), 0)
    return result.new_zeros(seed.shape).scatter(1, indices, result)


def _routed_mean(memory: Tensor, padding: Tensor | None, routes: Tensor | None) -> Tensor:
    """Average only observations addressed to the input position."""
    valid = torch.ones_like(memory[:, :, 0], dtype=torch.bool) if padding is None else ~padding
    weights = valid[:, None, :] if routes is None else valid[:, None, :] & routes
    weights = weights.to(memory.dtype)
    return (weights @ memory) / weights.sum(-1, keepdim=True).clamp_min(1)


class NativeJointPath(nn.Module):
    """Live cells are continuous tokens. Vacant slots query the result only for allocation."""

    def __init__(self, config, width: int):
        super().__init__()
        self.metadata = nn.Linear(config.num_roles + config.num_lifecycles + 2, width)
        nn.init.zeros_(self.metadata.weight)
        nn.init.zeros_(self.metadata.bias)
        self.slot_queries = nn.Embedding(config.max_thought_slots, width)
        self.evidence_gain = nn.Parameter(torch.full((2, width), 0.25))

    def forward(self, adapter, batch: CIDTensorBatch) -> CIDTensorOutput:
        b, slots, prompt_len, display_len = adapter._validate_batch(batch)
        prompt = adapter.input_embeddings(batch.prompt_ids)
        display = adapter.input_embeddings(adapter.backbone_display_ids(batch.display_ids))
        dtype, device = prompt.dtype, prompt.device
        prompt_keys = adapter._valid_keys(
            batch.prompt_padding_mask, batch_size=b, length=prompt_len, device=device,
        )
        display_keys = adapter._valid_keys(
            batch.display_padding_mask, batch_size=b, length=display_len, device=device,
        )
        end = display_keys.long().sum(1, keepdim=True) - 1
        if bool((end < 0).any()) or not bool(
            batch.display_ids.gather(1, end).eq(adapter.eos_token_id).all()
        ):
            raise ValueError("lfm-native requires logical EOS at each Display end")
        # Only the transport sentinel is absent. An editable earlier EOS occupies
        # a MASK position so that moving it does not shift the rest of the canvas.
        display_keys = display_keys.scatter(1, end, False)
        lifecycle = batch.lifecycle_features
        if lifecycle is None:
            lifecycle = prompt.new_zeros(b, slots, adapter.config.num_lifecycles)
        live = live_slot_occupancy(batch.slot_occupancy, lifecycle)
        controls = torch.cat(
            (batch.role_features, lifecycle, batch.uncertainty, batch.local_noise), -1,
        ).to(dtype)
        scale = adapter.output_heads.semantic_scale
        thought = batch.thought_semantic.to(dtype).masked_fill(~live.bool(), 0)
        # Preserve the semantic direction and attenuate near-zero states. Bound
        # each prefix vector in the original token embedding's RMS units.
        x = thought.float() / scale + self.metadata(controls).float()
        prefix = (scale * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.01)).to(dtype)
        facts = _routed_mean(batch.fact_memory.to(dtype), batch.fact_padding_mask, None)
        observations = batch.percept_memory.to(dtype)

        def condition(values, routes):
            evidence = _routed_mean(observations, batch.percept_padding_mask, routes)
            return values + self.evidence_gain[0] * facts + self.evidence_gain[1] * evidence

        seed = torch.cat((
            condition(prefix, batch.percept_thought_mask), prompt,
            condition(display, batch.percept_display_mask),
        ), 1)
        valid = torch.cat((live.squeeze(-1).bool(), prompt_keys, display_keys), 1)
        hidden = _packed_forward(adapter.hidden_backbone(), seed, valid)
        # Vacant slots never enter the attention keys or change native language
        # logits. Distinct queries can propose different cells on the first step.
        query = self.slot_queries.weight[:slots].expand(b, -1, -1)
        proposal = F.scaled_dot_product_attention(
            query[:, None], hidden[:, None], hidden[:, None], attn_mask=valid[:, None, None],
        ).squeeze(1)
        t_hidden = torch.where(live.bool(), hidden[:, :slots], proposal + query)
        y_hidden = hidden[:, slots + prompt_len:]
        logits = adapter.output_embeddings(y_hidden)
        if adapter.stage_c_display is not None:
            logits = logits + adapter.stage_c_display(y_hidden)
        output = adapter.output_heads(
            base_thought=thought, thought_hidden=t_hidden, thought_occupancy=live,
            display_hidden=y_hidden, display_logits=logits,
            source_memory=batch.source_memory.to(dtype),
            source_padding_mask=batch.source_padding_mask,
        )
        if not self.training:
            allocated = prefix_allocation_mask(
                batch.slot_occupancy, output.allocation_logits,
                threshold=adapter.config.identity_allocation_threshold,
                max_allocations=adapter.config.identity_max_allocations_per_step,
            )
            output.convergence_logits = output.convergence_logits.masked_fill(
                allocated.any(1), -20.0
            )
        return output
