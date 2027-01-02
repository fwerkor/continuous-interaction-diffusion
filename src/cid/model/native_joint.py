"""A single native masked-LM pass over live TCT slots and the text canvas."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from cid.model.allocation import prefix_allocation_mask
from cid.model.tensors import CIDTensorBatch, CIDTensorOutput, live_slot_occupancy


def _packed_forward(
    adapter, seed: Tensor, valid: Tensor, sample_mask: Tensor | None,
) -> tuple[Tensor, Tensor | None]:
    """Keep physical slot IDs outside local convolutions and rotary positions."""
    lengths = valid.sum(1)
    width = int(lengths.max())
    if not width or bool((lengths == 0).any()):
        raise ValueError("each joint sequence needs at least one live input")
    if width > adapter.max_position_embeddings:
        raise ValueError("packed Thought, evidence, prompt and Display exceed context capacity")
    # A masked hole inside the prompt or prefix still breaks a short convolution.
    # Compact each row, apply one common forward, then restore the original slots.
    order = valid.long().argsort(dim=1, descending=True, stable=True)[:, :width]
    indices = order.unsqueeze(-1).expand(-1, -1, seed.size(-1))
    positions = torch.arange(width, device=seed.device).expand(seed.size(0), -1).contiguous()
    keys = positions < lengths[:, None]
    packed = seed.gather(1, indices).masked_fill(~keys.unsqueeze(-1), 0)
    result, auxiliary_loss = adapter.forward_backbone(
        packed, keys, positions, sample_mask=sample_mask,
    )
    result = result.masked_fill(~keys.unsqueeze(-1), 0)
    return result.new_zeros(seed.shape).scatter(1, indices, result), auxiliary_loss


def _routed_mean(memory: Tensor, padding: Tensor | None, routes: Tensor | None) -> Tensor:
    """Average only observations addressed to the input position."""
    valid = torch.ones_like(memory[:, :, 0], dtype=torch.bool) if padding is None else ~padding
    weights = valid[:, None, :] if routes is None else valid[:, None, :] & routes
    weights = weights.to(memory.dtype)
    return (weights @ memory) / weights.sum(-1, keepdim=True).clamp_min(1)


def _write_observations(
    tokens: Tensor, evidence: Tensor, routes: Tensor, mask: int, eos: int,
) -> Tensor:
    """Pack routed observations in delivery order within the cell's fixed budget."""
    valid = evidence.ge(0) & routes.unsqueeze(2)
    index = valid.flatten(1).long().cumsum(1) - 1
    take = valid.flatten(1) & (index < tokens.size(1) - 1)
    rows, cols = take.nonzero(as_tuple=True)
    quoted = tokens.new_full(tokens.shape, mask)
    quoted[rows, index[rows, cols]] = evidence.flatten(1)[rows, cols]
    lengths = take.sum(1, keepdim=True)
    quoted.scatter_(1, lengths, eos)
    return torch.where(lengths > 0, quoted, tokens)


class NativeJointPath(nn.Module):
    """Live cells are continuous tokens. Vacant slots query the result only for allocation."""

    def __init__(self, config, width: int):
        super().__init__()
        self.metadata = nn.Linear(config.num_roles + config.num_lifecycles + 2, width)
        nn.init.zeros_(self.metadata.weight)
        nn.init.zeros_(self.metadata.bias)
        self.positions = (
            nn.Parameter(torch.zeros(config.thought_tokens, width))
            if config.thought_tokens else None
        )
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
        native_lfm = adapter.config.backbone_protocol == "lfm-native"
        if native_lfm:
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
            conditioned = values + self.evidence_gain[0] * facts + self.evidence_gain[1] * evidence
            # FP32 gains are trainable, but even zero residuals must not promote
            # a native BF16 seed: that changes the decoder residual arithmetic.
            return (conditioned.to(values.dtype)
                    if adapter.config.ordered_preserve_backbone_dtype else conditioned)

        prefix = condition(prefix, batch.percept_thought_mask)
        active = live.squeeze(-1).bool()
        prefix_keys = active
        if self.positions is not None:
            # Compact before embedding. Vacant physical slots must not cost
            # K token embeddings or K vocabulary projections apiece.
            width = self.positions.size(0)
            ids = batch.thought_ids
            if ids is None:
                ids = batch.prompt_ids.new_full((b, slots, width), adapter.mask_token_id)
            if ids.shape != (b, slots, width):
                raise ValueError("invalid ordered Thought shape")
            coords = active.nonzero()
            rows, cells = coords.unbind(1)
            rank = active.long().cumsum(1)[rows, cells] - 1
            count = int(active.sum(1).max())
            current = ids[rows, cells]
            detail = adapter.input_embeddings(current) + self.positions.to(dtype)
            blocks = torch.cat((prefix[rows, cells, None], detail), 1)
            packed = blocks.new_zeros(b, count, width + 1, adapter.d_model)
            packed[rows, rank] = blocks
            prefix = packed.flatten(1, 2)
            # The vacant tail of a completed cell is storage, not text.
            boundaries = current.eq(adapter.eos_token_id)
            tail = boundaries.cumsum(1) - boundaries.long() > 0
            block_keys = active.new_zeros(b, count, width + 1)
            block_keys[rows, rank, 0] = True
            block_keys[rows, rank, 1:] = ~tail
            prefix_keys = block_keys.flatten(1)
            routes = None
            if batch.percept_ids is not None:
                # Only evidence routed into a live cell may enter its shared
                # context. Display-only span routes retain the existing path.
                evidence = batch.percept_ids
                routes = active.unsqueeze(2).expand(-1, -1, evidence.size(1))
                if batch.percept_thought_mask is not None:
                    routes = routes & batch.percept_thought_mask
                if batch.percept_padding_mask is not None:
                    routes = routes & ~batch.percept_padding_mask.unsqueeze(1)
                literal_routes = routes.any(1)
                if not native_lfm and batch.percept_display_mask is not None:
                    # A Display-only observation must also reach the shared decoder,
                    # rather than only enter the pooled residual.
                    literal_routes = literal_routes | (
                        batch.percept_display_mask & display_keys.unsqueeze(2)
                    ).any(1)
                if batch.percept_padding_mask is not None:
                    literal_routes = literal_routes & ~batch.percept_padding_mask
                keys = (evidence.ge(0) & literal_routes.unsqueeze(2)).flatten(1)
                literals = adapter.input_embeddings(evidence.flatten(1).masked_fill(~keys, 0))
                prefix = torch.cat((prefix, literals), 1)
                prefix_keys = torch.cat((prefix_keys, keys), 1)
        seed = torch.cat((
            prefix, prompt, condition(display, batch.percept_display_mask),
        ), 1)
        valid = torch.cat((prefix_keys, prompt_keys, display_keys), 1)
        hidden, auxiliary_loss = _packed_forward(
            adapter, seed, valid, batch.sample_mask,
        )
        # Vacant slots never enter the attention keys or change native language
        # logits. Distinct queries can propose different cells on the first step.
        query = self.slot_queries.weight[:slots].expand(b, -1, -1)
        proposal = F.scaled_dot_product_attention(
            query[:, None], hidden[:, None], hidden[:, None], attn_mask=valid[:, None, None],
        ).squeeze(1)
        if self.positions is None:
            t_hidden = torch.where(live.bool(), hidden[:, :slots], proposal + query)
        else:
            encoded = hidden[:, :count * (width + 1)].reshape_as(packed)[rows, rank]
            t_hidden = proposal + query
            encoded_state = encoded[:, 0]
            if adapter.config.ordered_preserve_backbone_dtype:
                # Keep the FP32 slot proposals and assign native-dtype live
                # state explicitly; indexed assignment does not autocast.
                encoded_state = encoded_state.to(t_hidden.dtype)
            t_hidden[rows, cells] = encoded_state
        y_hidden = hidden[:, -display_len:]
        logits = adapter.output_embeddings(y_hidden)
        if adapter.stage_c_display is not None:
            logits = logits + adapter.stage_c_display(y_hidden)
        output = adapter.output_heads(
            base_thought=thought, thought_hidden=t_hidden, thought_occupancy=live,
            display_hidden=y_hidden, display_logits=logits,
            source_memory=batch.source_memory.to(dtype),
            source_padding_mask=batch.source_padding_mask,
        )
        output.auxiliary_loss = auxiliary_loss
        if self.positions is not None:
            # The same native LM head writes parallel Thought positions.
            # Allocation creates a blank canvas, visible from the next pass.
            detail_logits = adapter.output_embeddings(encoded[:, 1:])
            output.thought_token_slots = coords
            output.thought_token_logits = detail_logits
            with torch.no_grad():
                updated = ids.new_full(ids.shape, adapter.mask_token_id)
                predicted = detail_logits.argmax(-1)
                # Keep trusted tokens unless the model strongly prefers an
                # edit. A new EOS hides every following cell in this block.
                confidence = detail_logits.softmax(-1).gather(
                    -1, predicted.unsqueeze(-1)
                ).squeeze(-1)
                blank = current.eq(adapter.mask_token_id)
                pending = blank & ~tail
                priority = confidence.masked_fill(~pending, -1)
                order = priority.argsort(dim=1, descending=True, stable=True).argsort(dim=1)
                reveal = pending & (order < (pending.sum(1, keepdim=True) + 1) // 2)
                edit = ~blank & ~tail & confidence.ge(0.9)
                tokens = torch.where(reveal | edit, predicted, current)
                # A percept may be delivered only once. Keep the actual
                # observation in the addressed cell for the next iteration.
                if routes is not None and routes.size(2):
                    tokens = _write_observations(
                        tokens, evidence[rows], routes[rows, cells],
                        adapter.mask_token_id, adapter.eos_token_id,
                    )
                end = tokens.eq(adapter.eos_token_id)
                after = end.cumsum(1) - end.long() > 0
                updated[rows, cells] = tokens.masked_fill(after, adapter.mask_token_id)
                output.thought_ids = updated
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
