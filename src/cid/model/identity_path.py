from __future__ import annotations

import torch
from torch import Tensor, nn

from cid.model.allocation import prefix_allocation_mask
from cid.model.ar import AR_CID_MODEL_TYPES, bidirectional_ar_hidden_states
from cid.model.language_preservation import native_language_kl
from cid.model.tensors import CIDTensorBatch, CIDTensorOutput, live_slot_occupancy

# Lowest logit the Display residual gate may reach. Prevents the residual from
# being switched off permanently by transitions that carry no percept.
DISPLAY_GATE_FLOOR_LOGIT = -2.0


class IdentityPreservingPath(nn.Module):
    """One pretrained backbone pass; CID interaction uses small cross-attention residuals.

    If the controller neither has nor allocates any Thought cells, and there
    is no external evidence, Display logits follow the native language model.
    Internal reasoning can allocate Thought on its very first step, independent
    of external tools, and immediately condition Display on that new Thought.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_thought_slots: int,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.thought_queries = nn.Parameter(torch.empty(max_thought_slots, d_model))
        self.control_attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.display_attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.control_norm = nn.LayerNorm(d_model)
        self.display_norm = nn.LayerNorm(d_model)
        self.display_noise_condition = nn.Linear(1, d_model, bias=False)
        nn.init.zeros_(self.display_noise_condition.weight)
        # FSDP rejects scalar params: retain the same scalar broadcast behavior.
        self.display_gate = nn.Parameter(torch.tensor([-3.0]))
        self.control_gate = nn.Parameter(torch.tensor([-2.0]))
        self.num_heads = num_heads
        nn.init.normal_(self.thought_queries, std=0.02)
        # External memory arrives from a frozen semantic embedding whose space is
        # not the backbone latent space. A zero-initialised residual alignment
        # keeps the pretrained behaviour at step 0 while giving the model a
        # trainable way to make percepts readable inside the Display/Thought
        # cross-attention. Without it the frozen encoding cannot be mapped onto
        # the latent space by the attention alone.
        self.percept_alignment = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        nn.init.zeros_(self.percept_alignment[2].weight)
        nn.init.zeros_(self.percept_alignment[2].bias)

    def _align_external(self, value: Tensor) -> Tensor:
        """Pass external memory through unchanged.

        A learned residual projection used to sit here to bridge the frozen text
        embedding into the backbone space. It helped when percepts were single
        pooled vectors, but with token-grid percepts the raw embeddings already
        carry the value: two different numbers differ by 1.20x the embedding norm,
        while the trained projection cut that contrast to 0.52x and the Display
        could no longer tell 8659 from 1234. Token embeddings reach the
        cross-attention unmodified; the projection is kept only so older
        checkpoints still load.
        """
        return value

    def _display_gate_value(self, percept_evidence: Tensor) -> Tensor:
        """Scale the Display residual by a gate that only learns from percept rows.

        ``display_gate`` is a single shared scalar, but most training transitions
        carry no percept.  Those rows only add noise through the residual, so the
        loss drives the shared scalar -- and with it the residual itself -- towards
        zero, and the model ends up unable to read any observation at all.

        Keep the scalar's gradient attached only to rows that actually hold external
        evidence, so a majority of percept-free transitions can no longer close the
        door on the percept path.
        """

        gate = torch.sigmoid(self.display_gate)
        # A floor keeps the percept pathway from collapsing: once the residual is
        # switched off, it can never receive the gradient that would make it useful
        # again, so a closed gate is a one-way door rather than a learned trade-off.
        # The floor is low enough to stay harmless where no evidence exists (those
        # rows are already gated to zero by ``gate``) but keeps the residual alive
        # long enough to learn.
        floor = torch.sigmoid(self.display_gate.new_tensor(DISPLAY_GATE_FLOOR_LOGIT))
        gate = floor + (1.0 - floor) * gate
        if not self.training:
            return gate
        has_percept = percept_evidence.to(dtype=gate.dtype).amax().detach()
        # ``gate`` still carries gradient, but only via the percept rows; for a batch
        # with no percept at all the value is used detached.
        return torch.where(
            has_percept > 0.0,
            gate,
            gate.detach(),
        )

    @staticmethod
    def _keys(
        padding_mask: Tensor | None, reference: Tensor
    ) -> Tensor:
        if padding_mask is None:
            return torch.ones(reference.shape[:2], device=reference.device, dtype=torch.bool)
        return ~padding_mask.to(device=reference.device, dtype=torch.bool)

    @staticmethod
    def _percept_restrictions(
        mask: Tensor | None,
        *,
        batch_size: int,
        query_length: int,
        memory_length: int,
        device: torch.device,
    ) -> Tensor | None:
        if mask is None:
            return None
        expected = (batch_size, query_length, memory_length)
        if mask.shape != expected:
            raise ValueError(f"percept routing mask must have shape {expected}")
        return mask.to(device=device, dtype=torch.bool)

    def _native_hidden(
        self, adapter: nn.Module, ids: Tensor, keys: Tensor, batch: CIDTensorBatch
    ) -> tuple[Tensor, Tensor | None]:
        decoder = adapter.hidden_backbone()
        if adapter.backbone_family in AR_CID_MODEL_TYPES:
            hidden = bidirectional_ar_hidden_states(
                decoder,
                inputs_embeds=adapter.input_embeddings(ids),
                attention_mask=keys,
                position_ids=keys.long().cumsum(dim=1).sub(1).clamp_min(0),
            )
            return hidden, None
        for attention in adapter._llada_moe_attention_modules:
            attention._cid_key_padding_mask = keys
        router_enabled = adapter._router_aux_loss_enabled
        if router_enabled:
            adapter._captured_router_logits.clear()
            adapter._capture_router_logits = True
        try:
            kwargs: dict[str, object] = dict(
                inputs_embeds=adapter.input_embeddings(ids),
                attention_mask=keys,
                position_ids=keys.long().cumsum(dim=1).sub(1).clamp_min(0),
                return_dict=True,
            )
            if router_enabled:
                kwargs["output_router_logits"] = True
            output = decoder(**kwargs)
        finally:
            adapter._capture_router_logits = False
            for attention in adapter._llada_moe_attention_modules:
                attention._cid_key_padding_mask = None
        auxiliary = None
        if router_enabled:
            from cid.model.illada import _moe_load_balancing_loss

            router_logits = (
                tuple(adapter._captured_router_logits)
                if adapter._captured_router_logits
                else getattr(output, "router_logits", None)
            )
            router_keys = keys
            if batch.sample_mask is not None:
                router_keys = keys & batch.sample_mask[:, None].to(
                    device=keys.device, dtype=torch.bool
                )
            balance = _moe_load_balancing_loss(
                router_logits,
                num_experts=int(adapter.backbone.config.num_experts),
                top_k=int(adapter.backbone.config.num_experts_per_tok),
                attention_mask=router_keys,
            )
            if balance is not None:
                auxiliary = balance * adapter.router_aux_loss_coef
        return output.last_hidden_state, auxiliary

    def forward(self, adapter: nn.Module, batch: CIDTensorBatch) -> CIDTensorOutput:
        batch_size, slots, prompt_length, display_length = adapter._validate_batch(batch)
        dtype = adapter.input_embeddings.weight.dtype
        device = batch.display_ids.device
        prompt_keys = self._keys(batch.prompt_padding_mask, batch.prompt_ids)
        display_keys = self._keys(batch.display_padding_mask, batch.display_ids)
        native_protocol = adapter.config.backbone_protocol == "lfm-native"
        if native_protocol:
            # In packed Stage A/B microbatches the logical EOS is the final
            # unpadded position for each example. Exclude it from native
            # attention even when other samples have a larger Display window.
            lengths = display_keys.long().sum(dim=1) - 1
            if not bool(
                batch.display_ids.gather(1, lengths[:, None])
                .eq(adapter.eos_token_id).all()
            ):
                raise ValueError("lfm-native requires logical EOS at each Display end")
            display_keys = display_keys & ~batch.display_ids.eq(adapter.eos_token_id)
        keys = torch.cat((prompt_keys, display_keys), dim=1)
        token_ids = torch.cat(
            (batch.prompt_ids, adapter.backbone_display_ids(batch.display_ids)), dim=1
        )
        # Splice observed percept tokens into the backbone sequence between prompt
        # and Display. A value handed to the parallel cross-attention was never
        # reproduced, while the same value in the prompt is copied exactly, so the
        # backbone's self-attention is the path that actually reads it. The segment
        # is only present when an observation exists, which keeps ordinary
        # prompt-only behaviour byte-identical to the pretrained model.
        percept_sequence_length = 0
        percept_seq = getattr(batch, "percept_sequence_ids", None)
        if percept_seq is not None and percept_seq.shape[1]:
            percept_sequence_length = int(percept_seq.shape[1])
            seq_mask = getattr(batch, "percept_sequence_mask", None)
            if seq_mask is None:
                seq_mask = percept_seq.ne(adapter.eos_token_id)
            seq_keys = seq_mask.bool()
            token_ids = torch.cat(
                (token_ids[:, :prompt_length], percept_seq.to(token_ids.dtype),
                 token_ids[:, prompt_length:]),
                dim=1,
            )
            keys = torch.cat(
                (keys[:, :prompt_length], seq_keys.to(keys.dtype), keys[:, prompt_length:]),
                dim=1,
            )
        # CID keeps a logical terminal EOS, but the original LFM diffusion
        # model never sees this sentinel. Drop it before native inference so
        # the remaining MASK window exactly matches the pretrained protocol.
        if native_protocol:
            token_ids = token_ids[:, :-1]
        native_keys = keys[:, :-1] if native_protocol else keys
        hidden, auxiliary = self._native_hidden(adapter, token_ids, native_keys, batch)
        if native_protocol:
            hidden = torch.cat(
                (hidden, hidden.new_zeros((batch_size, 1, hidden.shape[-1]))), dim=1
            )
        y_native = hidden[:, prompt_length + percept_sequence_length:, :]
        thought = batch.thought_semantic.to(dtype=dtype)
        occupancy = batch.slot_occupancy.to(dtype=dtype).clamp(0.0, 1.0)
        lifecycle = (
            batch.lifecycle_features.to(dtype=dtype)
            if batch.lifecycle_features is not None
            else torch.zeros(
                batch_size, slots, adapter.config.num_lifecycles, device=device, dtype=dtype
            )
        )
        neural_occupancy = live_slot_occupancy(occupancy, lifecycle)
        thought_query = (
            self.thought_queries[None, :slots].to(dtype=dtype)
            + thought * neural_occupancy
            + adapter.role_projection(batch.role_features.to(dtype=dtype)) * neural_occupancy
            + adapter.lifecycle_projection(lifecycle) * neural_occupancy
            + adapter.scalar_projection(
                torch.cat(
                    (batch.uncertainty.to(dtype=dtype), batch.local_noise.to(dtype=dtype)),
                    dim=-1,
                )
            ) * neural_occupancy
        )

        memories: list[Tensor] = [hidden]
        memory_keys: list[Tensor] = [keys]
        for kind in ("source", "fact", "percept"):
            value = getattr(batch, f"{kind}_memory").to(dtype=dtype)
            if value.shape[1]:
                memories.append(self._align_external(value))
                memory_keys.append(
                    self._keys(getattr(batch, f"{kind}_padding_mask"), value)
                )
        control_memory = torch.cat(memories, dim=1)
        control_keys = torch.cat(memory_keys, dim=1)
        control_mask = torch.zeros(
            (batch_size, slots, control_memory.shape[1]),
            device=device, dtype=torch.bool,
        )
        if batch.percept_memory.shape[1]:
            percept_mask = self._percept_restrictions(
                batch.percept_thought_mask,
                batch_size=batch_size, query_length=slots,
                memory_length=batch.percept_memory.shape[1], device=device,
            )
            if percept_mask is not None:
                control_mask[:, :, -batch.percept_memory.shape[1]:] = ~percept_mask
        t_delta, _ = self.control_attention(
            thought_query,
            control_memory, control_memory,
            key_padding_mask=~control_keys,
            attn_mask=control_mask.repeat_interleave(self.num_heads, dim=0),
            need_weights=False,
        )
        t_hidden = self.control_norm(
            thought_query + torch.sigmoid(self.control_gate) * t_delta
        )
        # All CID control and lifecycle semantics continue through the original
        # heads, including allocation, need binding, revision and convergence.
        # The initial evaluation supplies the updated semantic Thought state.
        base_logits = adapter.output_embeddings(y_native)
        first = adapter.output_heads(
            base_thought=thought, thought_hidden=t_hidden,
            thought_occupancy=neural_occupancy,
            display_hidden=y_native, display_logits=base_logits,
            source_memory=self._align_external(batch.source_memory.to(dtype=dtype)),
            source_padding_mask=batch.source_padding_mask,
        )

        # Use exactly the materializer's prefix allocation decision. Newly
        # allocated cells are eligible to influence Display in *this* update.
        # No source or tool call is required for the cognitive transition.
        newly_allocated = prefix_allocation_mask(
            occupancy.squeeze(-1).bool(),
            first.allocation_logits.detach(),
            threshold=adapter.config.identity_allocation_threshold,
            max_allocations=adapter.config.identity_max_allocations_per_step,
        )
        active_thought = neural_occupancy.squeeze(-1).bool() | newly_allocated
        fallback_thought = torch.zeros_like(active_thought)
        fallback_thought[:, 0] = True
        thought_keys = torch.where(
            active_thought.any(dim=1, keepdim=True),
            active_thought, fallback_thought,
        )
        display_memories: list[Tensor] = [
            t_hidden + first.thought_semantic.to(dtype=dtype)
        ]
        display_keys_list: list[Tensor] = [thought_keys]
        base_evidence = (
            neural_occupancy.squeeze(-1).bool().any(dim=1)
            if native_protocol else active_thought.any(dim=1)
        )
        percept_evidence = torch.zeros(
            (batch_size, display_length), device=device, dtype=torch.bool,
        )
        external_evidence = torch.zeros(batch_size, device=device, dtype=torch.bool)
        for kind in ("source", "fact", "percept"):
            value = getattr(batch, f"{kind}_memory").to(dtype=dtype)
            if value.shape[1]:
                valid = self._keys(getattr(batch, f"{kind}_padding_mask"), value)
                external_evidence |= valid.any(dim=1)
                display_memories.append(self._align_external(value))
                display_keys_list.append(valid)
                if kind == "percept":
                    targets = self._percept_restrictions(
                        batch.percept_display_mask,
                        batch_size=batch_size, query_length=display_length,
                        memory_length=value.shape[1], device=device,
                    )
                    if targets is None:
                        percept_evidence = valid.any(dim=1, keepdim=True).expand(
                            -1, display_length
                        )
                    else:
                        percept_evidence = (targets & valid[:, None, :]).any(dim=-1)
                else:
                    base_evidence = base_evidence | valid.any(dim=1)
        content = torch.cat(display_memories, dim=1)
        content_keys = torch.cat(display_keys_list, dim=1)
        display_mask = torch.zeros(
            (batch_size, display_length, content.shape[1]),
            device=device, dtype=torch.bool,
        )
        if batch.percept_memory.shape[1]:
            percept_mask = self._percept_restrictions(
                batch.percept_display_mask,
                batch_size=batch_size, query_length=display_length,
                memory_length=batch.percept_memory.shape[1], device=device,
            )
            if percept_mask is not None:
                display_mask[:, :, -batch.percept_memory.shape[1]:] = ~percept_mask
        # The diffusion timestep influences only the context correction,
        # never the native masked-LM input distribution.
        display_query = (
            y_native + self.display_noise_condition(batch.display_noise.to(dtype=dtype))
        )
        y_delta, _ = self.display_attention(
            display_query, content, content,
            key_padding_mask=~content_keys,
            attn_mask=display_mask.repeat_interleave(self.num_heads, dim=0),
            need_weights=False,
        )
        active_positions = base_evidence[:, None] | percept_evidence
        gate = active_positions.to(dtype=dtype).unsqueeze(-1)
        if self.training and adapter.config.backbone_protocol != "lfm-native":
            # Legacy CID format permits differentiable same-step allocation.
            # Native CID only uses a newly allocated Thought on the next
            # iteration; letting a neutral language-only Display loss backprop
            # through allocation here gives a gradient with no forward effect.
            soft_reason = torch.sigmoid(first.allocation_logits.float()).amax(dim=1)
            gate = gate + (
                soft_reason - soft_reason.detach()
            ).to(dtype=dtype).view(batch_size, 1, 1)
        y_hidden = y_native + gate * self._display_gate_value(percept_evidence) * self.display_norm(y_delta)
        logits = adapter.output_embeddings(y_hidden)
        if adapter.stage_c_display is not None:
            # Stage C refines the language model's *native* expression path,
            # while the T/Tool conditional delta stays independently bounded.
            # In the neutral state CID logits equal the adapted native LM.
            logits = logits + adapter.stage_c_display(y_native)
        # The second inexpensive head pass sees the *updated* Display. Tool
        # controls and Thought are updated together within this CID step.
        result = adapter.output_heads(
            base_thought=thought, thought_hidden=t_hidden,
            thought_occupancy=neural_occupancy,
            display_hidden=y_hidden, display_logits=logits,
            source_memory=self._align_external(batch.source_memory.to(dtype=dtype)),
            source_padding_mask=batch.source_padding_mask,
        )
        # Runtime must take at least one more step after creating a Thought
        # cell. Do not clamp the *training* convergence logit: a teacher
        # transition may legitimately allocate a cell at its final step.
        # Forcing -20 there made the positive BCE target unlearnable and
        # severed the gradient to the convergence head.
        if not self.training:
            result.convergence_logits = result.convergence_logits.masked_fill(
                newly_allocated.any(dim=1), -20.0
            )
        if self.training:
            # The frozen native language path is an anchor, not merely an
            # initialization. Penalize excessive changes in hidden space and
            # especially a large EOS logit increase before the current EOS.
            # This regularizer does not constrain Thought cells or tool
            # routing; their task losses can still justify a correction.
            native_norm = y_native.float().norm(dim=-1).detach().clamp_min(1.0)
            shift_ratio = (y_hidden.float() - y_native.float()).norm(dim=-1) / native_norm
            available = display_keys
            eos_id = adapter.eos_token_id
            positions = torch.arange(display_length, device=device)
            boundary = torch.where(
                (batch.display_ids == eos_id).any(dim=1, keepdim=True),
                (batch.display_ids == eos_id).int().argmax(dim=1, keepdim=True),
                torch.full((batch_size, 1), display_length, device=device),
            )
            before_eos = positions[None, :] < boundary
            protected = available & (positions[None, :] <= boundary) & ~percept_evidence
            excess = (shift_ratio - 0.12).relu()
            preserve = (excess.square() * protected).sum() / protected.sum().clamp_min(1)
            eos_mask = before_eos & available & ~percept_evidence
            eos_rise = (
                logits[..., eos_id].float() - base_logits[..., eos_id].float().detach()
                - 1.5
            ).relu()
            eos_preserve = (eos_rise.square() * eos_mask).sum() / eos_mask.sum().clamp_min(1)
            auxiliary = (auxiliary if auxiliary is not None else preserve.new_zeros(()))
            auxiliary = auxiliary + 0.5 * preserve + 0.05 * eos_preserve
            # Preserve the frozen model's *whole-canvas* language distribution,
            # while the answer can match anywhere and external facts can still
            # correct its content. No answer position or termination offset is
            # prescribed by this regularizer.
            # The unconditioned native teacher has not seen external evidence.
            # Matching it after a tool observation penalizes correct answers.
            preserve_mask = display_keys & active_positions & ~external_evidence[:, None]
            if batch.sample_mask is not None:
                preserve_mask = preserve_mask & batch.sample_mask[:, None].bool()
            native_kl = native_language_kl(logits, base_logits, preserve_mask)
            auxiliary = auxiliary + 0.08 * native_kl
        result.auxiliary_loss = auxiliary
        return result
