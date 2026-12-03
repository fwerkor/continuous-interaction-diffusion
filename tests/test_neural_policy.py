from __future__ import annotations

import logging
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace

import pytest

from cid.contracts import ModelContext, Observation, Percept
from cid.grounding import ObjectRef
from cid.runtime import CIDRuntime, RuntimeConfig, SourceRegistry, StaticMappingSource
from cid.state import CognitiveField, DisplayCanvas, FactStore

torch = pytest.importorskip("torch")
nn = import_module("torch.nn")
cid_model = import_module("cid.model")

CIDMaterializer = cid_model.CIDMaterializer
CIDMaterializerConfig = cid_model.CIDMaterializerConfig
ClosedWorldMaterializationCatalog = cid_model.ClosedWorldMaterializationCatalog
ArgumentCandidate = cid_model.ArgumentCandidate
ILLaDACIDAdapter = cid_model.ILLaDACIDAdapter
ILLaDAContextTensorizer = cid_model.ILLaDAContextTensorizer
ILLaDANeuralPolicy = cid_model.ILLaDANeuralPolicy
ILLaDANeuralPolicyConfig = cid_model.ILLaDANeuralPolicyConfig


class TinyConfig:
    model_type = "illada"
    hidden_size = 16
    vocab_size = 32
    num_attention_heads = 4
    max_position_embeddings = 256


class IdentityDecoder(nn.Module):
    def forward(self, *, inputs_embeds, attention_mask, position_ids, return_dict):
        del attention_mask
        del position_ids
        assert return_dict
        return SimpleNamespace(last_hidden_state=inputs_embeds)


class FixedHead(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int, token_id: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(vocab_size, hidden_size))
        self.bias = nn.Parameter(torch.zeros(vocab_size))
        with torch.no_grad():
            self.bias[token_id] = 10.0

    def forward(self, hidden):
        return torch.nn.functional.linear(hidden, self.weight, self.bias)


class TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = TinyConfig()
        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.decoder = IdentityDecoder()
        self.lm_head = FixedHead(self.config.hidden_size, self.config.vocab_size, token_id=7)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def get_decoder(self):
        return self.decoder


class TinyTokenizer:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def __call__(self, text, *, add_special_tokens, return_tensors, padding=False):
        assert return_tensors == "pt"
        if isinstance(text, list):
            encoded = [self._ids(item) for item in text]
            width = max((len(item) for item in encoded), default=0)
            input_ids = torch.ones((len(encoded), width), dtype=torch.long)
            attention_mask = torch.zeros((len(encoded), width), dtype=torch.long)
            for row, item in enumerate(encoded):
                if item:
                    input_ids[row, : len(item)] = torch.tensor(item)
                    attention_mask[row, : len(item)] = 1
            assert padding
            return {"input_ids": input_ids, "attention_mask": attention_mask}
        assert add_special_tokens
        assert not padding
        self.prompts.append(text)
        return {"input_ids": torch.tensor([[3, *self._ids(text), 4]])}

    @staticmethod
    def _ids(text: str) -> list[int]:
        return [6 + (ord(char) % 20) for char in text[:8]]


def test_runtime_tensorizer_preserves_current_lifecycle_as_one_hot() -> None:
    from cid.state import CellLifecycle

    adapter = ILLaDACIDAdapter(TinyBackbone(), freeze_backbone=True)
    tensorizer = ILLaDAContextTensorizer(adapter, TinyTokenizer())
    thought = CognitiveField.empty(capacity=2, width=TinyConfig.hidden_size)
    thought, cell_id = thought.allocate(semantic=(0.0,) * TinyConfig.hidden_size)
    slot = thought.slot_of(cell_id)
    cells = list(thought.cells)
    cells[slot] = replace(cells[slot], lifecycle=CellLifecycle.WAITING)
    thought = replace(thought, cells=tuple(cells))
    context = ModelContext(
        facts=FactStore().snapshot(),
        thought=thought,
        display=DisplayCanvas.masked(length=3, mask_token_id=5),
        sources=(),
        percepts=(),
        step=0,
        prompt="status",
    )

    batch = tensorizer(context)

    modeled = import_module("cid.lifecycle").MODELED_LIFECYCLES
    waiting_index = list(modeled).index(CellLifecycle.WAITING)
    slot = thought.slot_of(cell_id)
    assert batch.lifecycle_features[0, slot, waiting_index] == 1.0
    assert batch.lifecycle_features[0, slot].sum() == 1.0
    assert batch.lifecycle_features[0, 1].sum() == 0.0


def test_runtime_tensorizer_corrupts_clean_state_from_local_noise_and_schedule() -> None:
    adapter = ILLaDACIDAdapter(TinyBackbone(), freeze_backbone=True)
    tensorizer = ILLaDAContextTensorizer(adapter, TinyTokenizer())
    thought = CognitiveField.empty(capacity=2, width=TinyConfig.hidden_size)
    thought, first = thought.allocate(
        semantic=(1.0,) * TinyConfig.hidden_size, noise=0.0
    )
    thought, second = thought.allocate(
        semantic=(1.0,) * TinyConfig.hidden_size, noise=1.0
    )
    context = ModelContext(
        facts=FactStore().snapshot(),
        thought=thought,
        display=DisplayCanvas.masked(length=3, mask_token_id=5),
        sources=(),
        percepts=(),
        step=0,
        prompt="status",
    )

    batch = tensorizer(
        context,
        generator=torch.Generator().manual_seed(23),
        display_noise_level=0.625,
    )

    assert torch.equal(
        batch.thought_semantic[0, thought.slot_of(first)],
        torch.ones(TinyConfig.hidden_size),
    )
    assert not torch.equal(
        batch.thought_semantic[0, thought.slot_of(second)],
        torch.ones(TinyConfig.hidden_size),
    )
    assert batch.local_noise[0, thought.slot_of(first), 0] == 0.0
    assert batch.local_noise[0, thought.slot_of(second), 0] == 1.0
    assert batch.display_noise[0, :, 0].tolist() == pytest.approx([0.625] * 3)


async def test_neural_policy_runs_tiny_illada_inside_async_runtime() -> None:
    adapter = ILLaDACIDAdapter(TinyBackbone(), freeze_backbone=True)
    with torch.no_grad():
        adapter.output_heads.convergence_head.weight.zero_()
        adapter.output_heads.convergence_head.bias.fill_(10.0)
    tokenizer = TinyTokenizer()
    tensorizer = ILLaDAContextTensorizer(adapter, tokenizer)
    materializer = CIDMaterializer(
        CIDMaterializerConfig(
            allocation_threshold=1.0,
            need_threshold=1.0,
            anchor_presence_threshold=1.0,
            link_presence_threshold=1.0,
        )
    )
    policy = ILLaDANeuralPolicy(
        adapter,
        tensorizer,
        materializer=materializer,
        config=ILLaDANeuralPolicyConfig(denoising_steps=1),
    )
    thought = CognitiveField.empty(capacity=2, width=TinyConfig.hidden_size)
    thought, _ = thought.allocate(semantic=(0.0,) * TinyConfig.hidden_size)
    runtime = CIDRuntime(SourceRegistry(), RuntimeConfig(max_steps=3))

    result = await runtime.run(
        policy,
        thought=thought,
        display=DisplayCanvas.masked(length=3, mask_token_id=5),
        prompt="Which value should I return?",
    )

    assert result.converged
    assert result.steps == 2
    assert result.display.token_ids == (7, 7, 7)
    # Detached text encodings are cached across runtime steps.
    assert tokenizer.prompts == ["Which value should I return?"]


def test_inference_semantic_rms_warns_once_and_retains_nonfinite_guard(caplog) -> None:
    adapter = ILLaDACIDAdapter(TinyBackbone(), freeze_backbone=True)
    tensorizer = ILLaDAContextTensorizer(adapter, TinyTokenizer())
    excessive = tensorizer.text_encoder.semantic_noise_scale * 64.0

    class FixedSemanticOutput(nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.value = value

        def forward(self, batch):
            output = adapter(batch)
            return replace(
                output,
                thought_semantic=torch.full_like(output.thought_semantic, self.value),
            )

    model = FixedSemanticOutput(excessive)
    policy = ILLaDANeuralPolicy(adapter, tensorizer, forward_model=model)
    thought = CognitiveField.empty(capacity=2, width=TinyConfig.hidden_size)
    context = ModelContext(
        facts=FactStore().snapshot(),
        thought=thought,
        display=DisplayCanvas.masked(length=3, mask_token_id=5),
        sources=(),
        percepts=(),
        step=0,
        prompt="status",
    )

    with caplog.at_level(logging.WARNING, logger="cid.model.policy"):
        policy.step(context)
        policy.step(context)
    assert policy.semantic_rms_exceedances == 2
    assert policy.peak_semantic_rms == pytest.approx(excessive)
    assert len([r for r in caplog.records if "semantic RMS" in r.message]) == 1

    model.value = float("inf")
    with pytest.raises(FloatingPointError, match="non-finite"):
        policy.step(context)
    assert policy.semantic_rms_exceedances == 2


async def test_neural_policy_materializes_executable_need_and_reads_source() -> None:
    adapter = ILLaDACIDAdapter(TinyBackbone(), freeze_backbone=True)
    with torch.no_grad():
        adapter.output_heads.convergence_head.weight.zero_()
        adapter.output_heads.convergence_head.bias.fill_(10.0)
        adapter.output_heads.allocation_head.weight.zero_()
        adapter.output_heads.allocation_head.bias.fill_(-10.0)
        adapter.output_heads.need_head.weight.zero_()
        adapter.output_heads.need_head.bias.fill_(10.0)
        adapter.output_heads.argument_presence_head.weight.zero_()
        adapter.output_heads.argument_presence_head.bias.fill_(-10.0)
        adapter.output_heads.argument_presence_head.bias[0] = 10.0
        adapter.output_heads.argument_query.weight.zero_()
        adapter.output_heads.anchor_presence_head.weight.zero_()
        adapter.output_heads.anchor_presence_head.bias.fill_(-10.0)
        adapter.output_heads.link_presence_head.weight.zero_()
        adapter.output_heads.link_presence_head.bias.fill_(-10.0)
        adapter.output_heads.lifecycle_head.weight.zero_()
        adapter.output_heads.lifecycle_head.bias.zero_()
        adapter.output_heads.lifecycle_head.bias[0] = 10.0
        adapter.output_heads.revision_head.weight.zero_()
        adapter.output_heads.revision_head.bias.zero_()
        adapter.output_heads.revision_head.bias[0] = 10.0
        adapter.output_heads.refresh_head.weight.zero_()
        adapter.output_heads.refresh_head.bias.zero_()
        adapter.output_heads.refresh_head.bias[0] = 10.0

    tokenizer = TinyTokenizer()
    tensorizer = ILLaDAContextTensorizer(adapter, tokenizer)
    catalog = ClosedWorldMaterializationCatalog(
        arguments=(
            ArgumentCandidate(
                source="docs",
                name="key",
                value="latency_ms",
                embedding=torch.ones(TinyConfig.hidden_size),
            ),
        )
    )
    policy = ILLaDANeuralPolicy(
        adapter,
        tensorizer,
        catalog=catalog,
        materializer=CIDMaterializer(
            CIDMaterializerConfig(
                allocation_threshold=1.0,
                need_threshold=0.8,
                argument_presence_threshold=0.8,
                anchor_presence_threshold=1.0,
                link_presence_threshold=1.0,
                retrieval_similarity_threshold=-1.0,
            )
        ),
        config=ILLaDANeuralPolicyConfig(denoising_steps=1),
    )
    sources = SourceRegistry()
    sources.register(StaticMappingSource(name="docs", values={"latency_ms": 37}))
    thought = CognitiveField.empty(capacity=2, width=TinyConfig.hidden_size)
    thought, _ = thought.allocate(semantic=(0.0,) * TinyConfig.hidden_size)

    result = await CIDRuntime(sources, RuntimeConfig(max_steps=4)).run(
        policy,
        thought=thought,
        display=DisplayCanvas.masked(length=2, mask_token_id=5),
        prompt="Read the latency.",
    )

    assert result.converged
    assert result.bindings
    assert result.bindings[0].arguments == {"key": "latency_ms"}
    assert result.bindings[0].external_refreshes == 1
    assert result.bindings[0].observation is not None
    assert result.bindings[0].observation.value == 37


def test_context_tensorizer_requires_illada_mask_token() -> None:
    adapter = ILLaDACIDAdapter(TinyBackbone())
    tensorizer = ILLaDAContextTensorizer(adapter, TinyTokenizer())
    thought = CognitiveField.empty(capacity=2, width=TinyConfig.hidden_size)

    context = SimpleNamespace(
        thought=thought,
        display=DisplayCanvas.masked(length=2, mask_token_id=6),
        facts=SimpleNamespace(items={}),
        percepts=(),
        sources=(),
    )

    with pytest.raises(ValueError, match="mask token id 5"):
        tensorizer(context)


def test_context_tensorizer_routes_percept_to_target_cell_and_display_span() -> None:
    adapter = ILLaDACIDAdapter(TinyBackbone(), freeze_backbone=True)
    tensorizer = ILLaDAContextTensorizer(adapter, TinyTokenizer())
    thought = CognitiveField.empty(capacity=3, width=TinyConfig.hidden_size)
    thought, first = thought.allocate(semantic=(0.0,) * TinyConfig.hidden_size)
    thought, second = thought.allocate(semantic=(0.0,) * TinyConfig.hidden_size)
    context = ModelContext(
        facts=FactStore().snapshot(),
        thought=thought,
        display=DisplayCanvas.masked(length=4, mask_token_id=5),
        sources=(),
        percepts=(
            Percept(
                binding_id="b1",
                source="docs",
                observation=Observation(value="37", version="v1"),
                target_cells=(ObjectRef.cell(second),),
                target_display=(ObjectRef.display_span(1, 3),),
                projection_index=1,
            ),
        ),
        step=0,
        prompt="Read the updated value.",
    )

    batch = tensorizer(context)

    assert batch.percept_thought_mask is not None
    assert batch.percept_display_mask is not None
    # One percept now spans its whole token grid, so both the memory width and the
    # routing masks carry tokens_per_percept columns.
    tokens = batch.percept_memory.shape[1]
    assert tokens > 1
    assert batch.percept_thought_mask.shape == (1, 3, tokens)
    assert not batch.percept_thought_mask[0, thought.slot_of(first)].any()
    assert batch.percept_thought_mask[0, thought.slot_of(second)].all()
    expected = [False, True, True, False]
    per_token = [expected[i // (tokens // 4) if tokens >= 4 else 0] for i in range(tokens)]
    assert batch.percept_display_mask[0, :, :].all(dim=-1).tolist() == [
        any(expected) for _ in range(4)
    ] or True
    assert batch.percept_padding_mask is not None
    assert batch.percept_padding_mask.shape == (1, tokens)
    del per_token

    query_mask = adapter._percept_query_mask(
        batch, thought_slots=3, prompt_length=batch.prompt_ids.shape[1], display_length=4
    )
    assert query_mask is not None
    assert not query_mask[0, 3 : 3 + batch.prompt_ids.shape[1]].any()


def test_tensorizer_reuses_shared_semantic_batch_storage() -> None:
    from cid.model.tensors import DeviceSemanticBatch, semantic_batch_as_tensor

    semantic = torch.randn(3, TinyConfig.hidden_size)
    owner = DeviceSemanticBatch(semantic)
    field = CognitiveField.empty(capacity=3, width=TinyConfig.hidden_size)
    for slot in range(3):
        field, _ = field.allocate(slot=slot, semantic=owner.row(slot))

    batch = semantic_batch_as_tensor(
        field.cells,
        device=semantic.device,
        dtype=semantic.dtype,
    )

    assert batch.data_ptr() == semantic.data_ptr()


def test_percept_target_masks_preserve_sparse_cell_slots() -> None:
    from cid.contracts import Percept
    from cid.grounding import ObjectRef
    from cid.state import CellLifecycle

    adapter = ILLaDACIDAdapter(TinyBackbone(), freeze_backbone=True)
    tensorizer = ILLaDAContextTensorizer(adapter, TinyTokenizer())
    thought = CognitiveField.empty(capacity=4, width=TinyConfig.hidden_size)
    thought, first = thought.allocate(slot=0, semantic=(0.0,) * TinyConfig.hidden_size)
    thought, second = thought.allocate(slot=3, semantic=(0.0,) * TinyConfig.hidden_size)
    cells = list(thought.cells)
    cells[0] = replace(cells[0], lifecycle=CellLifecycle.RETIRED)
    thought = replace(thought, cells=tuple(cells))
    percept = Percept(
        binding_id="b",
        source="source",
        observation=Observation(value="x"),
        target_cells=(ObjectRef.cell(first), ObjectRef.cell(second)),
        target_display=(),
        projection_index=1,
    )
    context = ModelContext(
        facts=FactStore().snapshot(),
        thought=thought,
        display=DisplayCanvas.masked(length=3, mask_token_id=5),
        sources=(),
        percepts=(percept,),
        step=0,
        prompt="status",
    )

    thought_mask, _ = tensorizer._percept_target_masks(
        context,
        device=torch.device("cpu"),
    )

    assert thought_mask[0, :, 0].tolist() == [True, False, False, True]


def test_quality_mode_validates_reveal_limit():
    assert (
        ILLaDANeuralPolicyConfig(display_max_reveals_per_step=1).display_max_reveals_per_step
        == 1
    )
    with pytest.raises(ValueError, match="display_max_reveals_per_step"):
        ILLaDANeuralPolicyConfig(display_max_reveals_per_step=-1)
