"""The native Stage C entry point uses a lexical answer end and a separate sentinel."""

from importlib import import_module

import pytest

torch = pytest.importorskip("torch")
lfm = import_module("test_lfm_adapter")
stage_c = import_module("cid.stage_c")
encoding = import_module("cid.model.encoding")
policy = import_module("cid.model.policy")
state = import_module("cid.state")


class NativeTokenizer:
    chat_template = "native"
    all_special_ids = (2, 7, 16)

    def __len__(self):
        return 64

    def apply_chat_template(self, messages, **kwargs):
        return "[Question]" + messages[0]["content"] + "[Answer]"

    def encode(self, text, *, add_special_tokens=False):
        return ([2] if add_special_tokens else []) + [20 + ord(c) % 32 for c in text]

    def __call__(self, text, *, add_special_tokens=False, return_tensors="pt", padding=False):
        items = [text] if isinstance(text, str) else text
        ids = [self.encode(item, add_special_tokens=add_special_tokens) for item in items]
        width = max(map(len, ids))
        return {
            "input_ids": torch.tensor([row + [0] * (width - len(row)) for row in ids]),
            "attention_mask": torch.tensor([[1] * len(row) + [0] * (width - len(row))
                                            for row in ids]),
        }


@pytest.mark.parametrize("architecture", ["joint", "identity-preserving"])
def test_native_stage_c_forward_grad_and_roundtrip(tmp_path, architecture):
    def build():
        torch.manual_seed(31)
        return lfm.LFMCIDAdapter(
            lfm.TinyLFMBackbone(),
            lfm.ILLaDACIDConfig(
                max_thought_slots=4, max_display_tokens=48, display_canvas_tokens=32,
                interaction_architecture=architecture, backbone_protocol="lfm-native",
            ),
        ).eval()

    adapter = build()
    tokenizer = NativeTokenizer()
    encoder = encoding.ILLaDATextEncoder(adapter, tokenizer)
    tensorizer = policy.ILLaDAContextTensorizer(adapter, tokenizer, text_encoder=encoder)
    module = stage_c.attach_display_adapter(adapter, rank=4)
    stage_c.freeze_for_stage_c(adapter)
    thought = state.CognitiveField.empty(4, adapter.d_model)
    example = stage_c.StageCExample("Hi", "Hello")
    reference = torch.tensor(tokenizer.encode("Hello\n[/Answer]"))
    covered = torch.zeros_like(reference, dtype=torch.bool)
    for seed in range(16):
        batch, labels = stage_c.make_display_batch(
            tensorizer, thought, example, generator=torch.Generator().manual_seed(seed)
        )
        m = labels[0, :len(reference)].ne(-100)
        covered |= m
        actual = batch.display_ids[0, :len(reference)]
        assert torch.equal(torch.where(m, labels[0, :len(reference)], actual), reference)
        assert batch.display_ids[0, -1] == adapter.eos_token_id
        assert labels.eq(adapter.eos_token_id).sum() == 0
        assert labels[0, len(reference):].eq(-100).all()
        assert batch.display_ids[0, len(reference):-1].eq(adapter.mask_token_id).all()
    assert covered.all()  # includes each lexical terminator position
    loss = stage_c.display_sft_loss(adapter, batch, labels)
    loss.backward()
    assert torch.isfinite(loss) and module.up.weight.grad.abs().sum() > 0
    assert all(p.grad is None for n, p in adapter.named_parameters()
               if not n.startswith("stage_c_display."))
    opt = torch.optim.SGD(module.parameters(), lr=0.01)
    opt.step()
    path = tmp_path / "display-only.pt"
    stage_c.save_display_adapter(path, adapter, base_checkpoint="tiny", base_kind="release")
    cold = build()
    stage_c.load_display_adapter(path, cold)
    torch.testing.assert_close(cold(batch).display_logits, adapter(batch).display_logits)
