# Offline Stage B exports

Export a complete FSDP snapshot, not an optimizer shard or an adapter-only checkpoint. Use the code revision matching its adapter configuration.

```sh
python scripts/export_stage_b_hf_release.py CHECKPOINT BASE_MODEL NEW_RELEASE RELEASE_NAME --base-model-id ORIGINAL_BASE_ID
```

Copy NEW_RELEASE as a directory. With compatible PyTorch, Transformers and safetensors installed, a clean process needs no CID package, training checkout, base model, or network:

```python
from transformers import AutoConfig, AutoModel, AutoTokenizer

local = dict(local_files_only=True, trust_remote_code=True)
config = AutoConfig.from_pretrained(release_dir, **local)
tokenizer = AutoTokenizer.from_pretrained(release_dir, **local)
model = AutoModel.from_pretrained(release_dir, **local)
assert tokenizer.mask_token_id == model.cid_adapter.mask_token_id
assert tokenizer.eos_token_id == model.cid_adapter.eos_token_id
```

Only enable trust_remote_code for audited exports. The inference Python files retain their source and use relative imports within each HF artifact. Their availability does not replace the CLI runtime needed for autonomous tool-use benchmarking. Use a separately pinned runtime for that evaluation.

LLaDA-MoE configuration/model code is derived from inclusionAI/LLaDA-MoE-7B-A1B-Base (Apache 2.0). The checkpoint's native vocabulary, MASK, EOS, embedding tying policy and separate semantic snapshot are part of the format and must be checked on reload.

Dense iLLaDA support uses configuration and modeling code from GSAI-ML/iLLaDA-8B-Base at revision a1b5b5f8a31a3854a46205ee584178c04b45ec9a (Apache-2.0; original copyright notices preserved). Model construction uses the tied native LM head and does not register names in the process-global Transformers registry.

## Stage A and Stage C

For a frozen base plus a trained Stage A adapter, supply the **exact original base** and Stage A checkpoint. The exporter verifies the backbone/tokenizer identities and trained parameter set, freezes a copy of the source embedding with its actual semantic pooling and noise scale, and records the backbone dtype. It does not restore an optimizer or claim Stage B training.

```sh
python scripts/export_stage_a_hf_release.py A.pt ORIGINAL_BASE NEW_RELEASE NAME --base-model-id ORIGINAL_ID --backbone-dtype bf16
```

For a trained Stage C Display-only residual, add `--stage-c C.pt --expected-stage-a-sha256 A_SHA --expected-stage-c-sha256 C_SHA`. The residual's rank, scale and both input digests are recorded, and its parameters are included in the unified safetensors. A normal offline AutoModel load or matching `cid.cli benchmark --checkpoint-kind release` instantiates it automatically; do not separately attach the same sidecar. C is not a full-model update. Confirm both digests were selected as a valid pair from the training manifest. Use an untouched final release target; if export fails, discard the incomplete new directory and retry.

If Stage A records a Hub ID and commit, make that precise revision available in the local Hugging Face cache (HF_HUB_CACHE). The supplied base may be the cached snapshot itself or a copy with matching model/config bytes and Python files. No online resolution or branch-name fallback is performed.
