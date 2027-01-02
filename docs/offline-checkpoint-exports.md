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
