#!/usr/bin/env python3
"""Create a loadable unified HF artifact from a local Stage A checkpoint and optional Stage C."""

import argparse
import json
from pathlib import Path

import torch

from cid.release_stage_a import export_stage_a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("release_name")
    p.add_argument("--base-model-id", required=True)
    p.add_argument("--backbone-dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--stage-c", type=Path)
    p.add_argument("--expected-stage-a-sha256")
    p.add_argument("--expected-stage-c-sha256")
    a = p.parse_args()
    z = export_stage_a(
        a.checkpoint,
        a.base,
        a.output,
        release_name=a.release_name,
        base_model_id=a.base_model_id,
        backbone_dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
            a.backbone_dtype
        ],
        stage_c=a.stage_c,
        expected_stage_a_sha256=a.expected_stage_a_sha256,
        expected_stage_c_sha256=a.expected_stage_c_sha256,
    )
    print(json.dumps(z, indent=2))


if __name__ == "__main__":
    main()
