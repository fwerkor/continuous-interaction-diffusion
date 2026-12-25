#!/usr/bin/env python3
"""Export a sharded Stage B checkpoint using the installed CID release contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cid.release import export_stage_b_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Stage B FSDP snapshot directory")
    parser.add_argument("base_model", type=Path, help="Local backbone model directory")
    parser.add_argument("output", type=Path, help="New portable release directory")
    parser.add_argument("release_name")
    parser.add_argument("--base-model-id", default="LiquidAI/LFM2.5-Encoder-350M-Diffusion")
    args = parser.parse_args()
    result = export_stage_b_checkpoint(
        args.checkpoint,
        args.base_model,
        args.output,
        args.release_name,
        base_model_id=args.base_model_id,
    )
    print(json.dumps(result["weights"], indent=2))


if __name__ == "__main__":
    main()
