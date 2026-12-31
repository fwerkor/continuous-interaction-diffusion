from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _launch_arguments(tmp_path: Path, **overrides: str) -> list[str]:
    interpreter = tmp_path / "python"
    interpreter.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['CAPTURE']).write_text(json.dumps({\n"
        "    'argv': sys.argv[1:], 'pythonpath': os.environ['PYTHONPATH'],\n"
        "}))\n"
    )
    interpreter.chmod(0o755)
    output = tmp_path / "arguments.json"
    env = {
        **{key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
        "PYTHON": str(interpreter),
        "CAPTURE": str(output),
        "MODEL": "/models/LFM2.5-Encoder-350M-Diffusion",
        "TRAIN_DATA": "/data/train-v14.jsonl",
        "VAL_DATA": "/data/validation-v14.jsonl",
        "LANGUAGE_DATA": "/data/language-sft-train.jsonl",
        "OUT": "/runs/cid",
        **overrides,
    }
    subprocess.run([str(ROOT / "scripts/train-native-joint.sh")], env=env, check=True)
    result = json.loads(output.read_text())
    assert result["pythonpath"].split(os.pathsep)[0] == str(ROOT / "src")
    return result["argv"]


def _options(arguments: list[str]) -> dict[str, str]:
    return {key: value for key, value in zip(arguments, arguments[1:], strict=False)
            if key.startswith("--")}


def test_native_joint_launcher_defaults_match_current_three_gpu_recipe(tmp_path: Path) -> None:
    arguments = _launch_arguments(tmp_path)
    assert arguments[:4] == [
        "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=3",
    ]
    assert arguments[4:7] == ["-m", "cid.cli", "train-full"]
    options = _options(arguments)
    assert options["--model"] == "/models/LFM2.5-Encoder-350M-Diffusion"
    assert options["--micro-batch-size"] == "1"
    assert options["--target-global-batch-size"] == "36"
    assert options["--checkpoint-every-steps"] == "50"
    assert options["--epochs"] == "3"
    assert options["--teacher-forcing-epochs"] == "1"
    assert options["--rollout-ramp-epochs"] == "2"
    assert options["--display-canvas-tokens"] == "64"
    assert options["--display-canvas-slack-max"] == "1"
    assert options["--display-canvas-slack-limit"] == "256"
    assert options["--thought-tokens"] == "32"
    assert options["--language-sft-token-fraction"] == ".20"


def test_native_joint_launcher_supports_teacher_stage_and_custom_config(tmp_path: Path) -> None:
    config = tmp_path / "experiment.sh"
    config.write_text("GPUS=2\nMICRO_BATCH_SIZE=2\nCHECKPOINT_EVERY_STEPS=25\n")
    arguments = _launch_arguments(
        tmp_path, CID_TRAINING_CONFIG=str(config), EPOCHS="1",
    )
    options = _options(arguments)
    assert arguments[3] == "--nproc-per-node=2"
    assert options["--epochs"] == "1"
    assert options["--micro-batch-size"] == "2"
    assert options["--checkpoint-every-steps"] == "25"
    # Unspecified recipe values still come from the default configuration.
    assert options["--target-global-batch-size"] == "36"
    assert options["--teacher-forcing-epochs"] == "1"
