"""Ship HF-native relative modules without depending on an installed CID checkout.

Transformers' local dynamic-module cache copies only direct relative imports.
Keep the inference closure in the generated entrypoints' import manifest; no
sys.path mutation, global package aliases, installs or plugin code execution.
"""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path


def _flat(name: str) -> str:
    return name.replace(".", "__")


def write_portable_modules(destination: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    queue = ["cid.model.huggingface"]
    sources: dict[str, str] = {}
    while queue:
        name = queue.pop()
        if name in sources:
            continue
        path = root.joinpath(*name.split(".")).with_suffix(".py")
        source = path.read_text(encoding="utf-8")
        lines = source.splitlines(keepends=True)
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if isinstance(node, ast.Import) and any(
                n.name == "cid" or n.name.startswith("cid.") for n in node.names
            ):
                raise ValueError(f"unsupported absolute CID package import in {name}")
            if not isinstance(node, ast.ImportFrom):
                continue
            target = node.module or ""
            if node.level:
                target = importlib.util.resolve_name(
                    "." * node.level + target, name.rpartition(".")[0]
                )
            if not target.startswith("cid."):
                continue
            offset = node.lineno - 1
            # Rewrite the import path only. Preserve audited source, comments and line numbers.
            pattern = (
                r"\bfrom\s+"
                + re.escape("." * node.level + (node.module or ""))
                + r"(?=\s+import\b)"
            )
            lines[offset], n = re.subn(pattern, "from ." + _flat(target), lines[offset], count=1)
            if n != 1:
                raise ValueError(f"could not relocate {target} in {name}:{node.lineno}")
            queue.append(target)
        sources[name] = "".join(lines)
    for name, source in sorted(sources.items()):
        (destination / (_flat(name) + ".py")).write_text(source, encoding="utf-8")
    # HF Local/HF Hub both see the whole closure; no module except the actual root
    # is eagerly imported at runtime. Keep config/model classes in the same namespace.
    manifest = "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n" + "".join(
        f"    from .{_flat(name)} import __name__ as _module\n" for name in sorted(sources)
    )
    for filename, cls in (("configuration_cid.py", "CIDConfig"), ("modeling_cid.py", "CIDModel")):
        (destination / filename).write_text(
            manifest + f"\nfrom .cid__model__huggingface import {cls}\n\n__all__ = ['{cls}']\n",
            encoding="utf-8",
        )
