"""Native Display training corruption, independent of inference canvas length."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def corrupt_native_reference(
    reference: Tensor,
    canvas: Tensor,
    *,
    mask_id: int,
    eos_id: int,
    timestep: float,
    generator: torch.Generator | None,
    alternative: Tensor | None = None,
    denoising_steps: int = 8,
) -> tuple[Tensor, Tensor, float]:
    """Mask a complete reference, leaving the latent tail unresolved."""
    if reference.ndim != 2 or reference.shape[0] != 1:
        raise ValueError("native reference must be a single nonempty row")
    width = reference.shape[1]
    if not 0 < width < canvas.shape[1]:
        raise ValueError("native reference must fit before transport EOS")
    if denoising_steps < 1:
        raise ValueError("denoising_steps must be positive")
    if not 0 < timestep <= 1:
        raise ValueError("native corruption timestep must be in (0, 1]")
    ids = torch.full_like(canvas, mask_id)
    ids[:, -1] = eos_id
    labels = torch.full_like(canvas, -100)
    if alternative is not None:
        if alternative.ndim != 2 or alternative.shape[0] != 1:
            raise ValueError("alternative must be a single reference row")
        other_width = alternative.shape[1]
        pair_width = max(width, other_width)
        if other_width <= 0 or pair_width >= canvas.shape[1]:
            raise ValueError("both native references must fit before transport EOS")
        overlap = min(width, other_width)
        # Use symmetric geometry and random draws for both branches. Positions
        # outside their overlap are never visible, even for unequal lengths.
        common = torch.zeros((1, pair_width), device=reference.device, dtype=torch.bool)
        common[:, :overlap] = reference[:, :overlap].eq(alternative[:, :overlap])
        hidden_pair = ~common
        if timestep == 1.0:
            hidden_pair.fill_(True)
        elif bool(torch.rand((), device=reference.device, generator=generator) < 0.5):
            # Pure shared-context contrast: only answer-dependent positions
            # remain masked, except when a shorter branch is an exact prefix.
            if not bool(hidden_pair[:, :overlap].any()):
                chosen = torch.randint(overlap, (), device=reference.device, generator=generator)
                hidden_pair[0, chosen] = True
        else:
            hidden_pair |= (
                torch.rand(common.shape, device=reference.device, generator=generator) < timestep
            )
        # Both references must have a supervised token. Choose from the shared
        # overlap if all masked positions are outside one branch.
        if not bool(hidden_pair[:, :overlap].any()):
            chosen = torch.randint(overlap, (), device=reference.device, generator=generator)
            hidden_pair[0, chosen] = True
        hidden = hidden_pair[:, :width]
        timestep = (
            min(
                denoising_steps,
                max(1, math.ceil(float(hidden_pair.float().mean()) * denoising_steps)),
            )
            / denoising_steps
        )
    else:
        hidden = (
            torch.rand(reference.shape, device=reference.device, generator=generator) < timestep
        )
    if not bool(hidden.any()):
        chosen = torch.randint(width, (), device=reference.device, generator=generator)
        hidden[0, chosen] = True
    ids[:, :width] = torch.where(hidden, mask_id, reference)
    labels[:, :width] = torch.where(hidden, reference, -100)
    return ids, labels, timestep
