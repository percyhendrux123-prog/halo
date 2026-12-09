#!/usr/bin/env python3
"""
MoE patch for Gemma-4-26B-A4B evaluation with transformers 5.27.0.

Applies buffer repairs that transformers' meta-device init leaves uninitialized:
- embed_scale for Gemma-lineage scaled embeddings
- per-layer-type RoPE inv_freq for Gemma-4's sliding/global attention layers
"""

import contextlib
import logging
import torch
import torch.nn as nn

try:
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
except ImportError:
    # Fallback for older transformers
    ROPE_INIT_FUNCTIONS = {}

logger = logging.getLogger(__name__)


def _materialized_device(tensor: torch.Tensor | None) -> torch.device:
    """Get tensor's device, or current device if absent or on meta."""
    if tensor is None or tensor.device.type == "meta":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return tensor.device


def _apply_recomputed_rope(
    module: nn.Module,
    prefix: str,
    inv_freq: torch.Tensor,
    scaling: float,
    *,
    mirror_twin: bool,
    create_scaling: bool,
) -> None:
    """Install a recomputed rotary table in fp32."""
    name = f"{prefix}inv_freq"
    inv_freq = inv_freq.float().to(_materialized_device(getattr(module, name, None)))
    persistent = name in module._buffers and name not in module._non_persistent_buffers_set
    module.register_buffer(name, inv_freq, persistent=persistent)
    twin = f"{prefix}original_inv_freq"
    if mirror_twin:
        setattr(module, twin, inv_freq)
    elif hasattr(module, twin):
        setattr(module, twin, inv_freq.clone())
    scaling_name = f"{prefix}attention_scaling"
    if create_scaling or hasattr(module, scaling_name):
        setattr(module, scaling_name, scaling)


def _fix_embed_scale(module: nn.Module, name: str) -> int | None:
    """Fix Gemma-lineage scaled embedding's embed_scale from scalar_embed_scale."""
    if not hasattr(module, "scalar_embed_scale") or "embed_scale" not in module._buffers:
        return None
    embed_scale = torch.tensor(module.scalar_embed_scale, device=_materialized_device(module.weight))
    module.register_buffer("embed_scale", embed_scale, persistent=False)
    logger.debug(f"Fixed embed_scale for {name}: scalar={module.scalar_embed_scale:.4g}")
    return 1


def _fix_per_layer_type_rope(module: nn.Module, module_name: str, layer_type: str, rope_init_fn) -> bool:
    """Recompute one per-layer-type rotary's table."""
    buf_name = f"{layer_type}_inv_freq"
    if getattr(module, buf_name, None) is None:
        return False
    config = module.config
    # Gemma-4 uses per_layer_config for layer-type-resolved view
    with contextlib.suppress(AttributeError, ValueError):
        config = config.per_layer_config[layer_type]
    inv_freq, scaling = rope_init_fn(config, layer_type=layer_type)
    _apply_recomputed_rope(module, f"{layer_type}_", inv_freq, scaling, mirror_twin=False, create_scaling=True)
    logger.debug(f"Fixed {buf_name} for {module_name}")
    return True


def _own_rope_init_fn(module: nn.Module, rope_type: str):
    """The rotary's own compute_<rope_type>_rope_parameters."""
    return getattr(module, f"compute_{rope_type}_rope_parameters", None)


def _resolve_rope_init_fn(module: nn.Module, layer_type: str):
    rope_type = module.rope_type.get(layer_type, "default")
    return _own_rope_init_fn(module, rope_type) or ROPE_INIT_FUNCTIONS[rope_type]


def _fix_gemma4_per_layer_rope(module: nn.Module, name: str) -> int | None:
    """Fix Gemma-4's per-layer-type RoPE (sliding and global attention)."""
    if not (hasattr(module, "rope_init_fns") or (hasattr(module, "layer_types") and isinstance(getattr(module, "rope_type", None), dict))):
        return None
    if getattr(module, "config", None) is None:
        return None

    count = 0
    if hasattr(module, "rope_init_fns"):
        init_fns = module.rope_init_fns.items()
    elif hasattr(module, "layer_types") and isinstance(getattr(module, "rope_type", None), dict):
        init_fns = ((layer_type, _resolve_rope_init_fn(module, layer_type)) for layer_type in module.layer_types)
    else:
        return None

    for layer_type, fn in init_fns:
        if _fix_per_layer_type_rope(module, name, layer_type, fn):
            count += 1
    return count if count > 0 else None


def apply_moe_patch(model: nn.Module) -> None:
    """
    Apply MoE-specific buffer repairs for Gemma-4-26B-A4B.

    Call this after loading the model with transformers 5.27.0+.
    Fixes:
    - embed_scale for scaled embeddings
    - per-layer-type RoPE inv_freq for sliding/global attention layers
    """
    import contextlib  # local import to avoid top-level dependency

    logger.info("Applying MoE patch for Gemma-4...")
    fixed_embed = 0
    fixed_rope = 0

    for name, module in model.named_modules():
        # Fix embed_scale for Gemma-lineage embeddings
        fixed = _fix_embed_scale(module, name)
        if fixed:
            fixed_embed += fixed

        # Fix per-layer-type RoPE for Gemma-4
        fixed = _fix_gemma4_per_layer_rope(module, name)
        if fixed:
            fixed_rope += fixed

    if fixed_embed or fixed_rope:
        logger.info(f"MoE patch applied: {fixed_embed} embed_scale, {fixed_rope} RoPE buffers fixed")
    else:
        logger.info("MoE patch: no buffers needed fixing (may already be initialized)")


# Backwards compatibility: allow importing as a callable
patch_model = apply_moe_patch
