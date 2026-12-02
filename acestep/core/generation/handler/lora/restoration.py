"""Restore a decoder after removing every PEFT adapter."""

from typing import Any


def restore_peft_base(decoder: Any, state_dict: dict[str, Any]) -> Any:
    """Unload without merging, restore exact base weights and remove adapter metadata.

    Raises:
        RuntimeError: When the backup does not match the unwrapped base model.
    """
    base = decoder.unload()
    base.load_state_dict(state_dict, strict=True)
    if hasattr(base, "peft_config"):
        delattr(base, "peft_config")
    if hasattr(base, "_hf_peft_config_loaded"):
        base._hf_peft_config_loaded = False
    return base
