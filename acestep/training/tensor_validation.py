"""Numerical validation at preprocessing and training boundaries."""

import torch


def finite_conditioning(
    hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Zero ignored padding and reject nonfinite conditioning at valid positions."""
    result = hidden_states.masked_fill(~attention_mask.bool().unsqueeze(-1), 0)
    if not torch.isfinite(result).all().item():
        raise ValueError(
            "Non-finite valid conditioning; regenerate the dataset with a supported precision."
        )
    return result


def validate_training_loss(loss: torch.Tensor) -> None:
    """Reject nonfinite forward losses before backward or a final adapter save."""
    if not torch.isfinite(loss).all().item():
        raise ValueError(
            "Non-finite training loss; check the prepared tensors and training precision."
        )
