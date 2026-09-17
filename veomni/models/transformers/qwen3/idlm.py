"""I-DLM training primitives for the Open-dLLM Qwen3 implementation.

The implementation follows the training construction released at
https://github.com/Introspective-Diffusion/I-DLM/tree/a23c1a12ef997c7f3ad616b25bcfb62db39ded68/training
while leaving the project model, data, optimizer, and schedule unchanged.
"""

from dataclasses import dataclass
from typing import List, Optional

import torch

from ....data.constants import IGNORE_INDEX


@dataclass
class IDLMTrainingBatch:
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    attention_mask: torch.Tensor
    noisy_selector: torch.Tensor
    clean_selector: torch.Tensor
    targets: torch.Tensor


def packed_sequence_lengths(position_ids: torch.Tensor) -> List[List[int]]:
    """Return logical sequence lengths encoded by resetting packed position IDs."""
    if position_ids.ndim != 2:
        raise ValueError(f"position_ids must be 2-D, got shape={tuple(position_ids.shape)}")

    result: List[List[int]] = []
    for row in position_ids:
        starts = torch.nonzero(row == 0, as_tuple=False).flatten().tolist()
        if not starts or starts[0] != 0:
            raise ValueError("Each packed row must begin with position_id=0.")
        boundaries = starts + [row.numel()]
        lengths = [right - left for left, right in zip(boundaries[:-1], boundaries[1:])]
        if any(length <= 0 for length in lengths):
            raise ValueError(f"Invalid packed sequence lengths: {lengths}")
        result.append(lengths)
    return result


def shift_labels_for_next_token(labels: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """Apply the Dream/I-DLM one-token shift without crossing packed boundaries."""
    if labels.shape != position_ids.shape:
        raise ValueError("labels and position_ids must have identical shapes.")

    shifted = torch.full_like(labels, IGNORE_INDEX)
    shifted[:, :-1] = labels[:, 1:]
    boundaries = position_ids[:, :-1] >= position_ids[:, 1:]
    shifted[:, :-1].masked_fill_(boundaries, IGNORE_INDEX)
    return shifted


def idlm_single_sequence_attention_mask(
    sequence_length: int,
    block_size: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Build the official strict-causal I-DLM mask for ``[x_t | x_0]``."""
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive.")
    if block_size <= 0:
        raise ValueError("block_size must be positive.")

    indices = torch.arange(2 * sequence_length, device=device)
    query = indices[:, None]
    key = indices[None, :]
    query_is_clean = query >= sequence_length
    key_is_clean = key >= sequence_length
    query_block = torch.where(
        query_is_clean,
        (query - sequence_length) // block_size,
        query // block_size,
    )
    key_block = torch.where(
        key_is_clean,
        (key - sequence_length) // block_size,
        key // block_size,
    )

    noisy_intra_block = (
        (query_block == key_block)
        & ~query_is_clean
        & ~key_is_clean
        & (query >= key)
    )
    noisy_to_previous_clean = (
        (query_block > key_block)
        & ~query_is_clean
        & key_is_clean
    )
    clean_strict_causal = (
        (query >= key)
        & query_is_clean
        & key_is_clean
    )
    return noisy_intra_block | noisy_to_previous_clean | clean_strict_causal


def build_idlm_training_batch(
    clean_input_ids: torch.Tensor,
    clean_labels: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    mask_token_id: int,
    block_size: int,
    pad_to_source_length: Optional[int] = None,
) -> IDLMTrainingBatch:
    """Construct packed ``[fully-masked | clean]`` I-DLM examples.

    Logical samples remain isolated by a block-diagonal attention mask.  The
    returned sequence is interleaved per logical sample, exactly matching the
    upstream packed-data construction.
    """
    if clean_input_ids.shape != clean_labels.shape or clean_input_ids.shape != position_ids.shape:
        raise ValueError("input_ids, labels, and position_ids must have identical shapes.")
    if clean_input_ids.ndim != 2:
        raise ValueError("I-DLM expects 2-D packed tensors.")

    shifted_labels = shift_labels_for_next_token(clean_labels, position_ids)
    lengths_by_row = packed_sequence_lengths(position_ids)
    batch_inputs = []
    batch_positions = []
    batch_targets = []
    batch_noisy_selectors = []
    batch_clean_selectors = []
    batch_attention_masks = []

    for batch_index, lengths in enumerate(lengths_by_row):
        input_parts = []
        position_parts = []
        target_parts = []
        noisy_selector_parts = []
        clean_selector_parts = []
        attention_parts = []
        offset = 0

        for length in lengths:
            clean = clean_input_ids[batch_index, offset : offset + length]
            labels = clean_labels[batch_index, offset : offset + length]
            targets = shifted_labels[batch_index, offset : offset + length]
            positions = position_ids[batch_index, offset : offset + length]
            eligible = labels != IGNORE_INDEX
            noisy = torch.where(eligible, mask_token_id, clean)

            input_parts.append(torch.cat((noisy, clean)))
            position_parts.append(torch.cat((positions, positions)))
            target_parts.append(torch.cat((targets, targets)))
            noisy_selector_parts.append(
                torch.cat(
                    (
                        eligible,
                        torch.zeros(length, dtype=torch.bool, device=clean.device),
                    )
                )
            )
            clean_selector_parts.append(
                torch.cat(
                    (
                        torch.zeros(length, dtype=torch.bool, device=clean.device),
                        targets != IGNORE_INDEX,
                    )
                )
            )
            attention_parts.append(
                idlm_single_sequence_attention_mask(length, block_size, device=clean.device)
            )
            offset += length

        row_inputs = torch.cat(input_parts)
        row_positions = torch.cat(position_parts)
        row_targets = torch.cat(target_parts)
        row_noisy_selector = torch.cat(noisy_selector_parts)
        row_clean_selector = torch.cat(clean_selector_parts)
        row_attention_mask = torch.block_diag(*attention_parts)

        if pad_to_source_length is not None:
            target_length = 2 * pad_to_source_length
            padding_length = target_length - row_inputs.numel()
            if padding_length < 0:
                raise ValueError(
                    f"I-DLM packed length {row_inputs.numel()} exceeds fixed target {target_length}."
                )
            if padding_length:
                row_inputs = torch.cat(
                    (row_inputs, torch.zeros(padding_length, dtype=row_inputs.dtype, device=row_inputs.device))
                )
                row_positions = torch.cat(
                    (
                        row_positions,
                        torch.zeros(padding_length, dtype=row_positions.dtype, device=row_positions.device),
                    )
                )
                row_targets = torch.cat(
                    (
                        row_targets,
                        torch.full(
                            (padding_length,),
                            IGNORE_INDEX,
                            dtype=row_targets.dtype,
                            device=row_targets.device,
                        ),
                    )
                )
                false_padding = torch.zeros(padding_length, dtype=torch.bool, device=row_inputs.device)
                row_noisy_selector = torch.cat((row_noisy_selector, false_padding))
                row_clean_selector = torch.cat((row_clean_selector, false_padding))
                row_attention_mask = torch.block_diag(
                    row_attention_mask,
                    torch.eye(padding_length, dtype=torch.bool, device=row_inputs.device),
                )

        batch_inputs.append(row_inputs)
        batch_positions.append(row_positions)
        batch_targets.append(row_targets)
        batch_noisy_selectors.append(row_noisy_selector)
        batch_clean_selectors.append(row_clean_selector)
        batch_attention_masks.append(row_attention_mask)

    return IDLMTrainingBatch(
        input_ids=torch.stack(batch_inputs),
        position_ids=torch.stack(batch_positions),
        attention_mask=torch.stack(batch_attention_masks),
        noisy_selector=torch.stack(batch_noisy_selectors),
        clean_selector=torch.stack(batch_clean_selectors),
        targets=torch.stack(batch_targets),
    )


__all__ = [
    "IDLMTrainingBatch",
    "build_idlm_training_batch",
    "idlm_single_sequence_attention_mask",
    "packed_sequence_lengths",
    "shift_labels_for_next_token",
]
