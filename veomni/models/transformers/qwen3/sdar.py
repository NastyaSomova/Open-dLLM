"""SDAR training primitives for the Open-dLLM Qwen3 implementation.

The method mechanics follow JetAstra/SDAR commit
4c2749ba103448f45520e8411533710a1e66574d.  Project-level model, data,
optimizer, and scheduler controls remain unchanged.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from ....data.constants import IGNORE_INDEX


@dataclass
class SDARTrainingBatch:
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    attention_mask: torch.Tensor
    loss_selector: torch.Tensor
    targets: torch.Tensor
    mask_probabilities: torch.Tensor
    eligible_token_count: torch.Tensor


def packed_sequence_lengths(position_ids: torch.Tensor) -> List[List[int]]:
    """Return logical sequence lengths encoded by resets in packed positions."""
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


def forward_add_noise_packed(
    input_ids: torch.Tensor,
    lengths_by_row: List[List[int]],
    prompt_mask: torch.Tensor,
    *,
    mask_token_id: int,
    eps: float = 1e-3,
    max_tries: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the released per-logical-sample SDAR masking process."""
    if input_ids.ndim != 2 or input_ids.shape != prompt_mask.shape:
        raise ValueError("input_ids and prompt_mask must be identically shaped 2-D tensors.")
    if len(lengths_by_row) != input_ids.size(0):
        raise ValueError("Packed length metadata must contain one entry per batch row.")
    if not 0 < eps < 1:
        raise ValueError("eps must be strictly between zero and one.")

    noisy_rows = []
    masked_rows = []
    selected_probabilities = []
    for row_index, lengths in enumerate(lengths_by_row):
        if sum(lengths) != input_ids.size(1):
            raise ValueError("Packed logical lengths must sum to the physical row width.")

        current_ids = input_ids[row_index : row_index + 1]
        eligible = ~prompt_mask[row_index : row_index + 1]
        if not eligible.any():
            noisy_rows.append(current_ids)
            masked_rows.append(torch.zeros_like(eligible))
            continue

        masked = torch.zeros_like(eligible)
        probabilities = None
        lengths_tensor = torch.tensor(lengths, device=input_ids.device, dtype=torch.long)
        for _ in range(max_tries):
            noise_time = torch.rand(len(lengths), device=input_ids.device)
            sample_probabilities = (1 - eps) * noise_time + eps
            probabilities = torch.repeat_interleave(sample_probabilities, lengths_tensor).unsqueeze(0)
            masked = (torch.rand_like(probabilities) < probabilities) & eligible
            if masked.any():
                break

        if not masked.any():
            eligible_indices = torch.nonzero(eligible.squeeze(0), as_tuple=True)[0]
            choice = torch.randint(0, eligible_indices.numel(), (1,), device=input_ids.device)
            masked[0, eligible_indices[choice]] = True

        noisy_rows.append(torch.where(masked, mask_token_id, current_ids))
        masked_rows.append(masked)
        selected_probabilities.append(probabilities[masked])

    noisy_input_ids = torch.cat(noisy_rows, dim=0)
    masked_indices = torch.cat(masked_rows, dim=0)
    if selected_probabilities:
        p_mask = torch.cat(selected_probabilities)
    else:
        p_mask = torch.empty(0, device=input_ids.device, dtype=torch.float32)
    return noisy_input_ids, masked_indices, p_mask


def sdar_single_sequence_attention_mask(
    sequence_length: int,
    block_size: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Build the released SDAR mask for one interleaved ``[x_t | x_0]`` sample."""
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive.")
    if block_size <= 0:
        raise ValueError("block_size must be positive.")

    indices = torch.arange(2 * sequence_length, device=device)
    query = indices[:, None]
    key = indices[None, :]
    query_is_clean = query >= sequence_length
    key_is_clean = key >= sequence_length
    query_block = torch.where(query_is_clean, (query - sequence_length) // block_size, query // block_size)
    key_block = torch.where(key_is_clean, (key - sequence_length) // block_size, key // block_size)

    block_diagonal = (query_block == key_block) & (query_is_clean == key_is_clean)
    noisy_to_previous_clean = (query_block > key_block) & ~query_is_clean & key_is_clean
    clean_block_causal = (query_block >= key_block) & query_is_clean & key_is_clean
    return block_diagonal | noisy_to_previous_clean | clean_block_causal


def build_sdar_training_batch(
    clean_input_ids: torch.Tensor,
    clean_labels: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    mask_token_id: int,
    block_size: int = 4,
    eps: float = 1e-3,
    pad_to_source_length: Optional[int] = None,
) -> SDARTrainingBatch:
    """Construct packed SDAR ``[x_t | x_0]`` examples and loss metadata."""
    if clean_input_ids.shape != clean_labels.shape or clean_input_ids.shape != position_ids.shape:
        raise ValueError("input_ids, labels, and position_ids must have identical shapes.")
    if clean_input_ids.ndim != 2:
        raise ValueError("SDAR expects 2-D packed tensors.")

    lengths_by_row = packed_sequence_lengths(position_ids)
    prompt_mask = clean_labels == IGNORE_INDEX
    noisy_input_ids, masked_indices, mask_probabilities = forward_add_noise_packed(
        clean_input_ids,
        lengths_by_row,
        prompt_mask,
        mask_token_id=mask_token_id,
        eps=eps,
    )

    batch_inputs = []
    batch_positions = []
    batch_targets = []
    batch_selectors = []
    batch_attention_masks = []
    for batch_index, lengths in enumerate(lengths_by_row):
        input_parts = []
        position_parts = []
        target_parts = []
        selector_parts = []
        attention_parts = []
        offset = 0
        for length in lengths:
            clean = clean_input_ids[batch_index, offset : offset + length]
            noisy = noisy_input_ids[batch_index, offset : offset + length]
            labels = clean_labels[batch_index, offset : offset + length]
            positions = position_ids[batch_index, offset : offset + length]
            selected = masked_indices[batch_index, offset : offset + length]

            input_parts.append(torch.cat((noisy, clean)))
            position_parts.append(torch.cat((positions, positions)))
            target_parts.append(torch.cat((labels, torch.full_like(labels, IGNORE_INDEX))))
            selector_parts.append(
                torch.cat((selected, torch.zeros(length, dtype=torch.bool, device=clean.device)))
            )
            attention_parts.append(sdar_single_sequence_attention_mask(length, block_size, device=clean.device))
            offset += length

        row_inputs = torch.cat(input_parts)
        row_positions = torch.cat(position_parts)
        row_targets = torch.cat(target_parts)
        row_selector = torch.cat(selector_parts)
        row_attention_mask = torch.block_diag(*attention_parts)

        if pad_to_source_length is not None:
            target_length = 2 * pad_to_source_length
            padding_length = target_length - row_inputs.numel()
            if padding_length < 0:
                raise ValueError(f"SDAR packed length {row_inputs.numel()} exceeds fixed target {target_length}.")
            if padding_length:
                row_inputs = torch.cat((row_inputs, torch.zeros(padding_length, dtype=row_inputs.dtype, device=row_inputs.device)))
                row_positions = torch.cat((row_positions, torch.zeros(padding_length, dtype=row_positions.dtype, device=row_positions.device)))
                row_targets = torch.cat((row_targets, torch.full((padding_length,), IGNORE_INDEX, dtype=row_targets.dtype, device=row_targets.device)))
                row_selector = torch.cat((row_selector, torch.zeros(padding_length, dtype=torch.bool, device=row_selector.device)))
                padded_mask = torch.zeros(target_length, target_length, dtype=torch.bool, device=row_attention_mask.device)
                real_length = row_attention_mask.size(0)
                padded_mask[:real_length, :real_length] = row_attention_mask
                padded_mask[real_length:, real_length:] = torch.eye(padding_length, dtype=torch.bool, device=row_attention_mask.device)
                row_attention_mask = padded_mask

        batch_inputs.append(row_inputs)
        batch_positions.append(row_positions)
        batch_targets.append(row_targets)
        batch_selectors.append(row_selector)
        batch_attention_masks.append(row_attention_mask)

    return SDARTrainingBatch(
        input_ids=torch.stack(batch_inputs),
        position_ids=torch.stack(batch_positions),
        attention_mask=torch.stack(batch_attention_masks),
        loss_selector=torch.stack(batch_selectors),
        targets=torch.stack(batch_targets),
        mask_probabilities=mask_probabilities,
        eligible_token_count=(clean_labels != IGNORE_INDEX).sum(),
    )


__all__ = [
    "SDARTrainingBatch",
    "build_sdar_training_batch",
    "forward_add_noise_packed",
    "packed_sequence_lengths",
    "sdar_single_sequence_attention_mask",
]
