# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from typing import TYPE_CHECKING, Any, Dict, Literal, Optional

import torch
from transformers import (
    AutoConfig,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedModel,
)

from ..distributed.parallel_state import get_parallel_state
from ..utils import logging
from .loader import BaseModelLoader, get_loader


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer, ProcessorMixin

logger = logging.get_logger(__name__)

DEFAULT_MASK_TOKEN = "<M>"


def build_tokenizer(tokenizer_path: str) -> "PreTrainedTokenizer":
    """
    Builds the tokenizer.
    """
    return AutoTokenizer.from_pretrained(tokenizer_path, padding_side="right", trust_remote_code=True)


def ensure_mask_token(tokenizer: "PreTrainedTokenizer", mask_token: str = DEFAULT_MASK_TOKEN) -> int:
    """Ensure that a tokenizer has a usable mask token and return its ID."""
    if tokenizer.mask_token_id is None:
        tokenizer.add_special_tokens({"mask_token": mask_token})

    if tokenizer.mask_token_id is None:
        raise ValueError("Tokenizer mask token setup did not produce a mask_token_id.")

    return tokenizer.mask_token_id


def ensure_model_vocab_matches_tokenizer(
    model: "PreTrainedModel", tokenizer: "PreTrainedTokenizer"
) -> bool:
    """Resize embeddings only when needed and validate the mask-token/model contract."""
    mask_token_id = ensure_mask_token(tokenizer)
    tokenizer_vocab_size = len(tokenizer)

    def resize_and_validate(current_model: "PreTrainedModel") -> bool:
        input_embeddings = current_model.get_input_embeddings()
        if input_embeddings is None:
            raise ValueError("Model does not expose input embeddings.")

        resized = tokenizer_vocab_size > input_embeddings.num_embeddings
        if resized:
            current_model.resize_token_embeddings(tokenizer_vocab_size)

        input_embeddings = current_model.get_input_embeddings()
        output_embeddings = current_model.get_output_embeddings()
        embedding_vocab_size = input_embeddings.num_embeddings

        if mask_token_id >= embedding_vocab_size:
            raise ValueError(
                f"mask_token_id={mask_token_id} is outside input embedding rows={embedding_vocab_size}."
            )
        if output_embeddings is not None and mask_token_id >= output_embeddings.weight.shape[0]:
            raise ValueError(
                f"mask_token_id={mask_token_id} is outside output embedding rows={output_embeddings.weight.shape[0]}."
            )
        if current_model.config.vocab_size != embedding_vocab_size:
            raise ValueError(
                f"config vocab_size={current_model.config.vocab_size} does not match embedding rows={embedding_vocab_size}."
            )

        # Training methods consume the tokenizer's mask token through the model
        # config.  Keep that runtime contract explicit after any vocabulary resize.
        current_model.config.mask_token_id = mask_token_id

        if getattr(current_model.config, "tie_word_embeddings", False) and output_embeddings is not None:
            current_model.tie_weights()
            if current_model.get_input_embeddings().weight is not current_model.get_output_embeddings().weight:
                raise ValueError("Embedding resize did not preserve tied input/output weights.")

        return resized

    resized = resize_and_validate(model)
    teacher_model = getattr(model, "teacher_model", None)
    if teacher_model is not None:
        resize_and_validate(teacher_model)

    return resized


def build_processor(processor_path: str) -> "ProcessorMixin":
    """
    Builds the processor.
    """
    return AutoProcessor.from_pretrained(processor_path, padding_side="right", trust_remote_code=True)


def build_foundation_model(
    config_path: str,
    weights_path: Optional[str] = None,
    torch_dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16",
    attn_implementation: Optional[Literal["eager", "sdpa", "flash_attention_2", "flex_attention"]] = "flash_attention_2",
    moe_implementation: Optional[Literal["eager", "fused"]] = None,
    init_device: Literal["cpu", "cuda", "meta"] = "cuda",
    config_kwargs: Optional[Dict[str, Any]] = None,
    make_teacher: bool = False,
) -> "PreTrainedModel":
    """
    Builds the foundation model.

    If weights_path is provided, it loads the pre-trained weights, otherwise it initializes weights.
    """
    if config_kwargs is None:
        config_kwargs = {}

    if moe_implementation is not None:
        config_kwargs["_moe_implementation"] = moe_implementation
        logger.info_rank0(f"Moe implementation: {moe_implementation}")
        logger.info_rank0(f"config_kwargs: {config_kwargs}")
        if moe_implementation not in ["eager", "fused"]:
            raise ValueError(f"Invalid moe_implementation: {moe_implementation}")

    config = AutoConfig.from_pretrained(config_path, trust_remote_code=True, **config_kwargs)

    loader: Optional[BaseModelLoader] = get_loader(config)

    init_kwargs = {
        "config": config,
        "torch_dtype": getattr(torch, torch_dtype),
        "attn_implementation": attn_implementation,
        "trust_remote_code": True,
    }

    if (init_device == "cpu" and get_parallel_state().global_rank != 0) or init_device == "meta":
        empty_init = True
    else:
        empty_init = False

    model = loader.load_model(
        init_kwargs=init_kwargs,
        weights_path=weights_path,
        empty_init=empty_init,
        init_device=init_device,
        make_teacher=make_teacher,
    )
    return model
