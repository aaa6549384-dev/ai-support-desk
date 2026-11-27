from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from app.ai.embedding_assets import (
    EMBEDDING_DIMENSIONS,
    MODEL_ASSETS,
    ONNX_FILENAME,
    TOKENIZER_FILENAME,
    matches_checksum,
)
from app.core.config import get_embedding_model_directory

if TYPE_CHECKING:
    from pathlib import Path

    from onnxruntime import InferenceSession
    from tokenizers import Tokenizer

MAX_SEQUENCE_LENGTH = 512
MAX_EMBEDDING_BATCH_SIZE = 8
encoding_lock = Lock()


class EmbeddingError(Exception):
    """The local model could not produce embeddings."""


@lru_cache(maxsize=1)
def load_model(directory: Path) -> tuple[Tokenizer, InferenceSession]:
    try:
        verified_files = all(
            matches_checksum(directory / filename, checksum)
            for filename, (_, checksum) in MODEL_ASSETS.items()
        )
    except OSError:
        verified_files = False
    if not verified_files:
        raise EmbeddingError(
            "Model files are missing or invalid. Run python -m app.ai.embedding_assets"
        )

    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(directory / TOKENIZER_FILENAME))
        pad_id = tokenizer.token_to_id("<pad>")
        if pad_id is None:
            raise ValueError("Tokenizer has no padding token")
        tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")
        tokenizer.enable_truncation(max_length=MAX_SEQUENCE_LENGTH)

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(directory / ONNX_FILENAME),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as error:
        raise EmbeddingError("Could not load the local embedding model") from error
    return tokenizer, session


def mean_pool_and_normalize(
    hidden: NDArray[np.float32], attention_mask: NDArray[np.int64]
) -> list[list[float]]:
    if hidden.shape != (*attention_mask.shape, EMBEDDING_DIMENSIONS):
        raise EmbeddingError("Unexpected embedding output shape")

    valid_tokens = attention_mask.astype(bool)
    token_counts = valid_tokens.sum(axis=1, keepdims=True, dtype=np.float32)
    if np.any(token_counts == 0):
        raise EmbeddingError("Embedding input contains no tokens")
    pooled = np.where(valid_tokens[..., None], hidden, 0).sum(axis=1) / token_counts
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise EmbeddingError("The model produced an invalid embedding")
    return (pooled / norms).tolist()


def embed_passages(passages: Sequence[str]) -> list[list[float]]:
    return _encode_texts([f"passage: {text}" for text in passages])


def embed_query(query: str) -> list[float]:
    return _encode_texts([f"query: {query}"])[0]


def _encode_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if len(texts) > MAX_EMBEDDING_BATCH_SIZE:
        raise ValueError("Too many texts in one embedding batch")

    with encoding_lock:
        tokenizer, session = load_model(get_embedding_model_directory())
        try:
            tokens = tokenizer.encode_batch(texts)
            inputs = {
                "input_ids": np.asarray([item.ids for item in tokens], dtype=np.int64),
                "attention_mask": np.asarray(
                    [item.attention_mask for item in tokens], dtype=np.int64
                ),
                "token_type_ids": np.asarray(
                    [item.type_ids for item in tokens], dtype=np.int64
                ),
            }
            model_inputs = {
                item.name: inputs[item.name] for item in session.get_inputs()
            }
            hidden = session.run(["last_hidden_state"], model_inputs)[0]
        except Exception as error:
            raise EmbeddingError(
                "The local model could not encode this batch"
            ) from error
        return mean_pool_and_normalize(
            np.asarray(hidden, dtype=np.float32), inputs["attention_mask"]
        )
