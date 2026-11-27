from types import SimpleNamespace

import numpy as np
import pytest

from app.ai import embeddings
from app.ai.embedding_assets import EMBEDDING_DIMENSIONS


def test_pooling_excludes_padding_and_normalizes() -> None:
    hidden = np.zeros((1, 3, EMBEDDING_DIMENSIONS), dtype=np.float32)
    hidden[0, 0, 0] = 3
    hidden[0, 1, 1] = 4
    hidden[0, 2, :] = 100
    mask = np.array([[1, 1, 0]], dtype=np.int64)

    vector = embeddings.mean_pool_and_normalize(hidden, mask)[0]
    assert vector[:2] == pytest.approx([0.6, 0.8])
    assert vector[2:] == [0.0] * (EMBEDDING_DIMENSIONS - 2)
    assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_pooling_rejects_invalid_vectors() -> None:
    mask = np.ones((1, 2), dtype=np.int64)
    with pytest.raises(
        embeddings.EmbeddingError, match="Unexpected embedding output shape"
    ):
        embeddings.mean_pool_and_normalize(np.ones((1, 2, 3), dtype=np.float32), mask)
    with pytest.raises(embeddings.EmbeddingError, match="invalid embedding"):
        embeddings.mean_pool_and_normalize(
            np.zeros((1, 2, EMBEDDING_DIMENSIONS), dtype=np.float32), mask
        )


def test_passage_prefix_and_onnx_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    def encode_batch(texts: list[str]) -> list[SimpleNamespace]:
        assert texts == ["passage: Настройка VPN"]
        return [SimpleNamespace(ids=[10], attention_mask=[1], type_ids=[0])]

    def run(output_names, inputs):
        assert output_names == ["last_hidden_state"]
        assert set(inputs) == {"input_ids", "attention_mask"}
        assert inputs["input_ids"].tolist() == [[10]]
        assert inputs["attention_mask"].dtype == np.int64
        return [np.ones((1, 1, EMBEDDING_DIMENSIONS), dtype=np.float32)]

    tokenizer = SimpleNamespace(encode_batch=encode_batch)
    session = SimpleNamespace(
        get_inputs=lambda: [
            SimpleNamespace(name=name) for name in ("input_ids", "attention_mask")
        ],
        run=run,
    )
    monkeypatch.setattr(embeddings, "load_model", lambda _: (tokenizer, session))
    assert np.linalg.norm(
        embeddings.embed_passages(["Настройка VPN"])[0]
    ) == pytest.approx(1.0)


def test_embed_query_uses_query_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    vector = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)

    def encode(texts: list[str]) -> list[list[float]]:
        assert texts == ["query: Как настроить VPN?"]
        return [vector]

    monkeypatch.setattr(embeddings, "_encode_texts", encode)
    assert embeddings.embed_query("Как настроить VPN?") == vector
