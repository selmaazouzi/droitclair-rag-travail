"""Text embeddings with a local model (bge-m3 by default).

Articles and questions must be embedded by the same model to be comparable.
"""

import logging
from collections.abc import Iterable, Sequence
from typing import Any, Protocol


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    @property
    def device(self) -> str:
        """Where the model runs: "mps", "cuda" or "cpu"."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One unit-length vector per text (cosine similarity = dot product)."""
        ...

    def embed_query(self, text: str) -> list[float]: ...


def _to_lists(rows: Iterable[Any]) -> list[list[float]]:
    return [[float(x) for x in row] for row in rows]


class SentenceTransformerEmbedder:
    """Local model through sentence-transformers (default: BAAI/bge-m3, 1024 dimensions).

    The model is downloaded once into the Hugging Face cache, then runs locally
    (Apple GPU, CUDA or CPU, detected automatically unless ``device`` is given).
    bge-m3 needs no query instruction prefix.
    """

    def __init__(self, model_name: str, *, device: str | None = None, batch_size: int = 16):
        # torch logs a harmless "Redirects are currently not supported in MacOs" at import.
        logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(
            logging.ERROR
        )
        # Heavy import (torch): only when a real model is needed. Not installed in CI.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)
        self._model_name = model_name
        self._batch_size = batch_size
        dimension = self._model.get_embedding_dimension()
        if dimension is None:
            raise ValueError(f"{model_name} does not report its embedding dimension")
        self._dimension = int(dimension)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def device(self) -> str:
        return str(self._model.device.type)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode_document(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return _to_lists(vectors)

    def embed_query(self, text: str) -> list[float]:
        vectors = self._model.encode_query(
            [text], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return _to_lists(vectors)[0]
