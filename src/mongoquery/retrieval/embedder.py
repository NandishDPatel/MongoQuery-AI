"""Text embeddings, computed locally (no API, no tokens).

Uses fastembed with BAAI/bge-small-en-v1.5: a ~70 MB ONNX model, downloaded once into .cache/ on first use.
Anything with an `embed(texts) -> np.ndarray` method works as an embedder (tests use a fake one).
"""

import numpy as np

from mongoquery.config import CACHE_DIR

MODEL_NAME = "BAAI/bge-small-en-v1.5"


class EmbedderUnavailable(RuntimeError):
    pass


class FastEmbedder:
    def __init__(self, model_name: str = MODEL_NAME):
        try:
            from fastembed import TextEmbedding
        except ImportError as e:  # optional dependency: only hybrid mode needs it
            raise EmbedderUnavailable("Hybrid mode needs the 'fastembed' package: pip install fastembed") from e
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(CACHE_DIR / "fastembed"))

    def embed(self, texts: list[str]) -> np.ndarray:
        """Unit-length vectors, one row per text, so a dot product is the cosine similarity."""
        vectors = np.array(list(self._model.embed(list(texts))), dtype=np.float32)
        return normalize(vectors)


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)
