"""Dense embeddings from a small model that runs on CPU."""

from collections.abc import Sequence

from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"
DIMENSION = 384
# The model card recommends this prefix for short queries. Passages get no prefix.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseEncoder:
    def __init__(self) -> None:
        self._model = TextEmbedding(MODEL)

    def documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(list(texts), batch_size=32)]

    def query(self, text: str) -> list[float]:
        return self.documents([QUERY_PREFIX + text])[0]
