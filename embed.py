"""Sentence embeddings with intfloat/multilingual-e5-small (CPU, mean pooling, 512 tokens), cached on disk by text hash."""
import hashlib

import numpy as np

from common import WORK

MODEL = "intfloat/multilingual-e5-small"
PREFIX = "query: "


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _normalise(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class Embedder:
    def __init__(self):
        self._model = None
        self.folder = WORK / "embeddings"
        self.folder.mkdir(parents=True, exist_ok=True)

    def _load(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self._model = AutoModel.from_pretrained(MODEL).eval()

    def _encode(self, texts):
        if self._model is None:
            self._load()
        rows = []
        for start in range(0, len(texts), 8):
            batch = self._tokenizer(texts[start:start + 8], padding=True, truncation=True, max_length=512, return_tensors="pt")
            with self._torch.no_grad():
                hidden = self._model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            rows.append(((hidden * mask).sum(1) / mask.sum(1)).numpy())
        return _normalise(np.vstack(rows))

    def encode(self, texts):
        """(n, 384) unit vectors. Callers add the 'query: ' prefix themselves."""
        paths = [self.folder / (hashlib.sha256(t.encode("utf-8", "replace")).hexdigest() + ".npy") for t in texts]
        missing = [i for i, p in enumerate(paths) if not p.exists()]
        if missing:
            for i, row in zip(missing, self._encode([texts[i] for i in missing])):
                np.save(paths[i], row)
        return np.vstack([np.load(p) for p in paths])
