"""Test doubles shared by the test modules."""

import json
import re
import zlib

import numpy as np

from mongoquery.retrieval.embedder import normalize


class FakeEmbedder:
    """Bag-of-words vectors: texts sharing words are similar. Deterministic and instant."""

    DIM = 512

    def embed(self, texts):
        vectors = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower().replace("_", " ")):
                vectors[row, zlib.crc32(word.encode()) % self.DIM] += 1
        return normalize(vectors)


class Reply:
    def __init__(self, content, model="fake-model", prompt=100, completion=20, reasoning=5):
        self.content = content
        self.response_metadata = {"model_name": model, "token_usage": {
            "prompt_tokens": prompt, "completion_tokens": completion,
            "completion_tokens_details": {"reasoning_tokens": reasoning}}}


class FakeLLM:
    """Returns scripted replies in order, records the prompts, and reports token usage like Groq does."""

    def __init__(self, *replies, model_name="fake-model", prompt_tokens=100, completion_tokens=20):
        self.replies = list(replies)
        self.calls = []
        self.model_name = model_name
        self.usage = (prompt_tokens, completion_tokens)

    def invoke(self, messages):
        self.calls.append([m.content for m in messages])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return Reply(text, self.model_name, *self.usage)
