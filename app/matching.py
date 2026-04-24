"""Embedding normalization, identity matching, and stability tracking."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Mapping, Sequence

import numpy as np


EmbeddingIndex = Mapping[str, Sequence[np.ndarray]]


@dataclass(frozen=True)
class MatchResult:
    identity: str | None
    distance: float
    accepted: bool


@dataclass(frozen=True)
class VerificationState:
    identity: str | None
    verified: bool
    remaining_seconds: float


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-9:
        raise ValueError("Cannot normalize an empty or zero-valued embedding")
    return vector / norm


def cosine_distance(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = normalize_embedding(left)
    right_norm = normalize_embedding(right)
    similarity = float(np.dot(left_norm, right_norm))
    return 1.0 - max(-1.0, min(1.0, similarity))


def match_identity(
    live_embedding: np.ndarray,
    known_embeddings: EmbeddingIndex,
    threshold: float,
) -> MatchResult:
    best_identity: str | None = None
    best_distance = float("inf")

    for identity, candidates in known_embeddings.items():
        for candidate in candidates:
            distance = cosine_distance(live_embedding, candidate)
            if distance < best_distance:
                best_identity = identity
                best_distance = distance

    return MatchResult(
        identity=best_identity,
        distance=best_distance,
        accepted=best_identity is not None and best_distance < threshold,
    )


class VerificationTracker:
    """Requires a candidate identity to remain stable before verification."""

    def __init__(self, match_seconds: float):
        self.match_seconds = match_seconds
        self._identity: str | None = None
        self._started_at: float | None = None

    def update(self, result: MatchResult, now: float | None = None) -> VerificationState:
        now = time.time() if now is None else now

        if not result.accepted or result.identity is None:
            self.reset()
            return VerificationState(identity=None, verified=False, remaining_seconds=0.0)

        if result.identity != self._identity:
            self._identity = result.identity
            self._started_at = now

        assert self._started_at is not None
        elapsed = now - self._started_at
        remaining = max(0.0, self.match_seconds - elapsed)
        return VerificationState(
            identity=result.identity,
            verified=elapsed >= self.match_seconds,
            remaining_seconds=remaining,
        )

    def reset(self) -> None:
        self._identity = None
        self._started_at = None
