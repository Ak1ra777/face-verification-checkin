"""PostgreSQL persistence for identities and face embeddings."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import psycopg2

from .matching import normalize_embedding


class PostgresEmbeddingStore:
    """Small repository wrapper around the project schema in sql/schema.sql."""

    def __init__(self, database_url: str):
        self.database_url = database_url

    def _connect(self):
        return psycopg2.connect(self.database_url)

    def insert_user_and_embedding(
        self,
        user_id: str,
        name: str,
        embedding: np.ndarray,
        image_path: str | None = None,
    ) -> None:
        normalized = normalize_embedding(embedding)
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO users (user_id, name)
                        VALUES (%s, %s)
                        ON CONFLICT (user_id)
                        DO UPDATE SET name = EXCLUDED.name
                        """,
                        (user_id, name),
                    )
                    cur.execute(
                        """
                        INSERT INTO face_embeddings (user_id, embedding, image_path)
                        VALUES (%s, %s, %s)
                        """,
                        (user_id, normalized.astype(float).tolist(), image_path),
                    )
        finally:
            conn.close()

    def load_all_embeddings(self) -> Dict[str, List[np.ndarray]]:
        """Return enrolled embeddings as {user_id: [embedding, ...]}."""
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT user_id, embedding
                    FROM face_embeddings
                    ORDER BY user_id, id
                    """
                )
                rows = cur.fetchall()
        finally:
            conn.close()

        known: Dict[str, List[np.ndarray]] = {}
        for user_id, embedding in rows:
            known.setdefault(user_id, []).append(
                normalize_embedding(np.asarray(embedding, dtype=np.float32))
            )
        return known
