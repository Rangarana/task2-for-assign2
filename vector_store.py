import sqlite3
import json
import math
import re
from typing import List, Dict, Any, Optional, Tuple
import hashlib
import uuid
from array import array
import os

class VectorStore:
    def __init__(self, db_path: str = "stores.db", embedding_dim: int = 16):
        """Initialize the vector store with SQLite database and lightweight embedding function.

        Data model:
        - vector_stores(id TEXT PK, name TEXT)
        - documents(id TEXT PK, store_id TEXT, filename TEXT)
        - chunks(id TEXT PK, doc_id TEXT, seq INTEGER, text TEXT, embedding BLOB)
        """
        self.db_path = db_path
        self.embedding_dim = embedding_dim
        self._init_db()
    
    def _init_db(self) -> None:
        """Initialize the SQLite database with required tables."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Core tables (TEXT PKs)
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS vector_stores (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    store_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    FOREIGN KEY (store_id) REFERENCES vector_stores (id)
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents (id)
                )
            ''')
            # Lightweight schema migrations for older DBs
            # Ensure 'store_id' exists on 'documents' table
            cursor.execute('PRAGMA table_info(documents)')
            doc_cols = [row[1] for row in cursor.fetchall()]
            if 'store_id' not in doc_cols:
                cursor.execute('ALTER TABLE documents ADD COLUMN store_id TEXT')
            if 'filename' not in doc_cols:
                cursor.execute('ALTER TABLE documents ADD COLUMN filename TEXT')
            conn.commit()
    
    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks."""
        words = text.split()
        chunks = []
        for i in range(0, len(words), max(1, chunk_size - overlap)):
            chunk = ' '.join(words[i:i + chunk_size])
            if chunk:
                chunks.append(chunk)
        return chunks

    # -------------------------
    # Lightweight Embeddings
    # -------------------------
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple tokenizer: lowercase and split on non-word characters."""
        return [t for t in re.split(r"\W+", text.lower()) if t]

    def _hash_token(self, token: str) -> int:
        """Deterministically hash a token to an integer using SHA256."""
        h = hashlib.sha256(token.encode("utf-8")).hexdigest()
        return int(h, 16)

    def _embed(self, text: str) -> List[float]:
        """Deterministic embedding: hash tokens to indices and map to floats in [-1,1], average and normalize."""
        dim = self.embedding_dim
        tokens = self._tokenize(text)
        if not tokens:
            return [0.0] * dim
        acc = [0.0] * dim
        for tok in tokens:
            h = self._hash_token(tok)
            idx = h % dim
            val = ((h % 2000) / 1000.0) - 1.0  # [-1, 1]
            acc[idx] += val
        n = float(len(tokens))
        vec = [v / n for v in acc]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    @staticmethod
    def _vec_to_blob(vec: List[float]) -> bytes:
        arr = array('f', vec)
        return arr.tobytes()

    @staticmethod
    def _blob_to_vec(blob: bytes) -> List[float]:
        arr = array('f')
        arr.frombytes(blob)
        return list(arr)

    # -------------------------
    # Public APIs used by FastAPI endpoints
    # -------------------------
    def create_store(self, name: str) -> Dict[str, str]:
        store_id = str(uuid.uuid4())
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('INSERT INTO vector_stores (id, name) VALUES (?, ?)', (store_id, name))
            conn.commit()
        return {"id": store_id, "name": name}

    def add_file_to_store(self, store_id: str, filename: str, content: str, chunk_size: int = 500, overlap: int = 50) -> Dict[str, Any]:
        doc_id = str(uuid.uuid4())
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Validate store
            cursor.execute('SELECT id FROM vector_stores WHERE id = ?', (store_id,))
            if cursor.fetchone() is None:
                raise ValueError(f"Vector store not found: {store_id}")

            cursor.execute('INSERT INTO documents (id, store_id, filename) VALUES (?, ?, ?)', (doc_id, store_id, filename))

            chunks = self._chunk_text(content, chunk_size=chunk_size, overlap=overlap)
            for i, ch in enumerate(chunks):
                chunk_id = str(uuid.uuid4())
                vec = self._embed(ch)
                blob = self._vec_to_blob(vec)
                cursor.execute(
                    'INSERT INTO chunks (id, doc_id, seq, text, embedding) VALUES (?, ?, ?, ?, ?)',
                    (chunk_id, doc_id, i, ch, sqlite3.Binary(blob))
                )
            conn.commit()
        return {"document_id": doc_id, "chunks": len(chunks)}

    def query_store(self, store_id: str, q: str, top_k: int = 5) -> List[Dict[str, Any]]:
        query_vec = self._embed(q)
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT c.id, c.text, c.seq, c.embedding, d.id as doc_id, d.filename
                FROM chunks c
                JOIN documents d ON c.doc_id = d.id
                WHERE d.store_id = ?
            ''', (store_id,))
            rows = cursor.fetchall()

        def cosine(a: List[float], b: List[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(y * y for y in b))
            if na == 0 or nb == 0:
                return 0.0
            return dot / (na * nb)

        results: List[Dict[str, Any]] = []
        for chunk_id, text, seq, blob, doc_id, filename in rows:
            vec = self._blob_to_vec(blob)
            sim = cosine(query_vec, vec)
            results.append({
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "filename": filename,
                "seq": seq,
                "text": text,
                "similarity": float(sim),
            })

        results.sort(key=lambda r: r["similarity"], reverse=True)
        return results[:top_k]
    
    def describe_task(self, task_title: str, task_notes: str, vector_store_id: str, top_k: int = 5, add_keywords: bool = True) -> Dict[str, Any]:
        # Compose query from title + notes
        query_text = (task_title or "").strip() + "\n" + (task_notes or "").strip()
        top_chunks = self.query_store(vector_store_id, query_text, top_k=top_k)

        chunk_summaries = [f"- {c['text'][:160]}{'...' if len(c['text'])>160 else ''}" for c in top_chunks]
        summary = (
            f"Title: {task_title}\n" +
            f"Summary: {task_notes.strip() if task_notes else ''}\n" +
            ("Context:\n" + "\n".join(chunk_summaries) if chunk_summaries else "")
        ).strip()

        keywords: List[str] = []
        if add_keywords:
            corpus = (task_notes or "") + " " + " ".join(c["text"] for c in top_chunks)
            toks = [t for t in re.split(r"\W+", corpus.lower()) if len(t) > 3]
            freq: Dict[str, int] = {}
            for t in toks:
                freq[t] = freq.get(t, 0) + 1
            keywords = [w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]

        return {
            "title": task_title,
            "summary": summary,
            "keywords": keywords,
            "context": top_chunks,
        }

    def count_chunks(self, document_id: int) -> int:
        """Return the number of chunks stored for a given document."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COUNT(1) FROM chunks WHERE doc_id = ?",
                (document_id,)
            )
            row = cursor.fetchone()
            return int(row[0]) if row and row[0] is not None else 0
