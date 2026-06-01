from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.v3_0_settings import settings


class IRSRetriever:
    """IRS chunk retriever with persistent FAISS cache.

    Responsibilities:
    - Load pre-built IRS chunks from JSONL.
    - Load the cached FAISS index if it matches the chunk corpus.
    - Rebuild the index if missing, corrupted, or out of sync.
    - Return top-k IRS chunks with stable chunk_id values.

    This class does not call the LLM and does not validate model output.
    It belongs only to Box 2: Context Assembly.
    """

    def __init__(
        self,
        chunks_path: Path | None = None,
        embedding_model: str | None = None,
    ):
        self.chunks_path = Path(chunks_path or settings.CHUNKS_PATH)
        self.embedding_model = embedding_model or settings.EMBEDDING_MODEL
        self.index_path = Path(settings.FAISS_INDEX_PATH)

        self.records = self._load_chunks(self.chunks_path)

        print(f"[retriever] Loading embedding model: {self.embedding_model}", flush=True)
        self.embedder = SentenceTransformer(self.embedding_model)

        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        self.index = self._load_or_build_index()

    @staticmethod
    def _fallback_chunk_id(rec: dict[str, Any], row_num: int) -> str:
        """Create a stable fallback if an older chunk file lacks chunk_id.

        The normal pipeline should always create chunk_id in build_chunks.py.
        This fallback prevents silent failure during classroom demos if an older
        chunks file is accidentally used.
        """

        doc_id = str(rec.get("doc_id") or "unknown_doc")
        page = str(rec.get("page_start") or "unknown_page")
        return f"{doc_id}_p{page}_row{row_num:05d}"

    def _load_chunks(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(
                f"Chunks file not found at {path}. "
                "Run ingest_irs_sources.py and build_chunks.py before starting the agent."
            )

        records: list[dict[str, Any]] = []

        with path.open("r", encoding="utf-8") as f:
            for row_num, line in enumerate(f, start=1):
                if not line.strip():
                    continue

                rec = json.loads(line)

                if not isinstance(rec, dict):
                    raise ValueError(f"Invalid chunk record on line {row_num}: expected object.")

                if not rec.get("chunk_id"):
                    rec["chunk_id"] = self._fallback_chunk_id(rec, row_num)

                if "text" not in rec or not str(rec.get("text", "")).strip():
                    # Keep the error explicit. Empty chunks weaken retrieval quality.
                    raise ValueError(f"Chunk record {rec.get('chunk_id')} has empty text.")

                records.append(rec)

        if not records:
            raise ValueError(f"No chunks found in {path}")

        return records

    def _load_or_build_index(self) -> faiss.Index:
        if self.index_path.exists():
            try:
                print(f"[retriever] Loading cached FAISS index from: {self.index_path}", flush=True)
                index = faiss.read_index(str(self.index_path))

                if index.ntotal != len(self.records):
                    print(
                        "[retriever] Cached FAISS index is out of sync with chunks "
                        f"(index rows={index.ntotal}, chunk rows={len(self.records)}). Rebuilding...",
                        flush=True,
                    )
                    return self._build_and_save_index()

                return index

            except Exception as exc:
                print(f"[retriever] Failed to load cached index: {exc}. Rebuilding...", flush=True)
                return self._build_and_save_index()

        print(f"[retriever] FAISS index missing at {self.index_path}. Building...", flush=True)
        return self._build_and_save_index()

    def _build_and_save_index(self) -> faiss.Index:
        print("[retriever] Building FAISS index. This may take several minutes...", flush=True)

        texts = [self._index_text(r) for r in self.records]

        embeddings = self.embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        X = np.asarray(embeddings, dtype=np.float32)

        if X.ndim != 2 or X.shape[0] != len(self.records):
            raise ValueError(
                "Embedding matrix has unexpected shape. "
                f"Expected {len(self.records)} rows, got shape={X.shape}."
            )

        index = faiss.IndexFlatIP(X.shape[1])
        index.add(X)

        faiss.write_index(index, str(self.index_path))
        print(f"[retriever] Saved FAISS index to {self.index_path}", flush=True)

        return index

    @staticmethod
    def _index_text(rec: dict[str, Any]) -> str:
        """Text used for embedding.

        Metadata is included because IRS forms often need retrieval by form
        number, product number, title, and page context.
        """

        return (
            f"Title: {rec.get('title', '')}\n"
            f"Product: {rec.get('product_number', '')}\n"
            f"Document ID: {rec.get('doc_id', '')}\n"
            f"Chunk ID: {rec.get('chunk_id', '')}\n"
            f"Tax year: {rec.get('tax_year', '')}\n"
            f"Page: {rec.get('page_start', '')}\n"
            f"Text:\n{rec.get('text', '')}"
        )

    def search(
        self,
        query: str,
        k: int = 4,
        product_boosts: list[str] | None = None,
        product_penalties: list[str] | None = None,
        product_excludes: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return top-k IRS chunks.

        product_boosts / product_penalties are substring filters against
        title/product/doc_id/chunk_id (case-insensitive).
        product_excludes are *exact* doc_id matches; any chunk whose doc_id
        equals one of these is dropped from results entirely.
        """

        query = str(query or "").strip()
        if not query:
            raise ValueError("Search query cannot be empty.")

        k = max(1, int(k))

        print(f"[retriever] Searching: {query[:90]}...", flush=True)

        qv = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        qv = np.asarray(qv, dtype=np.float32)

        search_k = min(max(k * 8, 24), len(self.records))
        scores, idxs = self.index.search(qv, search_k)

        rows: list[dict[str, Any]] = []
        boosts = [str(b).lower() for b in (product_boosts or [])]
        penalties = [str(p).lower() for p in (product_penalties or [])]
        excludes = {str(e).lower() for e in (product_excludes or [])}

        for idx, score in zip(idxs[0], scores[0]):
            if idx < 0:
                continue

            rec = dict(self.records[int(idx)])

            doc_id_l = str(rec.get("doc_id", "")).lower()
            if doc_id_l in excludes:
                continue

            # Ensure every outgoing record has a string chunk_id.
            rec["chunk_id"] = str(rec.get("chunk_id") or rec.get("doc_id") or f"row_{idx}")

            adjusted_score = float(score)

            haystack = (
                f"{rec.get('title', '')} "
                f"{rec.get('product_number', '')} "
                f"{rec.get('doc_id', '')} "
                f"{rec.get('chunk_id', '')}"
            ).lower()

            boosted = any(boost in haystack for boost in boosts)
            if boosted:
                adjusted_score += 0.20
            elif any(pen in haystack for pen in penalties):
                adjusted_score -= 0.10

            rec["score"] = float(score)
            rec["adjusted_score"] = adjusted_score

            rows.append(rec)

        rows.sort(key=lambda r: r["adjusted_score"], reverse=True)

        return rows[:k]

    def search_in_doc(self, query: str, doc_id: str, k: int = 1) -> list[dict[str, Any]]:
        """Return the top-k chunks restricted to a single doc_id.

        Used to force-inject anchor docs (Form 8843, Pub 519, Instr 1040-NR)
        into NR-mode context regardless of global FAISS ranking.
        """

        query = str(query or "").strip()
        doc_id_l = str(doc_id or "").lower()
        if not query or not doc_id_l:
            return []

        # Build candidate index list once per call. For ~30 doc corpus this is cheap.
        candidate_idxs = [
            i for i, r in enumerate(self.records)
            if str(r.get("doc_id", "")).lower() == doc_id_l
        ]
        if not candidate_idxs:
            return []

        qv = self.embedder.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )
        qv = np.asarray(qv, dtype=np.float32)

        # Reconstruct embeddings for candidates from the FAISS index.
        cand_vecs = np.vstack(
            [self.index.reconstruct(int(i)) for i in candidate_idxs]
        ).astype(np.float32)
        sims = (cand_vecs @ qv[0]).tolist()

        order = sorted(range(len(candidate_idxs)), key=lambda j: sims[j], reverse=True)
        out: list[dict[str, Any]] = []
        for j in order[: max(1, int(k))]:
            rec = dict(self.records[candidate_idxs[j]])
            rec["chunk_id"] = str(rec.get("chunk_id") or rec.get("doc_id") or f"row_{candidate_idxs[j]}")
            rec["score"] = float(sims[j])
            rec["adjusted_score"] = float(sims[j]) + 1.0  # mark as anchor (above normal range)
            out.append(rec)
        return out