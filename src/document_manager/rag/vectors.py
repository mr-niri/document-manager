import os
from pathlib import Path

import numpy as np
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv(override=True)

DB_NAME = str(Path(__file__).parent.parent / os.getenv("VECTOR_DB_NAME"))
embeddings = OpenAIEmbeddings(
    model=os.getenv("DEFAULT_EMBEDDING_MODEL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


def _project_to_2d(vectors: list[list[float]]) -> list[list[float]]:
    if not vectors:
        return []
    X = np.asarray(vectors, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        return []
    if X.shape[0] == 1:
        return [[0.0, 0.0]]
    X = X - X.mean(axis=0)
    # If all vectors are identical, SVD can fail on zero matrix.
    if np.allclose(X, 0):
        return [[0.0, 0.0] for _ in range(X.shape[0])]
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    components = Vt[: min(2, Vt.shape[0])].T
    coords = X @ components
    if coords.shape[1] == 1:
        coords = np.column_stack([coords[:, 0], np.zeros(coords.shape[0])])
    return coords.tolist()


_BATCH_SIZE = 500


def get_vector_points() -> dict:
    if not os.path.exists(DB_NAME):
        return {"points": [], "count": 0, "dimensions": 0}

    vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)
    collection = vectorstore._collection
    if collection.count() == 0:
        return {"points": [], "count": 0, "dimensions": 0}

    # Page the fetch — unbounded collection.get() exceeds SQLite's SQL variable limit.
    raw_embeddings: list = []
    documents: list = []
    metadatas: list = []
    ids: list = []
    offset = 0
    while True:
        batch = collection.get(
            include=["embeddings", "documents", "metadatas"],
            limit=_BATCH_SIZE,
            offset=offset,
        )
        batch_ids = batch.get("ids") or []
        if not batch_ids:
            break
        batch_embeddings = batch.get("embeddings")
        if batch_embeddings is not None and len(batch_embeddings) > 0:
            raw_embeddings.extend(batch_embeddings)
        documents.extend(batch.get("documents") or [])
        metadatas.extend(batch.get("metadatas") or [])
        ids.extend(batch_ids)
        if len(batch_ids) < _BATCH_SIZE:
            break
        offset += _BATCH_SIZE

    if not raw_embeddings:
        return {"points": [], "count": 0, "dimensions": 0}

    vectors = [list(map(float, row)) for row in raw_embeddings]
    coords = _project_to_2d(vectors)
    points = []
    for i, (x, y) in enumerate(coords):
        meta = metadatas[i] if i < len(metadatas) else {}
        meta = meta or {}
        text = documents[i] if i < len(documents) else ""
        preview = (text[:120] + "…") if len(text) > 120 else text
        category = meta.get("name") or "Unknown"
        points.append(
            {
                "id": ids[i] if i < len(ids) else str(i),
                "x": float(x),
                "y": float(y),
                "category": category,
                "label": category,
                "document_id": meta.get("document_id"),
                "preview": preview,
            }
        )

    return {
        "points": points,
        "count": len(points),
        "dimensions": len(vectors[0]),
    }
