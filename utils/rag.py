"""Système RAG (Retrieval-Augmented Generation) permettant d'interroger des
documents PDF (bonus)."""

import math

from pypdf import PdfReader

from config import RAG_CHUNK_OVERLAP, RAG_CHUNK_SIZE


def extract_text_from_pdf(file) -> str:
    """Extrait le texte brut d'un fichier PDF (chemin ou flux binaire)."""
    reader = PdfReader(file)
    pages_text = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages_text)


def chunk_text(
    text: str,
    chunk_size: int = RAG_CHUNK_SIZE,
    overlap: int = RAG_CHUNK_OVERLAP,
) -> list[str]:
    """Découpe un texte en segments chevauchants, pour l'indexation RAG."""
    text = " ".join(text.split())
    if not text:
        return []

    chunks = []
    start = 0
    step = max(chunk_size - overlap, 1)
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += step
    return chunks


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Similarité cosinus entre deux vecteurs d'embedding."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def top_matches(query_embedding: list[float], chunks: list[dict], top_k: int) -> list[dict]:
    """Retourne les `top_k` segments les plus proches sémantiquement de la requête."""
    scored = [
        {**chunk, "score": cosine_similarity(query_embedding, chunk["embedding"])}
        for chunk in chunks
    ]
    scored.sort(key=lambda c: c["score"], reverse=True)
    return scored[:top_k]


def build_context(chunks: list[dict]) -> str:
    """Construit un bloc de contexte à injecter dans le prompt à partir des
    meilleurs extraits trouvés (chacun étant un dict avec 'filename' et 'content')."""
    parts = []
    for chunk in chunks:
        parts.append(f"[Extrait de {chunk['filename']}]\n{chunk['content']}")
    return "\n\n".join(parts)
