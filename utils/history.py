"""Gestion de l'historique des conversations."""

from config import DEFAULT_SYSTEM_PROMPT


def new_history(system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> list[dict]:
    """Crée un nouvel historique de conversation avec un prompt système."""
    return [{"role": "system", "content": system_prompt}]


def add_message(history: list[dict], role: str, content: str) -> list[dict]:
    """Ajoute un message (user/assistant) à l'historique et le retourne."""
    history.append({"role": role, "content": content})
    return history


def visible_messages(history: list[dict]) -> list[dict]:
    """Retourne les messages à afficher à l'écran (sans le prompt système)."""
    return [msg for msg in history if msg["role"] != "system"]
