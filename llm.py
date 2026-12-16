"""Communication avec le serveur Ollama via son API HTTP."""

import requests

from config import DEFAULT_TEMPERATURE, OLLAMA_BASE_URL, REQUEST_TIMEOUT


class OllamaError(Exception):
    """Erreur levée lors d'un problème de communication avec Ollama."""


def list_models() -> list[str]:
    """Retourne la liste des modèles disponibles localement sur Ollama."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        raise OllamaError(
            "Impossible de contacter Ollama. Vérifiez qu'il est bien lancé "
            "(commande : `ollama serve`)."
        ) from exc

    data = response.json()
    return [model["name"] for model in data.get("models", [])]


def chat(
    model: str,
    messages: list[dict],
    stream: bool = False,
    temperature: float = DEFAULT_TEMPERATURE,
):
    """Envoie l'historique des messages au modèle et retourne la réponse.

    messages    : liste de dicts {"role": "system"|"user"|"assistant", "content": str}
    stream      : si True, retourne un générateur de morceaux de réponse.
    temperature : contrôle le caractère aléatoire/créatif des réponses (0 = déterministe,
                  plus la valeur est élevée, plus les réponses sont variées).
    """
    payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "options": {"temperature": temperature},
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=REQUEST_TIMEOUT,
            stream=stream,
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise OllamaError(
            "Connexion refusée. Assurez-vous qu'Ollama est démarré "
            "(commande : `ollama serve`)."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise OllamaError("Le modèle a mis trop de temps à répondre (timeout).") from exc
    except requests.exceptions.HTTPError as exc:
        raise OllamaError(f"Erreur HTTP renvoyée par Ollama : {exc}") from exc
    except requests.exceptions.RequestException as exc:
        raise OllamaError(f"Erreur de communication avec Ollama : {exc}") from exc

    if stream:
        return _stream_chat_response(response)

    try:
        data = response.json()
        return data["message"]["content"]
    except (ValueError, KeyError) as exc:
        raise OllamaError("Réponse invalide reçue d'Ollama.") from exc


def embed(model: str, text: str) -> list[float]:
    """Calcule le vecteur d'embedding d'un texte via Ollama (pour le RAG)."""
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": model, "prompt": text},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise OllamaError(
            "Connexion refusée. Assurez-vous qu'Ollama est démarré "
            "(commande : `ollama serve`)."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise OllamaError(f"Erreur de communication avec Ollama : {exc}") from exc

    try:
        data = response.json()
        return data["embedding"]
    except (ValueError, KeyError) as exc:
        raise OllamaError(
            "Réponse d'embedding invalide. Le modèle "
            f"'{model}' est-il bien installé (`ollama pull {model}`) ?"
        ) from exc


def _stream_chat_response(response):
    """Générateur qui produit les morceaux de texte d'une réponse en streaming."""
    import json

    for line in response.iter_lines():
        if not line:
            continue
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError:
            continue
        content = chunk.get("message", {}).get("content", "")
        if content:
            yield content
        if chunk.get("done"):
            break
