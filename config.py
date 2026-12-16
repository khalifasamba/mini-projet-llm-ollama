"""Configuration globale de l'application."""

OLLAMA_BASE_URL = "http://localhost:11434"

DEFAULT_MODEL = "llama3.2"

DEFAULT_SYSTEM_PROMPT = (
    "Tu es un assistant conversationnel utile, clair et concis. "
    "Réponds en français sauf si l'utilisateur écrit dans une autre langue."
)

REQUEST_TIMEOUT = 120

DEFAULT_TEMPERATURE = 0.8

# --- Paramètres du système RAG (bonus) ---
EMBEDDING_MODEL = "nomic-embed-text"
RAG_CHUNK_SIZE = 800
RAG_CHUNK_OVERLAP = 150
RAG_TOP_K = 3
