# Mini-projet LLM & Ollama — Assistant conversationnel intelligent

Application Python développée dans le cadre du mini-projet *"Développement d'un
assistant conversationnel intelligent avec les LLM et Ollama"*. Elle permet de
dialoguer avec un modèle de langage exécuté **localement** via
[Ollama](https://ollama.com), avec une interface graphique réalisée en
[Streamlit](https://streamlit.io).

## Fonctionnalités

- Envoi de questions à un modèle LLM local et affichage de la réponse (en streaming).
- Conservation de l'historique de la conversation durant la session.
- Réinitialisation de la conversation en un clic.
- Sélection du modèle LLM parmi ceux installés sur Ollama.
- Prompt système modifiable pour définir le comportement de l'assistant.
- Gestion des erreurs de communication avec Ollama (serveur non démarré, timeout, etc.).
- **Bonus** — Sauvegarde automatique des conversations dans une base SQLite
  (`conversations.db`) et reprise d'une conversation passée depuis la barre latérale.
- **Bonus** — Exportation de la conversation affichée au format TXT ou PDF.
- **Bonus** — Réglage de la température du modèle (précision ↔ créativité des réponses).
- **Bonus** — Statistiques d'utilisation (nombre de conversations, de messages,
  de caractères générés, temps de réponse moyen, répartition par modèle).
- **Bonus** — Système RAG (Retrieval-Augmented Generation) : indexation de documents
  PDF (découpage en segments, embeddings via Ollama, recherche de similarité cosinus)
  pour que l'assistant réponde en s'appuyant sur leur contenu.

## Système RAG (bonus)

L'application permet d'importer un ou plusieurs fichiers PDF depuis la barre
latérale (section *Documents (RAG)*). Chaque document est :

1. **Extrait** en texte brut (`pypdf`).
2. **Découpé** en segments chevauchants (`RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP`
   dans `config.py`).
3. **Vectorisé** via l'API d'embeddings d'Ollama (modèle `EMBEDDING_MODEL`,
   par défaut `nomic-embed-text` — à télécharger avec `ollama pull nomic-embed-text`).
4. **Stocké** dans `conversations.db` (table `document_chunks`).

Lorsque l'option *« Utiliser les documents pour répondre »* est activée, chaque
question de l'utilisateur est elle aussi vectorisée, comparée par similarité
cosinus aux segments indexés, et les `RAG_TOP_K` extraits les plus pertinents
sont injectés comme contexte dans le prompt envoyé au modèle. Les sources
utilisées sont affichées dans un panneau dépliable sous la question.

## Modèle LLM utilisé

Le modèle par défaut configuré est `llama3.2` (modifiable dans `config.py` ou
directement depuis l'interface). Tout modèle compatible avec Ollama peut être
utilisé (Llama, Mistral, Gemma, Phi, etc.).

Caractéristiques générales du modèle (exemple avec `llama3.2`) :

| Caractéristique | Détail |
|---|---|
| Éditeur | Meta |
| Taille | 3B paramètres (version utilisée) |
| Type | Modèle conversationnel généraliste |
| Licence | Llama 3.2 Community License |
| Exécution | 100 % locale via Ollama, aucune donnée envoyée à un serveur externe |

## Structure du projet

```
mini-projet-llm-ollama/
├── app.py              # Interface Streamlit
├── llm.py              # Communication avec l'API HTTP d'Ollama
├── config.py            # Configuration (URL Ollama, modèle par défaut, prompt système)
├── requirements.txt
├── README.md
├── .gitignore
├── utils/
│   ├── __init__.py
│   ├── history.py        # Gestion de l'historique des conversations
│   ├── storage.py         # Sauvegarde des conversations et documents en SQLite (bonus)
│   ├── export.py          # Export des conversations en TXT/PDF (bonus)
│   └── rag.py             # Extraction PDF, decoupage et recherche RAG (bonus)
└── screenshots/
    └── interface.png
```

## Prérequis

- Python 3.10 ou supérieur.
- [Ollama](https://ollama.com/download) installé et lancé.

## Installation

1. Cloner le dépôt :
   ```bash
   git clone https://github.com/<votre-utilisateur>/mini-projet-llm-ollama.git
   cd mini-projet-llm-ollama
   ```

2. Créer un environnement virtuel et installer les dépendances :
   ```bash
   python -m venv venv
   source venv/bin/activate   # Sous Windows : venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Installer Ollama puis télécharger un modèle :
   ```bash
   ollama pull llama3.2
   ```

   Pour utiliser le système RAG (bonus), téléchargez aussi le modèle d'embedding :
   ```bash
   ollama pull nomic-embed-text
   ```

4. Démarrer le serveur Ollama (si ce n'est pas déjà fait automatiquement) :
   ```bash
   ollama serve
   ```

## Lancer l'application

```bash
streamlit run app.py
```

L'application s'ouvre automatiquement dans le navigateur à l'adresse
`http://localhost:8501`.

## Tester un modèle depuis le terminal (Partie 1)

```bash
ollama run llama3.2
```

Cela permet de dialoguer directement avec le modèle en ligne de commande,
avant de l'intégrer dans l'application Python.

## Captures d'écran

Voir le dossier [`screenshots/`](screenshots/) pour un aperçu de l'interface.

## Pistes d'amélioration (bonus)

- [x] Sauvegarde des conversations dans SQLite.
- [x] Exportation des conversations en PDF/TXT.
- [x] Paramétrage de la température du modèle.
- [x] Ajout d'un système de statistiques d'utilisation.
- [x] Intégration d'un système RAG permettant d'interroger des documents PDF.

## Auteur

Projet réalisé individuellement dans le cadre du mini-projet Python — LLM et Ollama.
