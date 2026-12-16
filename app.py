"""Interface Streamlit de l'assistant conversationnel basé sur Ollama."""

import streamlit as st

from config import DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT, DEFAULT_TEMPERATURE
from llm import OllamaError, chat, list_models
from utils.export import to_pdf, to_txt
from utils.history import add_message, new_history, visible_messages
from utils.storage import (
    create_conversation,
    get_messages,
    init_db,
    list_conversations,
    save_message,
)

st.set_page_config(page_title="Assistant LLM local", page_icon="🤖", layout="centered")


def init_session_state():
    init_db()
    if "history" not in st.session_state:
        st.session_state.history = new_history()
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT
    if "model" not in st.session_state:
        st.session_state.model = DEFAULT_MODEL
    if "temperature" not in st.session_state:
        st.session_state.temperature = DEFAULT_TEMPERATURE
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = None


def reset_conversation():
    st.session_state.history = new_history(st.session_state.system_prompt)
    st.session_state.conversation_id = None


def load_conversation(conversation_id: int):
    st.session_state.conversation_id = conversation_id
    st.session_state.history = new_history(st.session_state.system_prompt)
    for row in get_messages(conversation_id):
        add_message(st.session_state.history, row["role"], row["content"])


def render_sidebar(available_models: list[str]):
    st.sidebar.title("⚙️ Paramètres")

    if available_models:
        current = st.session_state.model
        index = available_models.index(current) if current in available_models else 0
        st.session_state.model = st.sidebar.selectbox(
            "Modèle LLM", available_models, index=index
        )
    else:
        st.sidebar.warning(
            "Aucun modèle détecté. Téléchargez-en un avec `ollama pull <modele>`."
        )

    new_prompt = st.sidebar.text_area(
        "Prompt système", value=st.session_state.system_prompt, height=120
    )
    if new_prompt != st.session_state.system_prompt:
        st.session_state.system_prompt = new_prompt

    st.session_state.temperature = st.sidebar.slider(
        "🌡️ Température",
        min_value=0.0,
        max_value=2.0,
        value=st.session_state.temperature,
        step=0.1,
        help=(
            "Contrôle le caractère aléatoire des réponses : une valeur basse "
            "(proche de 0) donne des réponses plus précises et déterministes, "
            "une valeur élevée donne des réponses plus créatives et variées."
        ),
    )

    if st.sidebar.button("🔄 Nouvelle conversation", use_container_width=True):
        reset_conversation()
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("💾 Conversations sauvegardées")
    conversations = list_conversations()
    if not conversations:
        st.sidebar.caption("Aucune conversation sauvegardée pour l'instant.")
    for conv in conversations:
        label = f"{conv['title']} · {conv['model']}"
        if st.sidebar.button(label, key=f"conv_{conv['id']}", use_container_width=True):
            load_conversation(conv["id"])
            st.rerun()

    render_export_buttons()


def render_export_buttons():
    messages = visible_messages(st.session_state.history)
    if not messages:
        return

    st.sidebar.divider()
    st.sidebar.subheader("📤 Exporter la conversation")

    col_txt, col_pdf = st.sidebar.columns(2)
    col_txt.download_button(
        "TXT",
        data=to_txt(messages),
        file_name="conversation.txt",
        mime="text/plain",
        use_container_width=True,
    )
    col_pdf.download_button(
        "PDF",
        data=to_pdf(messages),
        file_name="conversation.pdf",
        mime="application/pdf",
        use_container_width=True,
    )


def render_conversation():
    for message in visible_messages(st.session_state.history):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def handle_user_input(user_input: str):
    if st.session_state.conversation_id is None:
        title = user_input[:50] + ("…" if len(user_input) > 50 else "")
        st.session_state.conversation_id = create_conversation(
            model=st.session_state.model, title=title
        )

    add_message(st.session_state.history, "user", user_input)
    save_message(st.session_state.conversation_id, "user", user_input)
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        try:
            for chunk in chat(
                st.session_state.model,
                st.session_state.history,
                stream=True,
                temperature=st.session_state.temperature,
            ):
                full_response += chunk
                placeholder.markdown(full_response + "▌")
            placeholder.markdown(full_response)
        except OllamaError as exc:
            full_response = f"⚠️ {exc}"
            placeholder.error(full_response)

    add_message(st.session_state.history, "assistant", full_response)
    save_message(st.session_state.conversation_id, "assistant", full_response)


def main():
    init_session_state()

    st.title("🤖 Assistant conversationnel local (Ollama)")
    st.caption("Propulsé par un modèle LLM exécuté localement avec Ollama.")

    try:
        available_models = list_models()
    except OllamaError as exc:
        available_models = []
        st.error(str(exc))

    render_sidebar(available_models)
    render_conversation()

    user_input = st.chat_input("Écrivez votre message ici...")
    if user_input:
        handle_user_input(user_input)


if __name__ == "__main__":
    main()
