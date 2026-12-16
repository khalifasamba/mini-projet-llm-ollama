"""Exportation des conversations au format TXT ou PDF (bonus)."""

from datetime import datetime

from fpdf import FPDF

ROLE_LABELS = {"user": "Vous", "assistant": "Assistant"}


def to_txt(messages: list[dict]) -> bytes:
    """Génère un export texte brut de la conversation (hors prompt système)."""
    lines = [f"Conversation exportée le {_now()}", "=" * 40, ""]
    for message in messages:
        role = ROLE_LABELS.get(message["role"], message["role"])
        lines.append(f"{role} :")
        lines.append(message["content"])
        lines.append("")
    return "\n".join(lines).encode("utf-8")


def to_pdf(messages: list[dict]) -> bytes:
    """Génère un export PDF de la conversation (hors prompt système)."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Conversation avec l'assistant LLM", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, f"Exportée le {_now()}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_text_color(0, 0, 0)

    for message in messages:
        role = ROLE_LABELS.get(message["role"], message["role"])
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, f"{role} :", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        content = message["content"].encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 6, content)
        pdf.ln(3)

    return bytes(pdf.output())


def _now() -> str:
    return datetime.now().strftime("%d/%m/%Y %H:%M")
