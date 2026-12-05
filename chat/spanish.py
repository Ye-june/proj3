"""Spanish questions and answers (custom story 2).

Harbor answers a Spanish question in Spanish *from Spanish source text*: each
dataset document may carry ``title_es``, ``body_es`` and ``keywords_es``
(see data/README.md). Machine-translating an English answer instead would break
story 3, because the grounding check could no longer compare the answer with
its sources.

This module has two parts:

* :func:`detect_language` decides "es" or "en" for a question.
* :data:`SPANISH` maps each fixed English message Harbor writes itself to its
  Spanish version, and :func:`tr` looks one up (like gettext).
"""

from __future__ import annotations

from chat.policy import SAFETY_LINE, gap_catalog, normalize_for_match
from chat.prompts import URGENT_LINE

# Words common in Spanish questions and rare in English ones (accents folded).
_SPANISH_WORDS = {
    "que", "como", "donde", "cuando", "cuanto", "cuanta", "cuantos", "cuantas", "por", "para",
    "porque", "debo", "debemos", "puedo", "podemos", "hago", "hacemos", "hacer", "necesito",
    "durante", "despues", "antes", "si", "el", "la", "los", "las", "una", "unos", "del", "al",
    "mi", "mis", "nuestra", "nuestro", "nuestros", "su", "con", "sin", "esta", "estoy", "estamos",
    "hay", "tengo", "tenemos", "ayuda", "ayudame", "terremoto", "sismo", "temblor", "inundacion",
    "incendio", "huracan", "fuego", "humo", "agua", "mochila", "familia", "casa", "salir",
    "quedarnos", "llevar", "empacar", "alertas", "refugio", "luz", "carretera", "escribe",
    "explica", "atrapado", "atrapados", "herido", "pasos", "mensaje",
}
_SPANISH_MARKS = set("¿¡ñÑáéíóúÁÉÍÓÚü")


def detect_language(message: str) -> str:
    """Return "es" for a Spanish question, otherwise "en".

    Spanish punctuation or accents decide it at once. Otherwise two or more
    Spanish words do: one word alone ("la", "si") also appears in English.
    """
    if any(ch in _SPANISH_MARKS for ch in message):
        return "es"
    words = normalize_for_match(message).split()
    hits = sum(word in _SPANISH_WORDS for word in words)
    return "es" if hits >= 2 and hits * 3 >= len(words) else "en"


def tr(text: str, lang: str) -> str:
    """The Spanish version of one of Harbor's fixed messages, when lang is "es"."""
    return SPANISH.get(text, text) if lang == "es" else text


SAFETY_LINE_ES = (
    "Si está en peligro, comuníquese con los servicios de emergencia locales. "
    "Harbor complementa esos servicios y no los reemplaza."
)

SPANISH: dict[str, str] = {
    SAFETY_LINE: SAFETY_LINE_ES,
    URGENT_LINE: "Si está en peligro inmediato, llame al 911 o a los servicios de emergencia locales ahora.",
    "Harbor curated guidance": "Guía curada de Harbor",
    "No live source connected": "Sin fuente en vivo conectada",
    "Harbor did not retrieve an official record for this request.": (
        "Harbor no encontró un registro oficial para esta solicitud."
    ),
}

_GAPS_ES = {
    "shelter": (
        "refugios abiertos",
        "No tengo una lista en vivo de refugios abiertos y no voy a inventar una. "
        "Consulte la oficina local de manejo de emergencias o el mapa de refugios de la Cruz Roja "
        "Americana, o llame al 211. Si está en peligro, llame al 911.",
    ),
    "roads": (
        "cierres de carreteras",
        "No tengo una fuente en vivo de cierres de carreteras y no voy a adivinar qué carreteras "
        "están abiertas. Para los cierres, consulte el departamento de transporte de su estado o la "
        "oficina local de manejo de emergencias.",
    ),
    "power": (
        "cortes de luz",
        "No tengo un mapa en vivo de cortes de luz y no voy a adivinar dónde falta la electricidad. "
        "Consulte la compañía eléctrica que da servicio a esa dirección, o la página de cortes que "
        "indique la oficina local de manejo de emergencias.",
    ),
    "order": (
        "órdenes de evacuación",
        "No puedo ver si hay una orden de evacuación para usted y no voy a inventar una. "
        "Una orden viene de la oficina local de manejo de emergencias. Este chat no es esa orden.",
    ),
}

for _topic_id, _label, _guidance in gap_catalog():
    SPANISH[_label], SPANISH[_guidance] = _GAPS_ES[_topic_id]
