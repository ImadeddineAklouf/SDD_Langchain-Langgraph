"""Archi 1 : schémas Pydantic du registre de faits.

Le registre est la seule « vérité » transmise aux étapes de génération : un fait est une information atomique
tirée d'UNE source (C-xxx, B-xxx, A-xxx, F-xxx), avec une citation copiée mot pour mot que le code vérifie.

Préfixe des faits : FAIT-xxx (F-xxx désigne déjà les retours humains, comme dans l'archi 0).
"""
from __future__ import annotations

from pydantic import Field

from ..models import OpenQuestion, Strict

FACT_PREFIX = "FAIT"


class Fact(Strict):
    id: str = Field(description="FAIT-001, FAIT-002, ... (renuméroté par le code)")
    statement: str = Field(description="Le fait, en reprenant les mots de la source ; reformulation minimale")
    source_id: str = Field(description="Id de la source d'où vient le fait : C-xxx, B-xxx, A-xxx ou F-xxx")
    quote: str = Field(description="Extrait COPIÉ MOT POUR MOT de cette source (sous-chaîne exacte)")


class FactRegistry(Strict):
    """Sortie de l'unique appel d'extraction : des faits sourcés et, au besoin, des questions (jamais de réponse)."""
    facts: list[Fact]
    questions: list[OpenQuestion] = Field(default_factory=list, max_length=8,
                                          description="Ambiguïtés qui empêcheraient de spécifier sans supposer")
