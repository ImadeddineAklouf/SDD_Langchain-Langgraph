"""Choix de l'architecture du workflow SDD (SDD_ARCHI) : un même dépôt, des graphes interchangeables.

- archi-0 : référence, LangGraph + Gardien (LLM sémantique) + Correcteur + porte humaine (sdd.graph) ;
- archi-1 : chaîne linéaire à registre de faits, vérification 100 % en code (sdd.archi1).

Les briques communes (modèles LLM et secours, coûts et Excel, environnement de test, interface, CLI) sont
partagées : seule l'architecture change, à armes égales.
"""
from __future__ import annotations

import os

ARCHIS = {
    "archi-0": "Référence : LangGraph + Gardien + Correcteur + porte humaine",
    "archi-1": "Registre de faits : extraction unique, contrôles en code, une relecture humaine",
}


def current() -> str:
    a = os.getenv("SDD_ARCHI", "archi-0").strip() or "archi-0"
    if a not in ARCHIS:
        raise ValueError(f"SDD_ARCHI={a} : architecture non implémentée (disponibles : {', '.join(ARCHIS)})")
    return a


def module(archi: str | None = None):
    a = archi or current()
    if a == "archi-1":
        from . import archi1 as m
    else:
        from . import graph as m
    return m


def build_graph(llm, out_dir, max_retries: int = 3, archi: str | None = None, **kw):
    """Construit le graphe de l'architecture choisie (mêmes arguments que sdd.graph.build_graph)."""
    return module(archi).build_graph(llm, out_dir, max_retries, **kw)


def supervised(archi: str | None = None) -> tuple[str, ...]:
    return module(archi).SUPERVISED


def uses_guardian(archi: str | None = None) -> bool:
    """Seule l'archi 0 a un Gardien LLM et un Correcteur."""
    return (archi or current()) == "archi-0"
