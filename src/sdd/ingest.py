"""Découpage déterministe (sans LLM) d'un texte en énoncés sources numérotés."""
from __future__ import annotations

import re

from .models import SourceStatement

_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_TABLE_RULE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")  # |---|---| : mise en forme, pas un énoncé
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9])")
_FENCE = re.compile(r"^\s*(```|~~~)")  # délimiteur de bloc de code Markdown : mise en forme, pas un énoncé
_CONT = re.compile(r"^\s*[a-zà-öø-ÿ(`«]")  # suite d'une phrase repliée : minuscule, parenthèse, code, guillemet


def unwrap_lines(text: str) -> list[str]:
    """Lignes logiques : une phrase repliée sur plusieurs lignes (retour à la ligne au milieu d'une phrase)
    est recollée, et les délimiteurs de blocs de code (``` ou ~~~) sont retirés.

    Une ligne prolonge la précédente si la précédente ne finit pas une phrase (. ! ? :) et si elle commence
    par une minuscule, une parenthèse, un accent grave ou un guillemet. Les titres, puces, lignes de tableau
    et lignes vides commencent toujours une nouvelle ligne logique."""
    out: list[str] = []
    for raw in text.splitlines():
        if _FENCE.match(raw):
            out.append("")  # coupe : un bloc de code ne se recolle pas à ce qui précède
            continue
        line = raw.strip()
        prev = out[-1] if out else ""
        if (line and prev and _CONT.match(line) and not _BULLET.match(raw) and not prev.startswith(("#", "|"))
                and not prev.rstrip().endswith((".", "!", "?", ":"))):
            out[-1] = f"{prev.rstrip()} {line}"
        else:
            out.append(line)
    return out


def split_statements(text: str, prefix: str, origin: str, start: int = 1, unwrap: bool = False) -> list[SourceStatement]:
    """`unwrap=True` (archi 1) : phrases repliées recollées et blocs ``` ignorés (voir unwrap_lines). L'archi 0
    garde le découpage historique, pour que ses runs déjà mesurés restent comparables."""
    out: list[SourceStatement] = []
    n = start
    for line in (unwrap_lines(text) if unwrap else text.splitlines()):
        line = line.strip()
        if not line or line.startswith("#") or _TABLE_RULE.match(line):
            continue
        line = _BULLET.sub("", line)
        for sent in _SENT.split(line):
            sent = sent.strip()
            if sent:
                out.append(SourceStatement(id=f"{prefix}-{n:03d}", text=sent, origin=origin))
                n += 1
    return out
