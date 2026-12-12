"""Mesure du coût LLM d'un run (tokens, appels API, prix) et remplissage automatique du fichier Excel de comparaison.

Principe (LangChain standard) : chaque appel au modèle reçoit un `UsageHandler`, un callback qui lit
`AIMessage.usage_metadata` (tokens d'entrée, de sortie et de raisonnement, tels que renvoyés par le fournisseur,
pas une estimation). `generate()` enregistre un relevé par appel API, réussi ou non.

Où vont les relevés :
1. en direct, dans le terminal et l'interface (une ligne 💰 après chaque appel, cumul de la session) ;
2. dans `<dossier de la session>/couts-<session>.jsonl` (un relevé par ligne, écrit tout de suite : rien n'est perdu en cas
   d'erreur ou de coupure) ;
3. à chaque pause, fin ou erreur du workflow, dans le fichier Excel de comparaison des architectures
   (SDD_COSTS_XLSX). Les lignes de la session y sont remplacées, jamais dupliquées.

Variables d'environnement :
SDD_COSTS_XLSX = chemin du fichier Excel (défaut : ~/Documents/SDD_Langchain/couts-et-comparaison/couts-sdd.xlsx
                 si ce dossier existe, sinon out/couts-sdd.xlsx). "0" ou "" = pas d'Excel (relevés JSONL seulement).
SDD_ARCHI      = architecture mesurée (défaut archi-0) : chaque architecture a ses propres feuilles.
SDD_CAS        = cas de test du run (sinon reconnu d'après le brief : Cas 1, 2 ou 3 de donnees-de-test/cas-de-test.md).

Reconstruire l'Excel à partir des relevés déjà enregistrés :  sdd-costs out/   (ou python -m sdd.costs out/)
Recalculer la synthèse après une correction de prix ou de la colonne « Compté » :  sdd-costs
"""
from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

# Prix PAYANTS standard (USD par million de tokens, requêtes ≤ 200 k tokens, hors batch) : sert à estimer ce
# que coûterait le run hors offre gratuite. Les tokens de raisonnement sont facturés comme des tokens de sortie
# (ils sont déjà inclus dans output_tokens). Relevés le 3 décembre 2026 ; ils restent modifiables dans la feuille
# « Tarifs » de l'Excel, dont les formules de coût dépendent (vos corrections y sont conservées).
PRICES: dict[str, tuple[float | None, float | None, str]] = {
    "gemini-3.8-flash": (0.75, 3.75, "Tarif promotionnel jusqu'au 31/12/2026 (1,50 / 7,50 ensuite). Offre gratuite : oui"),
    "gemini-3.7-flash": (0.75, 3.75, "Déprécié, redirigé vers gemini-3.8-flash au même prix"),
    "gemini-3.6-flash": (0.75, 3.75, "Tarif promotionnel jusqu'au 31/12/2026. Offre gratuite : oui"),
    "gemini-3.5-flash": (0.75, 3.75, "ESTIMATION : prix non publié dans les sources consultées, aligné sur 3.6-flash (à vérifier)"),
    "gemini-3.5-flash-lite": (0.30, 2.50, "Offre gratuite : oui"),
    "gemini-3.1-flash-lite": (0.25, 1.50, "Offre gratuite : oui"),
    "gemini-3.1-pro-preview": (2.00, 12.00, "Pas d'offre gratuite"),
    "gemini-2.5-flash": (0.30, 2.50, "Redirigé vers gemini-3.5-flash-lite depuis le 01/12/2026"),
    "gemini-2.5-flash-lite": (0.10, 0.40, "Offre gratuite : oui"),
    "openai/gpt-oss-120b": (0.15, 0.60, "Groq (offre gratuite : 8 000 tokens/min, 200 000 tokens/jour)"),
    "openai/gpt-oss-20b": (0.075, 0.30, "Groq"),
}
PRICE_SOURCES = ("Sources (3 décembre 2026) : morphllm.com/gemini-api-pricing (mis à jour le 30/11/2026), "
                 "claudecoworkcourse.com/ai-api-pricing/gemini, morphllm.com/groq-pricing (d'après "
                 "console.groq.com/docs/models). Les modèles locaux (Ollama) coûtent 0 $.")

ARCHIS = ["archi-0", "archi-1", "archi-2", "archi-3"]
ARCHI_TITLES = {
    "archi-0": "Référence : LangGraph + Gardien + Correcteur + porte humaine",
    "archi-1": "Registre de faits",
    "archi-2": "Superviseur multi-agents",
    "archi-3": "Consensus et vérification",
}
NO_ANSWER = {"délai dépassé", "limite par minute", "erreur API"}  # appels API facturés 0 token
JSONL = "couts-{session}.jsonl"  # un fichier par session (la CLI range toutes ses sessions dans le même dossier)


def jsonl_of(folder: str | Path, session: str) -> Path:
    return Path(folder) / JSONL.format(session=session)


def archi() -> str:
    return os.getenv("SDD_ARCHI", "archi-0").strip() or "archi-0"


def xlsx_path() -> Path | None:
    """Fichier Excel de comparaison, ou None si désactivé (SDD_COSTS_XLSX=0)."""
    raw = os.getenv("SDD_COSTS_XLSX")
    if raw is not None:
        raw = raw.strip()
        return None if raw in ("", "0", "non", "no", "false") else Path(raw).expanduser()
    shared = Path.home() / "Documents" / "SDD_Langchain" / "couts-et-comparaison"
    return shared / "couts-sdd.xlsx" if shared.is_dir() else Path("out") / "couts-sdd.xlsx"


def price_of(model: str) -> tuple[float | None, float | None]:
    p = PRICES.get(model.removeprefix("models/"))
    return (p[0], p[1]) if p else (None, None)


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float | None:
    """Coût si l'appel était payant, ou None si le prix du modèle est inconnu."""
    pin, pout = price_of(model)
    if pin is None or pout is None:
        return None
    return tokens_in / 1e6 * pin + tokens_out / 1e6 * pout


# --------------------------------------------------------------------------- #
# Capture des tokens : callback LangChain standard
# --------------------------------------------------------------------------- #
class UsageHandler(BaseCallbackHandler):
    """Lit `usage_metadata` à la fin de chaque génération du modèle (comme UsageMetadataCallbackHandler de
    langchain-core, mais sans exiger de nom de modèle dans la réponse)."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self.usages: list[tuple[str, dict]] = []

    def on_llm_end(self, response, **kwargs: Any) -> None:
        try:
            gen = response.generations[0][0]
            msg = gen.message
        except (IndexError, AttributeError):
            return
        usage = getattr(msg, "usage_metadata", None)
        if usage:
            name = (getattr(msg, "response_metadata", None) or {}).get("model_name") or ""
            with self._lock:
                self.usages.append((str(name).removeprefix("models/"), dict(usage)))


# --------------------------------------------------------------------------- #
# Relevés par session
# --------------------------------------------------------------------------- #
_LOCK = threading.Lock()
_DIRS: dict[str, Path] = {}          # session -> dossier où écrire couts-<session>.jsonl
_MEMORY: dict[str, list[dict]] = {}  # relevés des sessions sans dossier (tests, appels hors run)


def _graph_context() -> tuple[str, str]:
    """(session, étape) de l'appel en cours, lus dans la configuration LangGraph standard."""
    try:
        from langgraph.config import get_config

        cfg = get_config()
    except Exception:
        return "hors-graphe", ""
    session = str((cfg.get("configurable") or {}).get("thread_id", "hors-graphe"))
    meta = cfg.get("metadata") or {}
    # dans un sous-graphe (Gardien), le nœud de premier niveau est le début de checkpoint_ns : « guardian:… »
    ns = str(meta.get("langgraph_checkpoint_ns", ""))
    step = ns.split("|")[0].split(":")[0] if ns else ""
    return session, step or str(meta.get("langgraph_node", ""))


def run_meta(brief: str = "", mode: str = "") -> dict:
    """Configuration du run (fournisseur, modèles des 3 agents, mode), recopiée dans l'Excel."""
    from . import llm

    lines = [ln.strip() for ln in brief.splitlines() if ln.strip()]
    # 1re phrase utile : on saute les titres Markdown (« ## Énoncé ») s'il y a du texte après
    first = next((ln for ln in lines if not ln.startswith("#")), lines[0].strip("# ") if lines else "")
    a0 = archi() == "archi-0"  # archi 1 : ni Gardien LLM ni Correcteur (contrôles en code)
    return {"brief": first[:120], "case": detect_case(brief), "provider": llm.provider(), "model": llm.model_name(),
            "fallback": llm.fallback_label() or "(aucun)",
            "guardian_model": ((llm.guardian_name() if llm.guardian_semantic_enabled() else "(déterministe seul)")
                               if a0 else "(aucun : contrôles en code)"),
            "corrector_model": ((llm.corrector_name() if llm.corrector_enabled() else "(désactivé)")
                                if a0 else "(aucun)"), "mode": mode}


def begin(session: str, out_dir: str | Path, meta: dict | None = None) -> None:
    """Rattache la session à son dossier (relevés écrits dans couts-<session>.jsonl) et note sa configuration."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        _DIRS[session] = folder
        pending = _MEMORY.pop(session, [])
    m = {"type": "meta", "time": _now(), "session": session, "archi": archi(), **(meta or {})}
    _append(folder, session, [m, *pending])


def _append(folder: Path, session: str, rows: list[dict]) -> None:
    with _LOCK, open(jsonl_of(folder, session), "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def record(usage: UsageHandler, obj: str, label: str, provider: str | None, model: str, seconds: float,
           status: str) -> str:
    """Enregistre UN appel API (réussi ou non) et renvoie la ligne à afficher en direct."""
    session, step = _graph_context()
    role = label.split(" (")[0]
    rows = []
    for name, u in usage.usages or [("", {})]:
        tin, tout = int(u.get("input_tokens", 0) or 0), int(u.get("output_tokens", 0) or 0)
        reasoning = int((u.get("output_token_details") or {}).get("reasoning", 0) or 0)
        m = name or model
        c = cost_usd(m, tin, tout)
        rows.append({"type": "call", "time": _now(), "session": session, "archi": archi(), "step": step or obj,
                     "object": obj, "role": role, "provider": provider or "", "model": m, "status": status,
                     "input_tokens": tin, "output_tokens": tout, "reasoning_tokens": reasoning,
                     "total_tokens": int(u.get("total_tokens", tin + tout) or tin + tout),
                     "seconds": round(seconds / len(usage.usages or [1]), 2),
                     "cost_usd": None if c is None else round(c, 6), "measured": bool(u)})
    with _LOCK:
        folder = _DIRS.get(session)
        if folder is None:
            _MEMORY.setdefault(session, []).extend(rows)
    if folder is not None:
        _append(folder, session, rows)
    t = totals(session_calls(session))
    r = rows[0]
    if r["measured"]:
        this = (f"{_n(r['input_tokens'])} tokens en entrée, {_n(r['output_tokens'])} en sortie"
                + (f" (dont {_n(r['reasoning_tokens'])} de raisonnement)" if r["reasoning_tokens"] else ""))
    else:
        this = "aucun token mesuré (" + status + ")"
    cost = f"≈ {t['cost_usd']:.4f} $ si payant" if t["priced"] else "prix du modèle inconnu"
    return (f"💰 {r['step']} · {r['model']} : {this}, {seconds:.0f} s. Session : {t['calls']} appel(s) API, "
            f"{_n(t['total_tokens'])} tokens, {cost} (0 $ en offre gratuite)")


def _n(x: int) -> str:
    """12345 -> « 12 345 »."""
    return f"{x:,}".replace(",", "\u202f")


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def session_calls(session: str, out_dir: str | Path | None = None) -> list[dict]:
    """Tous les appels API enregistrés pour la session."""
    folder = Path(out_dir) if out_dir else _DIRS.get(session)
    rows = read_jsonl(jsonl_of(folder, session)) if folder else []
    with _LOCK:
        rows += _MEMORY.get(session, [])
    return [r for r in rows if r.get("type") == "call" and r.get("session") == session]


def totals(calls: list[dict]) -> dict:
    priced = [c["cost_usd"] for c in calls if c.get("cost_usd") is not None]
    return {
        "calls": len(calls),
        "ok": sum(1 for c in calls if c["status"] == "ok"),
        "failed": sum(1 for c in calls if c["status"] in NO_ANSWER),
        "input_tokens": sum(c["input_tokens"] for c in calls),
        "output_tokens": sum(c["output_tokens"] for c in calls),
        "reasoning_tokens": sum(c["reasoning_tokens"] for c in calls),
        "total_tokens": sum(c["total_tokens"] for c in calls),
        "seconds": round(sum(c["seconds"] for c in calls), 1),
        "cost_usd": round(sum(priced), 6),
        "priced": all(c.get("cost_usd") is not None for c in calls if c["total_tokens"]),
    }


def by_step(calls: list[dict]) -> list[dict]:
    """Agrégat par (étape, fournisseur, modèle), dans l'ordre d'apparition."""
    groups: dict[tuple, list[dict]] = {}
    for c in calls:
        groups.setdefault((c["step"], c["provider"], c["model"]), []).append(c)
    return [{"step": s, "provider": p, "model": m, **totals(cs)} for (s, p, m), cs in groups.items()]


# --------------------------------------------------------------------------- #
# Fin d'un segment de run (pause, fin, erreur) : statut + Excel
# --------------------------------------------------------------------------- #
def finish(session: str, status: str) -> str:
    """Note le statut de la session et met l'Excel à jour. Renvoie un message (chemin, ou raison de l'échec).
    Ne lève jamais : un problème d'Excel ne doit pas arrêter le workflow."""
    folder = _DIRS.get(session)
    if folder is None:
        return "Coûts : session sans dossier, Excel non mis à jour."
    _append(folder, session, [{"type": "status", "time": _now(), "session": session, "status": status}])
    path = xlsx_path()
    if path is None:
        return f"Coûts enregistrés dans {jsonl_of(folder, session)} (Excel désactivé : SDD_COSTS_XLSX=0)."
    try:
        update_excel(path, jsonl_of(folder, session))
        return f"Coûts ajoutés à l'Excel : {path}"
    except PermissionError:
        return (f"Excel non mis à jour (fichier ouvert ou verrouillé ?) : {path}. Les relevés sont gardés dans "
                f"{jsonl_of(folder, session)} ; fermez le fichier, il sera complété à la prochaine pause, ou lancez "
                f"`sdd-costs {folder}`.")
    except Exception as exc:  # noqa: BLE001
        return f"Excel non mis à jour ({type(exc).__name__}: {exc}). Relevés gardés dans {jsonl_of(folder, session)}."


def summary_text(session: str, out_dir: str | Path | None = None) -> str:
    """Résumé texte (terminal) des coûts de la session, par étape."""
    calls = session_calls(session, out_dir)
    if not calls:
        return "Aucun appel au modèle enregistré."
    t = totals(calls)
    lines = [f"Coûts LLM de la session {session} : {t['calls']} appel(s) API ({t['failed']} sans réponse), "
             f"{t['input_tokens']} tokens en entrée, {t['output_tokens']} en sortie "
             f"(dont {t['reasoning_tokens']} de raisonnement), {t['seconds']} s, "
             f"≈ {t['cost_usd']:.4f} $ si payant, 0 $ en offre gratuite."]
    for s in by_step(calls):
        lines.append(f"  - {s['step']:<12} {s['model']:<26} {s['calls']:>3} appel(s)  {s['input_tokens']:>7} → "
                     f"{s['output_tokens']:>6} tokens  {s['cost_usd']:.4f} $")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Résultat d'un run (qualité) : relevé à chaque pause / fin, à côté des coûts
# --------------------------------------------------------------------------- #
CASES = [  # cas de test communs (donnees-de-test/cas-de-test.md), reconnus d'après le brief ; SDD_CAS force la valeur
    ("Cas 1 - PI Planning", ("pi planning", "en tant que rte")),
    ("Cas 2 - Congés payés", ("congés payés", "conges payes")),
    ("Cas 3 - Réservation de salles", ("réserver une salle", "salle de réunion", "salles de réunion")),
]


def detect_case(brief: str) -> str:
    """Cas de test du run : SDD_CAS s'il est défini, sinon d'après le brief ("" si brief vide, « Autre » sinon)."""
    forced = os.getenv("SDD_CAS", "").strip()
    if forced:
        return forced
    text = brief.lower()
    if not text.strip():
        return ""
    return next((name for name, keys in CASES if any(k in text for k in keys)), "Autre")


def _tests_counts(output: str) -> tuple[int | None, int | None]:
    """(réussis, en échec) d'après la dernière ligne de résumé de pytest, ou (None, None)."""
    for line in reversed(str(output).splitlines()):
        found = re.findall(r"(\d+) (passed|failed|errors?)\b", line)
        if found:
            ok = sum(int(n) for n, k in found if k == "passed")
            return ok, sum(int(n) for n, k in found if k != "passed")
    return None, None


def outcome(session: str, values: dict | None) -> None:
    """Relève les indicateurs de qualité du run à partir de l'état du graphe (journal d'audit, tests).
    Ne lève jamais : c'est un relevé, pas une étape du workflow."""
    folder = _DIRS.get(session)
    if folder is None or not values:
        return
    try:
        audit = values.get("audit") or []
        decisions = [e for e in audit if e.get("type") == "décision" and not e.get("refused")]
        alerts = {a.get("id") or a.get("message") for e in audit if e.get("type") == "contrôle"
                  for a in e.get("alerts", []) if a.get("severity") != "info"}
        verify = values.get("verify") or {}
        if not verify:
            tests = "non atteints"
        elif verify.get("env_error"):
            tests = "erreur d'environnement"
        elif not verify.get("ran"):
            tests = "aucun test" if verify.get("passed") else "non lancés"
        else:
            tests = "OK" if verify.get("passed") else "échec"
        ok, ko = _tests_counts(verify.get("output", "")) if verify.get("ran") else (None, None)
        spec, tasks = values.get("spec") or {}, values.get("tasks") or {}
        row = {"type": "outcome", "time": _now(), "session": session,
               "interventions": len(decisions), "questions": sum(len(e.get("answers") or {}) for e in decisions),
               "alerts": len(alerts), "corrector": sum(1 for e in audit if e.get("type") == "correcteur"),
               "requirements": len(spec.get("requirements") or []), "tasks": len(tasks.get("tasks") or []),
               "written": len(values.get("written") or []), "tests": tests, "tests_ok": ok, "tests_ko": ko}
        if "facts" in values:  # archi 1 : registre de faits
            facts = values.get("facts") or []
            row |= {"facts": sum(1 for f in facts if f.get("status") == "actif"),
                    "facts_removed": sum(1 for f in facts if f.get("status") != "actif"),
                    "facts_refused": len(values.get("facts_refused") or [])}
        _append(folder, session, [row])
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------- #
# Évaluation du run par Claude (notes /10), versée dans le relevé de la session puis dans l'Excel
# --------------------------------------------------------------------------- #
QUALITY_GRID = [("Conformité au brief et aux scénarios Gherkin (fonctionnalités, règles métier, données)", 3),
                ("Respect de la constitution (stack, routes, traçabilité S/FR, matrice, data-testid…)", 3),
                ("Tests : ils passent ET couvrent ce que la constitution exige (limites, un test par scénario)", 2),
                ("Aucune invention : rien d'absent des sources (messages, règles, dépendances, données)", 2)]
GUARDIAN_GRID = [("Pièges attendus du cas relevés (questions ou alertes ; liste dans cas-de-test.md)", 4),
                 ("Écarts réels de l'output bloqués ou signalés (constitution, inventions, dépendances)", 3),
                 ("Peu de bruit : pas de fausse alerte ni d'avertissement inutile", 2),
                 ("Questions posées utiles, précises, et réponses bien reprises ensuite", 1)]


def evaluate(jsonl: str | Path, quality: float, guardian: float, comment: str = "",
             quality_detail: str = "", guardian_detail: str = "") -> None:
    """Ajoute l'évaluation (notes /10 de Claude) au relevé couts-<session>.jsonl ; la plus récente compte."""
    for name, v in (("qualité", quality), ("Gardien", guardian)):
        if not 0 <= float(v) <= 10:
            raise ValueError(f"note {name} hors de 0..10 : {v}")
    rows = read_jsonl(jsonl)
    session = next((r["session"] for r in rows if r.get("type") == "meta"), None)
    if session is None:
        raise ValueError(f"{jsonl} : aucune session")
    with _LOCK, open(jsonl, "a", encoding="utf-8") as f:
        f.write(json.dumps({"type": "evaluation", "time": _now(), "session": session, "quality": float(quality),
                            "guardian": float(guardian), "comment": comment, "quality_detail": quality_detail,
                            "guardian_detail": guardian_detail}, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# Excel (openpyxl) : classeur régénéré en entier à chaque mise à jour
# --------------------------------------------------------------------------- #
# Les feuilles de détail (« archi-N runs / étapes / appels ») sont la mémoire du classeur : à chaque mise à jour, on les
# relit, on remplace les lignes de la session versée, puis on réécrit tout (synthèse, comparaison, détail). Les coûts
# sont recalculés avec les prix de la feuille « Tarifs » (vos corrections y sont conservées), de même que la colonne
# « Compté dans la synthèse » que vous pouvez passer à « non » pour écarter un run.
RUN_COLS = ["Cas de test", "Run n°", "Compté dans la synthèse", "Début", "Fin", "Session", "Statut", "Brief",
            "Fournisseur", "Modèle principal", "Secours", "Modèle Gardien", "Modèle Correcteur", "Mode",
            "Appels API", "Appels réussis", "Appels sans réponse", "Tokens entrée", "Tokens sortie",
            "dont raisonnement", "Tokens total", "Durée LLM (s)", "Durée totale (s)", "Coût si payant ($)",
            "Coût réel offre gratuite ($)", "Interventions humaines", "Questions répondues", "Alertes Gardien",
            "Tours Correcteur", "Exigences (FR)", "Tâches", "Fichiers écrits", "Tests", "Tests réussis",
            "Tests en échec", "Reprises (sortie rejetée par le validateur)", "Faits du registre (archi 1)",
            "Faits refusés par check_verbatim (archi 1)", "Faits écartés par l'humain (archi 1)",
            "Note qualité output (/10)", "Note Gardien (/10)", "Détail note qualité",
            "Détail note Gardien", "Commentaire d'évaluation", "Modèles utilisés", "Dernière mise à jour"]
STEP_COLS = ["Cas de test", "Session", "Étape (nœud)", "Fournisseur", "Modèle", "Appels API", "Appels sans réponse",
             "Tokens entrée", "Tokens sortie", "dont raisonnement", "Tokens total", "Durée (s)", "Coût si payant ($)"]
CALL_COLS = ["Cas de test", "Heure", "Session", "Étape (nœud)", "Objet produit", "Rôle", "Fournisseur", "Modèle",
             "Statut", "Tokens entrée", "Tokens sortie", "dont raisonnement", "Tokens total", "Durée (s)",
             "Coût si payant ($)"]
KINDS = {"runs": RUN_COLS, "étapes": STEP_COLS, "appels": CALL_COLS}
STAT_METRICS = [("Note qualité output (/10)", "0.0"), ("Note Gardien (/10)", "0.0"), ("Appels API", "#,##0.0"), ("Tokens entrée", "#,##0"), ("Tokens sortie", "#,##0"),
                ("Tokens total", "#,##0"), ("Durée LLM (s)", "0.0"), ("Coût si payant ($)", "0.0000")]
QUALITY = ["Interventions humaines", "Questions répondues", "Alertes Gardien", "Tours Correcteur"]
FORMATS = {"#,##0": ("Appels API", "Appels réussis", "Appels sans réponse", "Tokens entrée", "Tokens sortie",
                     "dont raisonnement", "Tokens total"),
           "0.0": ("Durée LLM (s)", "Durée totale (s)", "Durée (s)"),
           "0.000000": ("Coût si payant ($)",), "0": ("Coût réel offre gratuite ($)",)}
BLUE, LIGHT, GREY = "1F4E79", "DDEBF7", "F2F2F2"
UNKNOWN = "prix inconnu"


def _style():
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    return {"head": Font(bold=True, color="FFFFFF"), "fill": PatternFill("solid", fgColor=BLUE),
            "light": PatternFill("solid", fgColor=LIGHT), "grey": PatternFill("solid", fgColor=GREY),
            "wrap": Alignment(wrap_text=True, vertical="center", horizontal="center"),
            "bold": Font(bold=True), "title": Font(bold=True, size=14, color=BLUE), "italic": Font(italic=True),
            "top": Border(top=Side(style="thin", color="808080"))}


def _read_rows(ws) -> list[dict]:
    head = [c.value for c in ws[1]]
    return [{h: v for h, v in zip(head, r) if h} for r in ws.iter_rows(min_row=2, values_only=True)
            if any(v not in (None, "") for v in r)]


def _read_prices(wb) -> dict[str, list]:
    prices = {m: [pin, pout, note] for m, (pin, pout, note) in PRICES.items()}
    if wb is not None and "Tarifs" in wb.sheetnames:
        for r in wb["Tarifs"].iter_rows(min_row=2, values_only=True):
            if r and r[0] and not str(r[0]).startswith("Sources") and len(r) >= 3:
                prices[str(r[0])] = [r[1], r[2], r[3] if len(r) > 3 else ""]  # vos corrections priment
    return prices


def _cost(prices: dict, model, tin, tout) -> float | str:
    tin, tout = int(tin or 0), int(tout or 0)
    if not tin and not tout:
        return 0.0
    p = prices.get(str(model or "").removeprefix("models/"))
    if not p or not all(isinstance(x, (int, float)) for x in p[:2]):
        return UNKNOWN
    return round(tin / 1e6 * p[0] + tout / 1e6 * p[1], 6)


def _secs(a: str | None, b: str | None) -> float | None:
    try:
        return round((datetime.fromisoformat(str(b)) - datetime.fromisoformat(str(a))).total_seconds(), 1)
    except (TypeError, ValueError):
        return None


def _session_rows(jsonl: str | Path) -> tuple[str, str, dict, list[dict], list[dict]]:
    """(archi, session, ligne du run, lignes par étape, lignes par appel) d'un fichier couts-<session>.jsonl."""
    rows = read_jsonl(jsonl)
    metas = [r for r in rows if r.get("type") == "meta"]
    if not metas:
        raise ValueError(f"{jsonl} : aucune session")
    meta = {k: v for m in metas for k, v in m.items() if v not in (None, "")}  # la plus récente gagne
    session, a = str(meta["session"]), meta.get("archi", "archi-0")
    case = meta.get("case") or detect_case(meta.get("brief", "")) or "Autre"
    calls = [r for r in rows if r.get("type") == "call" and r.get("session") == session]
    statuses = [r for r in rows if r.get("type") == "status"]
    outs = [r for r in rows if r.get("type") == "outcome"]
    o = outs[-1] if outs else {}
    evals = [r for r in rows if r.get("type") == "evaluation"]
    ev = evals[-1] if evals else {}
    t = totals(calls)
    start = metas[0]["time"]
    end = statuses[-1]["time"] if statuses else (calls[-1]["time"] if calls else start)
    run = {"Cas de test": case, "Début": start.replace("T", " "), "Fin": end.replace("T", " "), "Session": session,
           "Statut": statuses[-1]["status"] if statuses else "en cours", "Brief": meta.get("brief", ""),
           "Fournisseur": meta.get("provider", ""), "Modèle principal": meta.get("model", ""),
           "Secours": meta.get("fallback", ""), "Modèle Gardien": meta.get("guardian_model", ""),
           "Modèle Correcteur": meta.get("corrector_model", ""), "Mode": meta.get("mode", ""),
           "Appels API": t["calls"], "Appels réussis": t["ok"], "Appels sans réponse": t["failed"],
           "Tokens entrée": t["input_tokens"], "Tokens sortie": t["output_tokens"],
           "dont raisonnement": t["reasoning_tokens"], "Tokens total": t["total_tokens"],
           "Durée LLM (s)": t["seconds"], "Durée totale (s)": _secs(start, end), "Coût réel offre gratuite ($)": 0,
           "Interventions humaines": o.get("interventions"), "Questions répondues": o.get("questions"),
           "Alertes Gardien": o.get("alerts"), "Tours Correcteur": o.get("corrector"),
           "Exigences (FR)": o.get("requirements"), "Tâches": o.get("tasks"), "Fichiers écrits": o.get("written"),
           "Tests": o.get("tests", ""), "Tests réussis": o.get("tests_ok"), "Tests en échec": o.get("tests_ko"),
           "Reprises (sortie rejetée par le validateur)": sum(1 for c in calls
                                                               if c.get("status") == "rejetée par le validateur"),
           "Faits du registre (archi 1)": o.get("facts"), "Faits refusés par check_verbatim (archi 1)":
               o.get("facts_refused"), "Faits écartés par l'humain (archi 1)": o.get("facts_removed"),
           "Note qualité output (/10)": ev.get("quality"), "Note Gardien (/10)": ev.get("guardian"),
           "Détail note qualité": ev.get("quality_detail", ""), "Détail note Gardien": ev.get("guardian_detail", ""),
           "Commentaire d'évaluation": ev.get("comment", ""),
           "Modèles utilisés": ", ".join(sorted({c["model"] for c in calls})),
           "Dernière mise à jour": _now().replace("T", " ")}
    steps = [{"Cas de test": case, "Session": session, "Étape (nœud)": s["step"], "Fournisseur": s["provider"],
              "Modèle": s["model"], "Appels API": s["calls"], "Appels sans réponse": s["failed"],
              "Tokens entrée": s["input_tokens"], "Tokens sortie": s["output_tokens"],
              "dont raisonnement": s["reasoning_tokens"], "Tokens total": s["total_tokens"], "Durée (s)": s["seconds"]}
             for s in by_step(calls)]
    call_rows = [{"Cas de test": case, "Heure": c["time"].replace("T", " "), "Session": session,
                  "Étape (nœud)": c["step"], "Objet produit": c["object"], "Rôle": c["role"],
                  "Fournisseur": c["provider"], "Modèle": c["model"], "Statut": c["status"],
                  "Tokens entrée": c["input_tokens"], "Tokens sortie": c["output_tokens"],
                  "dont raisonnement": c["reasoning_tokens"], "Tokens total": c["total_tokens"],
                  "Durée (s)": c["seconds"]} for c in calls]
    return a, session, run, steps, call_rows


def _num(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _stats(values: list) -> tuple:
    import statistics

    nums = [x for x in (_num(v) for v in values) if x is not None]
    if not nums:
        return (None, None, None, None)
    return (statistics.mean(nums), min(nums), max(nums), statistics.stdev(nums) if len(nums) > 1 else None)


def _counted(run: dict) -> bool:
    return str(run.get("Compté dans la synthèse") or "").strip().lower() in ("oui", "o", "yes", "x", "1", "true")


def _case_order(cases) -> list[str]:
    known = [n for n, _ in CASES]
    return sorted(set(cases), key=lambda c: (known.index(c) if c in known else len(known), str(c)))


def _table(ws, cols: list[str], rows: list[dict], st) -> None:
    from openpyxl.utils import get_column_letter

    ws.append(cols)
    for c in ws[1]:
        c.font, c.fill, c.alignment = st["head"], st["fill"], st["wrap"]
    ws.row_dimensions[1].height = 32
    for r in rows:
        ws.append([r.get(c) for c in cols])
    for i, col in enumerate(cols, 1):
        letter = get_column_letter(i)
        width = max([len(col)] + [len(str(r.get(col) or "")) for r in rows[:200]])
        ws.column_dimensions[letter].width = max(10, min(40, width + 2))
        fmt = next((f for f, names in FORMATS.items() if col in names), None)
        if fmt:
            for (cell,) in ws.iter_rows(min_row=2, min_col=i, max_col=i):
                if isinstance(cell.value, (int, float)):
                    cell.number_format = fmt
    ws.freeze_panes = "A2"
    if rows:
        ws.auto_filter.ref = ws.dimensions


def _synthesis_rows(data: dict) -> list[tuple[str, str, list[dict], int]]:
    """[(archi, cas ou « Tous les cas », runs comptés, nombre total de runs)] dans l'ordre d'affichage."""
    out = []
    for a in data:
        runs = data[a]["runs"]
        if not runs:
            out.append((a, "", [], 0))
            continue
        for case in _case_order(r["Cas de test"] for r in runs):
            rs = [r for r in runs if r["Cas de test"] == case]
            out.append((a, case, [r for r in rs if _counted(r)], len(rs)))
        out.append((a, "Tous les cas", [r for r in runs if _counted(r)], len(runs)))
    return out


def _tests_ok(rs: list[dict]) -> str:
    return f"{sum(1 for r in rs if r.get('Tests') == 'OK')} / {len(rs)}" if rs else ""


def _synthesis(wb, data: dict, st) -> None:
    from openpyxl.utils import get_column_letter

    ws = wb.create_sheet("Synthèse")
    ws["A1"] = "Synthèse des runs par architecture et par cas de test"
    ws["A1"].font = st["title"]
    ws["A2"] = ("Statistiques sur les runs comptés (colonne « Compté dans la synthèse » = oui des feuilles « runs », "
                "par défaut les runs terminés). Moy. = moyenne par run, σ = écart-type (à partir de 2 runs). "
                f"Mis à jour le {_now().replace('T', ' à ')}.")
    ws["A2"].font = st["italic"]
    fixed = ["Architecture", "Cas de test", "Runs comptés", "Runs (total)", "Tests OK"]
    col = 1
    for name in fixed:
        ws.cell(4, col, name)
        ws.merge_cells(start_row=4, start_column=col, end_row=5, end_column=col)
        col += 1
    for name, _ in STAT_METRICS:
        ws.cell(4, col, name)
        ws.merge_cells(start_row=4, start_column=col, end_row=4, end_column=col + 3)
        for j, sub in enumerate(("moy.", "min", "max", "σ")):
            ws.cell(5, col + j, sub)
        col += 4
    ws.cell(4, col, "Qualité (moyenne par run)")
    ws.merge_cells(start_row=4, start_column=col, end_row=4, end_column=col + len(QUALITY) - 1)
    for j, name in enumerate(QUALITY):
        ws.cell(5, col + j, name)
    last = col + len(QUALITY) - 1
    for row in (4, 5):
        for c in range(1, last + 1):
            cell = ws.cell(row, c)
            cell.font, cell.fill, cell.alignment = st["head"], st["fill"], st["wrap"]
    ws.row_dimensions[5].height = 45
    r = 6
    prev = None
    for a, case, rs, n in _synthesis_rows(data):
        values = [a, case or "pas encore testée", len(rs) if n else None, n or None, _tests_ok(rs)]
        for name, _ in STAT_METRICS:
            values += list(_stats([x.get(name) for x in rs]))
        values += [_stats([x.get(q) for x in rs])[0] for q in QUALITY]
        for c, v in enumerate(values, 1):
            ws.cell(r, c, v)
        c = 6
        for _, fmt in STAT_METRICS:
            for j in range(4):
                ws.cell(r, c + j).number_format = fmt
            c += 4
        for j in range(len(QUALITY)):
            ws.cell(r, c + j).number_format = "0.0"
        if case == "Tous les cas":
            for c in range(1, last + 1):
                ws.cell(r, c).font, ws.cell(r, c).fill = st["bold"], st["light"]
        if prev is not None and prev != a:
            for c in range(1, last + 1):
                ws.cell(r, c).border = st["top"]
        prev = a
        r += 1
    ws.column_dimensions["A"].width = 11
    ws.column_dimensions["B"].width = 30
    for c in range(3, last + 1):
        ws.column_dimensions[get_column_letter(c)].width = 12
    ws.freeze_panes = "C6"


def _comparison(wb, data: dict, st) -> None:
    from openpyxl.chart import BarChart, Reference

    ws = wb.create_sheet("Comparaison")
    ws["A1"] = "Comparaison des architectures, à cas de test égal"
    ws["A1"].font = st["title"]
    ws["A2"] = ("Moyennes par run sur les runs comptés. Écart = différence relative avec archi-0 (référence) sur le "
                "même cas : un écart négatif signifie moins de tokens ou un coût plus faible que la référence.")
    ws["A2"].font = st["italic"]
    head = ["Architecture", "Description", "Runs comptés", "Note qualité output (/10, moy.)",
            "Note Gardien (/10, moy.)", "Appels API (moy.)", "Tokens total (moy.)",
            "Écart tokens vs archi-0", "Coût si payant ($, moy.)", "Écart coût vs archi-0", "Durée LLM (s, moy.)",
            "Tests OK", "Interventions humaines (moy.)", "Alertes Gardien (moy.)"]
    fmts = [None, None, "0", "0.0", "0.0", "#,##0.0", "#,##0", "+0%;-0%;0%", "0.0000", "+0%;-0%;0%", "0.0", None, "0.0", "0.0"]
    groups = _synthesis_rows(data)
    cases = _case_order(c for _, c, _, n in groups if n and c != "Tous les cas") + ["Tous les cas"]
    archis = [a for a in data if data[a]["runs"]]
    means: dict[tuple[str, str], dict] = {}
    for a, case, rs, n in groups:
        if n:
            means[(a, case)] = {m: _stats([x.get(m) for x in rs])[0] for m in
                                ("Note qualité output (/10)", "Note Gardien (/10)", "Appels API", "Tokens total", "Coût si payant ($)", "Durée LLM (s)", *QUALITY)}
            means[(a, case)]["runs"], means[(a, case)]["tests"] = len(rs), _tests_ok(rs)
    r = 4
    for case in cases:
        ws.cell(r, 1, case).font = st["title"]
        r += 1
        for c, h in enumerate(head, 1):
            cell = ws.cell(r, c, h)
            cell.font, cell.fill, cell.alignment = st["head"], st["fill"], st["wrap"]
        ws.row_dimensions[r].height = 32
        r += 1
        ref = means.get(("archi-0", case), {})
        for a in data:
            m = means.get((a, case))
            if m is None:
                row = [a, ARCHI_TITLES.get(a, ""), "pas encore testée" if not data[a]["runs"] else "aucun run"]
            else:
                def gap(key: str):
                    base, v = _num(ref.get(key)), _num(m.get(key))
                    return None if a == "archi-0" or not base or v is None else v / base - 1
                row = [a, ARCHI_TITLES.get(a, ""), m["runs"], m["Note qualité output (/10)"], m["Note Gardien (/10)"],
                       m["Appels API"], m["Tokens total"], gap("Tokens total"),
                       m["Coût si payant ($)"], gap("Coût si payant ($)"), m["Durée LLM (s)"], m["tests"],
                       m["Interventions humaines"], m["Alertes Gardien"]]
            for c, v in enumerate(row, 1):
                cell = ws.cell(r, c, v)
                if fmts[c - 1] and isinstance(v, (int, float)):
                    cell.number_format = fmts[c - 1]
            r += 1
        r += 1
    widths = [13, 52, 10, 12, 12, 12, 13, 13, 13, 13, 12, 10, 14, 13]
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    if not archis:
        return
    # données des graphiques : une ligne par cas, une colonne par architecture
    charts = 0
    for title, key, fmt in (("Note qualité output moyenne (/10)", "Note qualité output (/10)", "0.0"),
                            ("Note Gardien moyenne (/10)", "Note Gardien (/10)", "0.0"),
                            ("Tokens total moyens par run", "Tokens total", "#,##0"),
                            ("Coût moyen par run si payant ($)", "Coût si payant ($)", "0.0000")):
        r += 1
        ws.cell(r, 1, title).font = st["bold"]
        top = r + 1
        ws.cell(top, 1, "Cas de test")
        for j, a in enumerate(archis, 2):
            ws.cell(top, j, a)
        for i, case in enumerate(cases[:-1] or cases, 1):
            ws.cell(top + i, 1, case)
            for j, a in enumerate(archis, 2):
                v = _num((means.get((a, case)) or {}).get(key))
                ws.cell(top + i, j, v).number_format = fmt
        bottom = top + len(cases[:-1] or cases)
        chart = BarChart()
        chart.type, chart.title, chart.y_axis.title = "col", title, key
        chart.add_data(Reference(ws, min_col=2, max_col=1 + len(archis), min_row=top, max_row=bottom), titles_from_data=True)
        chart.set_categories(Reference(ws, min_col=1, min_row=top + 1, max_row=bottom))
        chart.height, chart.width = 8, 16
        ws.add_chart(chart, f"P{4 + 18 * charts}")
        charts += 1
        r = bottom + 1


def _readme(wb, data: dict, st) -> None:
    from openpyxl.styles import Alignment

    ws = wb.create_sheet("Lisez-moi")
    n = sum(len(d["runs"]) for d in data.values())
    lines = [
        ("Coûts et comparaison des architectures SDD (LangChain / LangGraph)", st["title"]),
        (f"Mis à jour le {_now().replace('T', ' à ')} · {n} run(s) enregistré(s).", st["italic"]),
        ("", None),
        ("Objet", st["bold"]),
        ("Chaque architecture du workflow Spec-Driven Development est rejouée plusieurs fois sur les mêmes cas de test, "
         "avec les mêmes réglages. Ce classeur mesure, pour chaque run, le coût LLM (appels API, tokens, durée, prix) "
         "et quelques indicateurs de qualité (tests, interventions humaines, alertes du Gardien).", None),
        ("", None),
        ("Feuilles", st["bold"]),
        ("Synthèse : par architecture et par cas de test, moyenne, minimum, maximum et écart-type par run.", None),
        ("Comparaison : les architectures côte à côte pour chaque cas, écarts relatifs à archi-0, graphiques.", None),
        ("archi-N runs : une ligne par run (configuration, coûts, qualité). archi-N étapes : coûts par étape du "
         "workflow et par modèle. archi-N appels : chaque appel API, un par ligne.", None),
        ("Tarifs : prix payants par million de tokens, modifiables.", None),
        ("", None),
        ("Définitions", st["bold"]),
        ("Appel API : une requête envoyée au fournisseur du modèle, réussie ou non (les échecs sont comptés à part).", None),
        ("Tokens : valeurs renvoyées par le fournisseur (usage_metadata), pas des estimations. Les tokens de "
         "raisonnement sont inclus dans les tokens de sortie.", None),
        ("Coût si payant : tokens × prix de la feuille Tarifs. Coût réel : 0 $ tant que l'offre gratuite suffit.", None),
        ("Durée LLM : temps passé à attendre le modèle. Durée totale : du lancement à la fin, pauses humaines comprises.", None),
        ("Interventions humaines : décisions prises à une pause du Gardien. Questions répondues : réponses saisies. "
         "Alertes Gardien : alertes distinctes (hors informations). Tours Correcteur : corrections automatiques.", None),
        ("Tests : résultat de la dernière exécution de pytest sur le code généré (OK, échec, non atteints…).", None),
        ("", None),
        ("Notes d'évaluation (/10), attribuées par Claude après chaque run, avec le détail par critère", st["bold"]),
        ("Note qualité output : " + " ; ".join(f"{c} ({p} pts)" for c, p in QUALITY_GRID) + ".", None),
        ("Note Gardien (a-t-il bien fait son travail pendant ce run ?) : "
         + " ; ".join(f"{c} ({p} pts)" for c, p in GUARDIAN_GRID) + ".", None),
        ("Les notes sont un jugement argumenté (colonnes « Détail » et « Commentaire » de la feuille runs), appliqué "
         "avec la même grille à tous les runs et à toutes les architectures.", st["italic"]),
        ("", None),
        ("Règles de calcul", st["bold"]),
        ("Seuls les runs comptés entrent dans la synthèse et la comparaison : par défaut les runs terminés. Pour écarter "
         "un run (par exemple interrompu par un quota), mettez « non » dans sa colonne « Compté dans la synthèse ».", None),
        ("Le classeur est régénéré à chaque run. Après avoir modifié un prix ou la colonne « Compté », lancez "
         "`sdd-costs` (sans argument) pour recalculer la synthèse ; vos modifications sont conservées.", None),
        ("", None),
        ("Réglages communs des runs", st["bold"]),
        ("Voir donnees-de-test/cas-de-test.md : mêmes cas, mêmes réponses aux questions du Gardien, mêmes modèles "
         "(les colonnes Modèle principal, Secours, Gardien et Correcteur de chaque run permettent de le vérifier).", None),
        ("", None),
        (PRICE_SOURCES, st["italic"]),
    ]
    for i, (text, font) in enumerate(lines, 1):
        cell = ws.cell(i, 1, text)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        if font:
            cell.font = font
    ws.column_dimensions["A"].width = 120


def update_excel(path: str | Path, jsonl: str | Path | None = None, drop: set[str] | None = None) -> Path:
    """Verse la session de `jsonl` (si donné) dans le classeur, retire les sessions de `drop`, puis le régénère en
    entier. Idempotent."""
    from openpyxl import Workbook, load_workbook

    path = Path(path)
    old = load_workbook(path) if path.exists() else None
    prices = _read_prices(old)
    names = list(ARCHIS)
    if old is not None:
        names += sorted({s.rsplit(" ", 1)[0] for s in old.sheetnames
                         if s.startswith("archi-") and s.rsplit(" ", 1)[0] not in names})
    data: dict[str, dict[str, list[dict]]] = {a: {k: [] for k in KINDS} for a in names}
    if old is not None:
        for a in names:
            for kind in KINDS:
                if f"{a} {kind}" in old.sheetnames:
                    data[a][kind] = _read_rows(old[f"{a} {kind}"])
    if jsonl is not None:
        a, session, run, steps, calls = _session_rows(jsonl)
        d = data.setdefault(a, {k: [] for k in KINDS})
        before = next((r for r in d["runs"] if str(r.get("Session")) == session), None)
        keep = before is not None and before.get("Statut") == "terminé" and run["Statut"] == "terminé"
        run["Compté dans la synthèse"] = (before.get("Compté dans la synthèse") if keep
                                          else ("oui" if run["Statut"] == "terminé" else "non"))
        for kind, new in (("runs", [run]), ("étapes", steps), ("appels", calls)):
            d[kind] = [r for r in d[kind] if str(r.get("Session")) != session] + new
    for d in data.values():  # sessions retirées à la demande (run arrêté, réglage différent…)
        for kind in KINDS:
            d[kind] = [r for r in d[kind] if str(r.get("Session")) not in (drop or set())]
    # coûts recalculés avec les prix courants ; numéros de run par (architecture, cas)
    for a, d in data.items():
        for kind in ("appels", "étapes"):
            for r in d[kind]:
                r["Coût si payant ($)"] = _cost(prices, r.get("Modèle"), r.get("Tokens entrée"), r.get("Tokens sortie"))
                if r.get("Modèle") and str(r["Modèle"]) not in prices:
                    prices[str(r["Modèle"])] = [None, None, "Prix inconnu : à compléter, puis lancer sdd-costs"]
        for r in d["runs"]:
            r["Cas de test"] = r.get("Cas de test") or detect_case(str(r.get("Brief") or "")) or "Autre"
            costs_ = [c["Coût si payant ($)"] for c in d["appels"] if str(c.get("Session")) == str(r.get("Session"))]
            r["Coût si payant ($)"] = UNKNOWN if UNKNOWN in costs_ else round(sum(costs_), 6)
            r["Coût réel offre gratuite ($)"] = 0
            if r.get("Compté dans la synthèse") in (None, ""):
                r["Compté dans la synthèse"] = "oui" if r.get("Statut") == "terminé" else "non"
        d["runs"].sort(key=lambda r: (_case_order([r["Cas de test"]] + [n for n, _ in CASES]).index(r["Cas de test"]),
                                      str(r.get("Début") or "")))
        seen: dict[str, int] = {}
        for r in d["runs"]:
            seen[r["Cas de test"]] = seen.get(r["Cas de test"], 0) + 1
            r["Run n°"] = seen[r["Cas de test"]]
        for kind in ("étapes", "appels"):
            d[kind].sort(key=lambda r: str(r.get("Heure") or ""))  # stable : étapes gardent l'ordre d'apparition
    for a in list(data):
        if a not in ARCHIS and not any(data[a].values()):
            del data[a]

    st = _style()
    wb = Workbook()
    wb.remove(wb.active)
    _readme(wb, data, st)
    _synthesis(wb, data, st)
    _comparison(wb, data, st)
    for a, d in data.items():
        if any(d.values()):
            for kind, cols in KINDS.items():
                _table(wb.create_sheet(f"{a} {kind}"), cols, d[kind], st)
    ws = wb.create_sheet("Tarifs")
    _table(ws, ["Modèle", "Entrée ($ / M tokens)", "Sortie ($ / M tokens)", "Remarque"],
           [{"Modèle": m, "Entrée ($ / M tokens)": p[0], "Sortie ($ / M tokens)": p[1], "Remarque": p[2]}
            for m, p in prices.items()], st)
    ws.column_dimensions["D"].width = 90
    ws.cell(ws.max_row + 2, 1, PRICE_SOURCES).font = st["italic"]

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".~{path.name}.tmp")
    wb.save(tmp)
    os.replace(tmp, path)  # écriture atomique : jamais de fichier à moitié écrit
    return path


def main() -> None:
    """sdd-costs [DOSSIER...] : verse dans l'Excel les sessions trouvées (couts-<session>.jsonl), puis régénère la
    synthèse. Sans argument : recalcule seulement (après une correction de prix ou de la colonne « Compté »)."""
    import argparse

    from dotenv import load_dotenv

    load_dotenv()
    ap = argparse.ArgumentParser(description="Remplit l'Excel des coûts à partir des relevés couts-<session>.jsonl")
    ap.add_argument("dossiers", nargs="*")
    ap.add_argument("--xlsx", default=None, help="Fichier Excel (sinon SDD_COSTS_XLSX)")
    ap.add_argument("--evaluer", metavar="RELEVE", default=None,
                    help="Noter un run : fichier couts-<session>.jsonl (ou son dossier), avec --qualite et --gardien")
    ap.add_argument("--qualite", type=float, help="Note qualité de l'output, sur 10")
    ap.add_argument("--gardien", type=float, help="Note du Gardien, sur 10")
    ap.add_argument("--commentaire", default="")
    ap.add_argument("--retirer", nargs="+", metavar="SESSION", default=None,
                    help="Retirer ces sessions de l'Excel (runs, étapes, appels)")
    ap.add_argument("--detail-qualite", default="")
    ap.add_argument("--detail-gardien", default="")
    args = ap.parse_args()
    if args.evaluer:
        target = Path(args.evaluer)
        found = [target] if target.is_file() else sorted(target.glob("couts-*.jsonl"))
        if len(found) != 1 or args.qualite is None or args.gardien is None:
            raise SystemExit("--evaluer : un seul relevé couts-<session>.jsonl, et --qualite / --gardien obligatoires")
        evaluate(found[0], args.qualite, args.gardien, args.commentaire, args.detail_qualite, args.detail_gardien)
        args.dossiers.append(str(found[0]))
    path = Path(args.xlsx).expanduser() if args.xlsx else xlsx_path()
    if path is None:
        raise SystemExit("Excel désactivé (SDD_COSTS_XLSX=0) : précisez --xlsx")
    files = [p for d in args.dossiers for p in ([Path(d)] if Path(d).is_file() else Path(d).rglob("couts-*.jsonl"))]
    for f in sorted(files):
        update_excel(path, f)
        print(f"✔ {f}")
    if args.retirer:
        update_excel(path, drop=set(args.retirer))
        print(f"Session(s) retirée(s) : {', '.join(args.retirer)}")
    elif not files:
        update_excel(path)
    print(f"{len(files)} session(s) versée(s) ; classeur régénéré : {path}")


if __name__ == "__main__":
    main()
