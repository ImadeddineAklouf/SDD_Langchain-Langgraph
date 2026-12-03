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

Reconstruire l'Excel à partir des relevés déjà enregistrés :  sdd-costs out/   (ou python -m sdd.costs out/)
"""
from __future__ import annotations

import json
import os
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
    return {"brief": first[:120], "provider": llm.provider(), "model": llm.model_name(),
            "fallback": llm.fallback_label() or "(aucun)",
            "guardian_model": (llm.guardian_name() if llm.guardian_semantic_enabled() else "(déterministe seul)"),
            "corrector_model": (llm.corrector_name() if llm.corrector_enabled() else "(désactivé)"), "mode": mode}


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
# Excel (openpyxl)
# --------------------------------------------------------------------------- #
RUN_COLS = ["Début", "Session", "Statut", "Brief", "Fournisseur", "Modèle principal", "Secours", "Modèle Gardien",
            "Modèle Correcteur", "Mode", "Appels API", "Appels réussis", "Appels sans réponse",
            "Tokens entrée", "Tokens sortie", "dont raisonnement", "Tokens total", "Durée LLM (s)",
            "Coût si payant ($)", "Coût réel offre gratuite ($)", "Modèles utilisés", "Dernière mise à jour"]
CALL_COLS = ["Heure", "Session", "Étape (nœud)", "Objet produit", "Rôle", "Fournisseur", "Modèle", "Statut",
             "Tokens entrée", "Tokens sortie", "dont raisonnement", "Tokens total", "Durée (s)", "Coût si payant ($)"]
STEP_COLS = ["Session", "Étape (nœud)", "Fournisseur", "Modèle", "Appels API", "Appels sans réponse",
             "Tokens entrée", "Tokens sortie", "dont raisonnement", "Tokens total", "Durée (s)", "Coût si payant ($)"]
CMP_COLS = ["Architecture", "Description", "Runs", "Runs terminés", "Appels API / run (moy.)",
            "Tokens entrée / run (moy.)", "Tokens sortie / run (moy.)", "Tokens total / run (moy.)",
            "Durée LLM / run (s, moy.)", "Coût si payant / run ($, moy.)", "Coût réel offre gratuite ($)",
            "Total appels API", "Total tokens", "Coût total si payant ($)"]


def _cost_formula(model_cell: str, in_cell: str, out_cell: str) -> str:
    look = "VLOOKUP({m},Tarifs!$A:$C,{i},FALSE)"
    return (f'=IFERROR({in_cell}/1000000*{look.format(m=model_cell, i=2)}'
            f'+{out_cell}/1000000*{look.format(m=model_cell, i=3)},"prix inconnu")')


def _sheet(wb, name: str, cols: list[str]):
    from openpyxl.styles import Alignment, Font, PatternFill

    if name in wb.sheetnames:
        return wb[name]
    ws = wb.create_sheet(name)
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F4E79")
        c.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "A2"
    for i, col in enumerate(cols, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = max(12, min(34, len(col) + 4))
    return ws


def _drop_session(ws, session: str, col: int) -> None:
    for r in range(ws.max_row, 1, -1):
        if str(ws.cell(r, col).value) == session:
            ws.delete_rows(r)


def _tarifs(wb, used: set[str]) -> None:
    ws = _sheet(wb, "Tarifs", ["Modèle", "Entrée ($ / M tokens)", "Sortie ($ / M tokens)", "Remarque"])
    known = {str(ws.cell(r, 1).value) for r in range(2, ws.max_row + 1)}
    for m, (pin, pout, note) in PRICES.items():
        if m not in known:  # on n'écrase jamais un prix corrigé à la main
            ws.append([m, pin, pout, note])
            known.add(m)
    for m in sorted(used - known):
        if m:
            ws.append([m, None, None, "Prix inconnu : à compléter (les coûts de ce modèle s'afficheront alors)"])
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["D"].width = 90
    note_row = ws.max_row + 2
    if not any(str(ws.cell(r, 1).value or "").startswith("Sources") for r in range(2, ws.max_row + 1)):
        ws.cell(note_row, 1, PRICE_SOURCES)


def _comparison(wb) -> None:
    from openpyxl.styles import Font

    if "Comparaison" in wb.sheetnames:
        del wb["Comparaison"]
    ws = _sheet(wb, "Comparaison", CMP_COLS)
    wb.move_sheet("Comparaison", offset=-wb.index(wb["Comparaison"]))
    for a in ARCHIS:
        runs = f"'{a} runs'"
        if f"{a} runs" not in wb.sheetnames:
            ws.append([a, ARCHI_TITLES.get(a, ""), "pas encore testée"])
            continue
        col = {name: wb[f"{a} runs"].cell(1, i).column_letter for i, name in enumerate(RUN_COLS, 1)}

        def avg(name: str) -> str:
            return f'=IFERROR(AVERAGE({runs}!{col[name]}:{col[name]}),"")'

        ws.append([a, ARCHI_TITLES.get(a, ""), f"=COUNTA({runs}!B:B)-1",
                   f'=COUNTIF({runs}!{col["Statut"]}:{col["Statut"]},"terminé")',
                   avg("Appels API"), avg("Tokens entrée"), avg("Tokens sortie"), avg("Tokens total"),
                   avg("Durée LLM (s)"), avg("Coût si payant ($)"), 0,
                   f"=SUM({runs}!{col['Appels API']}:{col['Appels API']})",
                   f"=SUM({runs}!{col['Tokens total']}:{col['Tokens total']})",
                   f"=SUM({runs}!{col['Coût si payant ($)']}:{col['Coût si payant ($)']})"])
    ws.column_dimensions["B"].width = 50
    ws.cell(ws.max_row + 2, 1, "Rempli automatiquement à chaque run (pause, fin ou erreur). Coûts « si payant » = "
                               "tokens × prix de la feuille Tarifs ; coût réel = 0 $ tant que l'on reste dans "
                               "l'offre gratuite.").font = Font(italic=True)


def update_excel(path: str | Path, jsonl: str | Path) -> Path:
    """Met à jour (ou crée) le classeur avec la session contenue dans `jsonl`. Idempotent."""
    from openpyxl import Workbook, load_workbook

    path = Path(path)
    rows = read_jsonl(jsonl)
    metas = [r for r in rows if r.get("type") == "meta"]
    if not metas:
        raise ValueError(f"{jsonl} : aucune session")
    meta = {k: v for m in metas for k, v in m.items() if v not in (None, "")}  # la plus récente gagne
    session, a = meta["session"], meta.get("archi", "archi-0")
    calls = [r for r in rows if r.get("type") == "call" and r.get("session") == session]
    statuses = [r for r in rows if r.get("type") == "status"]
    status = statuses[-1]["status"] if statuses else "en cours"

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        wb = load_workbook(path)
    else:
        wb = Workbook()
        wb.remove(wb.active)
    _tarifs(wb, {c["model"] for c in calls})

    ws_c = _sheet(wb, f"{a} appels", CALL_COLS)
    _drop_session(ws_c, session, 2)
    for c in calls:
        r = ws_c.max_row + 1
        ws_c.append([c["time"].replace("T", " "), session, c["step"], c["object"], c["role"], c["provider"],
                     c["model"], c["status"], c["input_tokens"], c["output_tokens"], c["reasoning_tokens"],
                     c["total_tokens"], c["seconds"], _cost_formula(f"G{r}", f"I{r}", f"J{r}")])
        ws_c.cell(r, 14).number_format = "0.000000"

    ws_s = _sheet(wb, f"{a} étapes", STEP_COLS)
    _drop_session(ws_s, session, 1)
    for s in by_step(calls):
        r = ws_s.max_row + 1
        ws_s.append([session, s["step"], s["provider"], s["model"], s["calls"], s["failed"], s["input_tokens"],
                     s["output_tokens"], s["reasoning_tokens"], s["total_tokens"], s["seconds"],
                     _cost_formula(f"D{r}", f"G{r}", f"H{r}")])
        ws_s.cell(r, 12).number_format = "0.000000"

    ws_r = _sheet(wb, f"{a} runs", RUN_COLS)
    _drop_session(ws_r, session, 2)
    t = totals(calls)
    appels = f"'{a} appels'"
    ws_r.append([metas[0]["time"].replace("T", " "), session, status, meta.get("brief", ""), meta.get("provider", ""),
                 meta.get("model", ""), meta.get("fallback", ""), meta.get("guardian_model", ""),
                 meta.get("corrector_model", ""), meta.get("mode", ""), t["calls"], t["ok"], t["failed"],
                 t["input_tokens"], t["output_tokens"], t["reasoning_tokens"], t["total_tokens"], t["seconds"],
                 f"=SUMIFS({appels}!N:N,{appels}!B:B,B{ws_r.max_row + 1})", 0,
                 ", ".join(sorted({c["model"] for c in calls})), _now().replace("T", " ")])
    ws_r.cell(ws_r.max_row, 19).number_format = "0.0000"

    _comparison(wb)
    order = ["Comparaison"] + [n for x in ARCHIS for n in (f"{x} runs", f"{x} étapes", f"{x} appels")
                               if n in wb.sheetnames] + ["Tarifs"]
    wb._sheets = [wb[n] for n in order] + [s for s in wb._sheets if s.title not in order]
    wb.calculation.fullCalcOnLoad = True  # Excel / Numbers recalculent les formules à l'ouverture
    tmp = path.with_name(f".~{path.name}.tmp")
    wb.save(tmp)
    os.replace(tmp, path)  # écriture atomique : jamais de fichier à moitié écrit
    return path


def main() -> None:
    """sdd-costs DOSSIER... : (re)verse dans l'Excel toutes les sessions trouvées (fichiers couts-<session>.jsonl)."""
    import argparse

    from dotenv import load_dotenv

    load_dotenv()
    ap = argparse.ArgumentParser(description="Remplit l'Excel des coûts à partir des relevés couts-<session>.jsonl")
    ap.add_argument("dossiers", nargs="+")
    ap.add_argument("--xlsx", default=None, help="Fichier Excel (sinon SDD_COSTS_XLSX)")
    args = ap.parse_args()
    path = Path(args.xlsx).expanduser() if args.xlsx else xlsx_path()
    if path is None:
        raise SystemExit("Excel désactivé (SDD_COSTS_XLSX=0) : précisez --xlsx")
    files = [p for d in args.dossiers for p in ([Path(d)] if Path(d).is_file() else Path(d).rglob("couts-*.jsonl"))]
    for f in sorted(files):
        update_excel(path, f)
        print(f"✔ {f}")
    print(f"{len(files)} session(s) versée(s) dans {path}")


if __name__ == "__main__":
    main()
