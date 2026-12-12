"""Archi 1 : chaîne linéaire à registre de faits (LangGraph standard, un seul StateGraph).

    sources ⚙ ─► extract_facts 🤖 ─► check_verbatim ⚙ ─► detect_conflicts ⚙ ─(conflit, question ?)─► gate ⏸ 👤
                                                                  │ (registre propre : figé)
                                                                  ▼
    specify 🤖 ─► plan 🤖 ─► tasks 🤖 ─► analyze ⚙ ─► implement 🤖 ─► apply_impl ⚙ ─► … ─► verify ⚙ ⇄ fix 🤖

1. Une seule extraction LLM produit le registre de faits FAIT-xxx, chacun avec une citation mot pour mot.
2. Le code refuse toute citation introuvable (check_verbatim, reprise bornée avec la liste des refus), reprend mot
   pour mot les phrases qu'aucun fait ne couvre (couverture inverse) et repère les conflits brief ↔ constitution.
3. L'humain relit le registre une fois (pause unique prévue, seulement s'il y a un conflit ou une question, ou en
   mode supervisé) : il tranche les conflits (faits écartés), répond aux questions (ses réponses deviennent des
   faits). Le registre est alors figé : le modèle ne peut plus rien y ajouter.
4. Chaque étape de génération ne reçoit que le registre (et l'artefact amont) et ne peut citer que des
   identifiants existants. Toute la vérification est du code : identifiants, couverture de chaque fait, textes
   exacts recopiés d'un fait, messages affichés par le code. En cas d'erreur, le message est renvoyé au modèle
   (reprise bornée) ; s'il persiste, l'humain est sollicité (même porte `gate`). Aucun LLM vérificateur.
"""
from __future__ import annotations

import operator
import os
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Iterable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .. import render
from ..graph import _add_human_input, _dump, _fmt_files, _now, _read_workspace, run_tests, same_question
from ..guardian import check_decision, check_verify, consolidate_alerts, make_alert
from ..ingest import split_statements
from ..llm import generate
from ..models import GateDecision, Implementation, Plan, SourceStatement, Spec, TaskList
from ..validators import _norm, analyze, fixable_files, topological_order, validate_fix
from . import prompts
from .checks import (
    ACTIVE, REMOVED, active, allowed_messages, check_verbatim, detect_conflicts, fact_sources, fact_text, impl_errors,
    keep_verified, next_fact_number, repair_spec_facts, uncovered_sources, validate_plan_facts, validate_spec_facts,
    validate_tasks_facts, verbatim_fact,
)
from .models import FactRegistry

__all__ = ["build_graph", "SUPERVISED"]

SUPERVISED = ("facts", "spec", "plan", "analyze", "impl", "verify")
NEXT = {"facts": "specify", "spec": "plan", "plan": "tasks", "analyze": "implement", "impl": "apply_impl", "verify": END}
STAGE_FILE = {"facts": "registre.md", "spec": "spec.md", "plan": "plan.md", "analyze": "analyze.md",
              "impl": "alerts.md", "verify": "verify.md"}
REDO_ORDER = ["detect_conflicts", "specify", "plan", "tasks", "implement", "fix", "verify"]


class RegistryState(TypedDict, total=False):
    brief: str
    constitution: str
    sources: list[dict]          # C-xxx, B-xxx (découpage), A-xxx / F-xxx (humain)
    registry_raw: dict           # sortie brute de l'extraction (avant check_verbatim)
    extract_errors: list[str]
    facts: list[dict]            # registre : {id, statement, source_id, quote, origin, status, by, reason?}
    facts_refused: list[dict]    # faits refusés par check_verbatim (citation introuvable…)
    questions: list[dict]        # questions de l'extraction encore sans réponse
    conflicts: list[dict]
    frozen: bool                 # registre figé : seul l'humain peut encore y toucher
    spec: dict
    spec_errors: list[str]
    plan: dict
    plan_errors: list[str]
    tasks: dict
    tasks_errors: list[str]
    task_order: list[str]
    current: int
    analysis: dict
    impl: dict
    impl_errors: list[str]
    verify: dict
    fix_attempts: int
    written: list[str]
    # --- contrôle et porte humaine (même charge utile que l'archi 0, l'interface est commune) ---
    stage: str
    alerts: list[dict]
    accepted: list[str]
    answered: list[str]
    decision: str
    redo: str
    gate_error: str | None
    audit: Annotated[list[dict], operator.add]


def fact_retries() -> int:
    """Reprises de l'extraction quand des citations sont introuvables (SDD_FACT_RETRIES, défaut 2)."""
    return int(os.getenv("SDD_FACT_RETRIES", "2"))


def _fmt_sources(sources: list[dict], origins=("brief", "constitution")) -> str:
    return "\n".join(f"[{s['id']}] ({s['origin']}) {s['text']}" for s in sources if s["origin"] in origins)


def fmt_registry(facts: list[dict]) -> str:
    """Le registre tel que le modèle le reçoit : seule « vérité » des étapes de génération."""
    return "\n".join(f"[{f['id']}] ({f['origin']}, {f['source_id']}) {fact_text(f)}" for f in active(facts))


def registry_md(state: dict) -> str:
    facts = state.get("facts") or []
    out = ["# Registre de faits\n",
           f"{len(active(facts))} fait(s) actif(s), {sum(1 for f in facts if f['status'] == REMOVED)} écarté(s), "
           f"{len(state.get('facts_refused') or [])} refusé(s) par le contrôle mot pour mot. "
           + ("**Registre figé.**" if state.get("frozen") else "Registre en relecture."), ""]
    if state.get("conflicts"):
        out.append("## ⛔ Conflits brief ↔ constitution\n")
        out += [f"- {c['message']}" for c in state["conflicts"]]
        out.append("")
    if state.get("questions"):
        out.append("## ❓ Questions\n")
        out += [f"- **{q['id']}** {q['question']} _(sources : {', '.join(q.get('source_ids', []))})_"
                for q in state["questions"]]
        out.append("")
    out += ["## Faits\n", "| Fait | Énoncé | Source | Citation exacte | Origine | Statut |", "|---|---|---|---|---|---|"]
    for f in facts:
        status = "✅ actif" if f["status"] == ACTIVE else f"🚫 écarté ({f.get('reason', '')})"
        cells = [f["id"], f["statement"], f["source_id"], f["quote"], f["by"], status]
        out.append("| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in cells) + " |")
    if state.get("facts_refused"):
        out += ["", "## Faits refusés par check_verbatim\n"]
        out += [f"- {f.get('id', '?')} ({f.get('source_id', '?')}) « {f.get('quote', '')} » : "
                + " ".join(f.get("reasons", [])) for f in state["facts_refused"]]
    out += ["", "## Sources\n"] + [f"- `{s['id']}` ({s['origin']}) {s['text']}" for s in state.get("sources", [])]
    return "\n".join(out) + "\n"


def _view(state: dict) -> dict:
    """Vue pour le rendu Markdown commun : les « sources » citées par la spec sont les faits."""
    return {**state, "sources": [s.model_dump() for s in fact_sources(state.get("facts") or [])]}


# --------------------------------------------------------------------------- #
def build_graph(
    llm, out_dir: str | Path = "out", max_retries: int = 3, checkpointer=None,
    max_fix_attempts: int = 3, require_tests: bool = False, fallback_llm=None,
    checkpoints: Iterable[str] = (), **_ignored: Any,
):
    """Construit le graphe de l'archi 1.

    checkpoints : étapes où l'on fait une pause même sans erreur (SUPERVISED = toutes, dont la relecture du
                  registre) ; vide = pause seulement sur conflit, question ou erreur persistante.
    Les paramètres propres à l'archi 0 (guardian_llm, corrector_llm, max_corrections) sont ignorés : l'archi 1
    n'a ni LLM vérificateur ni Correcteur.
    """
    out = Path(out_dir)
    ws = out / "workspace"
    checkpoints = set(checkpoints)
    gen = partial(generate, fallback_llm=fallback_llm)

    def report(state: dict, stage: str, alerts: list[dict], task_id: str | None = None) -> dict:
        """Alertes du contrôle en code de l'étape (consolidées avec les risques acceptés) + journal d'audit."""
        alerts = consolidate_alerts(alerts, state.get("accepted", []))
        entry = {"time": _now(), "type": "contrôle", "stage": stage, "task_id": task_id,
                 "alerts": [{k: a[k] for k in ("id", "code", "severity", "message")} for a in alerts]}
        render.write(out, "alerts.md", render.alerts_md(stage, alerts).replace("Rapport du Gardien",
                                                                                "Contrôles en code (archi 1)"))
        render.write(out, "audit.md", render.audit_md(state.get("audit", []) + [entry]))
        return {"alerts": alerts, "stage": stage, "audit": [entry], "gate_error": None}

    def errors_to_alerts(errs: list[str], stage: str, code: str, redo: str) -> list[dict]:
        return [make_alert(code, "blocking", stage, e, [], redo) for e in errs]

    def question_alerts(stage: str, questions: list[dict], redo: str) -> list[dict]:
        return [make_alert("QUESTION_OUVERTE", "blocking", stage,
                           f"{q['id']} sans réponse : « {q['question']} ». Continuer obligerait l'IA à deviner.",
                           [q["id"], *q.get("source_ids", [])], redo, key=q["question"], question=q)
                for q in questions]

    def unanswered(state: dict, questions: list[dict]) -> list[dict]:
        done = state.get("answered", []) + [s["text"].split(" Réponse :")[0] for s in state["sources"]
                                            if s["origin"] == "answer"]
        return [q for q in questions if _norm(q["question"]) not in done
                and not any(same_question(q["question"], d) for d in done)]

    # ---------------- 1. sources (déterministe) : constitution + brief ----------------
    def sources(state: RegistryState):
        srcs = split_statements(state.get("constitution", ""), "C", "constitution", unwrap=True)
        srcs += split_statements(state["brief"], "B", "brief", unwrap=True)
        data = [s.model_dump() for s in srcs]
        render.write(out, "sources.json", _dump(data))
        return {"sources": data, "facts": [], "facts_refused": [], "questions": [], "conflicts": [], "frozen": False,
                "current": 0, "written": [], "fix_attempts": 0, "accepted": [], "answered": []}

    # ---------------- 2. extract_facts (1 appel LLM, reprises bornées sur citations refusées) ----------------
    def extract_facts(state: RegistryState):
        srcs = [SourceStatement.model_validate(s) for s in state["sources"]]
        todo = [s.id for s in srcs if s.origin in ("brief", "constitution")]
        payload = (f"SOURCES :\n{_fmt_sources(state['sources'])}\n\n"
                   f"À COUVRIR ({len(todo)} sources, chacune par au moins un fait) : {', '.join(todo)}")
        reg, errs = gen(llm, FactRegistry, prompts.EXTRACT, payload, lambda r: check_verbatim(r, srcs), fact_retries())
        return {"registry_raw": reg.model_dump(), "extract_errors": errs}

    # ---------------- 3. check_verbatim (déterministe) : refus, couverture inverse, numérotation ----------------
    def check_verbatim_node(state: RegistryState):
        srcs = [SourceStatement.model_validate(s) for s in state["sources"]]
        reg = FactRegistry.model_validate(state["registry_raw"])
        facts, refused = keep_verified(reg, srcs)
        added = uncovered_sources(facts, state["sources"])
        facts += [verbatim_fact(0, s, "couverture inverse") for s in added]
        order = {s["id"]: i for i, s in enumerate(state["sources"])}
        facts.sort(key=lambda f: order[f["source_id"]])
        facts = [{**f, "id": f"FAIT-{i:03d}"} for i, f in enumerate(facts, 1)]
        known = {s.id for s in srcs}
        qs = [{"id": f"Q-{i:03d}", "question": q.question, "source_ids": [x for x in q.source_ids if x in known]}
              for i, q in enumerate(reg.questions, 1)]
        notes = [f"{len(refused)} fait(s) refusé(s) (citation introuvable ou termes ajoutés)"] if refused else []
        if added:
            notes.append(f"{len(added)} source(s) reprise(s) mot pour mot (aucun fait ne les couvrait) : "
                         + ", ".join(s["id"] for s in added))
        update: dict[str, Any] = {"facts": facts, "facts_refused": refused, "questions": unanswered(state, qs)}
        if notes:
            update["audit"] = [{"time": _now(), "type": "réparation", "stage": "facts",
                                "action": "check_verbatim et couverture inverse", "alerts": [], "answers": {},
                                "feedback": "", "refused": None, "justification": " ; ".join(notes)}]
        return update

    # ---------------- 4. detect_conflicts (déterministe) + bilan du registre ----------------
    def detect_conflicts_node(state: RegistryState):
        facts = state["facts"]
        conflicts = detect_conflicts(facts)
        alerts = []
        for i, c in enumerate(conflicts, 1):
            b_src, c_src = c["sources"]
            q = {"id": f"QC-{i:03d}", "source_ids": c["sources"],
                 "question": f"Conflit entre le brief {b_src} et la constitution {c_src} : que faut-il faire ?"}
            msg = (f"Conflit : {c['message']} Répondez à {q['id']} (la réponse devient un fait) et écartez le fait qui "
                   f"ne s'applique pas ({c['brief_fact']} ou {c['constitution_fact']}), ou acceptez le risque.")
            alerts.append(make_alert("CONFLIT_CONSTITUTION", "blocking", "facts", msg,
                                     [c["brief_fact"], c["constitution_fact"], *c["sources"]], "detect_conflicts",
                                     key=f"{c['brief_fact']}|{c['constitution_fact']}", question=q))
        questions = unanswered(state, state.get("questions") or [])
        alerts += question_alerts("facts", questions, "detect_conflicts")
        if state.get("facts_refused"):
            alerts.append(make_alert("FAITS_REFUSES", "info", "facts",
                                     f"{len(state['facts_refused'])} fait(s) refusé(s) par le contrôle mot pour mot : "
                                     "détail dans registre.md.", [], "detect_conflicts"))
        added = [f for f in facts if f["by"] == "couverture inverse"]
        if added:
            alerts.append(make_alert("COUVERTURE_INVERSE", "info", "facts",
                                     f"{len(added)} phrase(s) qu'aucun fait ne reprenait ajoutée(s) mot pour mot : "
                                     + ", ".join(f"{f['id']} ({f['source_id']})" for f in added), [],
                                     "detect_conflicts"))
        update = report(state, "facts", alerts)
        blocking = any(a["severity"] == "blocking" for a in update["alerts"])
        view = {**state, "conflicts": conflicts, "questions": questions, "frozen": not blocking}
        render.write(out, "registre.md", registry_md(view))
        render.write(out, "registre.json", _dump(facts))
        return {**update, "conflicts": conflicts, "questions": questions, "frozen": not blocking}

    # ---------------- 5. specify ----------------
    def specify(state: RegistryState):
        facts = state["facts"]
        answers = [f["id"] for f in active(facts) if f["origin"] == "answer"]
        payload = (f"REGISTRE DE FAITS :\n{fmt_registry(facts)}\n\n"
                   f"À CITER ({len(active(facts))} faits, chacun par au moins une exigence) : "
                   + ", ".join(f["id"] for f in active(facts))
                   + (f"\nDÉJÀ RÉPONDU (réponses humaines, ne repose pas ces questions) : {', '.join(answers)}"
                      if answers else ""))
        spec, errs = gen(llm, Spec, prompts.SPECIFY, payload, lambda s: validate_spec_facts(s, facts), max_retries)
        update: dict[str, Any] = {"frozen": True}
        if errs:  # le modèle n'a pas su corriger : réparation déterministe, sans rien inventer
            fixed, notes = repair_spec_facts(spec, facts)
            fixed_errs = validate_spec_facts(fixed, facts)
            if notes and len(fixed_errs) < len(errs):
                spec, errs = fixed, fixed_errs
                update["audit"] = [{"time": _now(), "type": "réparation", "stage": "spec",
                                    "action": "réparation automatique de la spec", "alerts": [], "answers": {},
                                    "feedback": "", "refused": None, "justification": " ; ".join(notes)}]
        s = spec.model_dump()
        s["open_questions"] = unanswered(state, s["open_questions"])
        alerts = errors_to_alerts(errs, "spec", "SPEC_INVALIDE", "specify")
        alerts += question_alerts("spec", s["open_questions"], "specify")
        update |= {"spec": s, "spec_errors": errs}
        rep = report({**state, **update, "audit": state.get("audit", []) + update.get("audit", [])}, "spec", alerts)
        view = _view({**state, "spec": s, "spec_errors": errs})
        render.write(out, "spec.md", render.spec_md(view, s["open_questions"]))
        render.write(out, "spec.json", _dump(s))
        return {**update, **rep, "audit": update.get("audit", []) + rep["audit"]}

    # ---------------- 6. plan ----------------
    def plan(state: RegistryState):
        facts, spec = state["facts"], Spec.model_validate(state["spec"])
        payload = f"REGISTRE DE FAITS :\n{fmt_registry(facts)}\n\nSPEC :\n{_dump(state['spec'])}"
        p, errs = gen(llm, Plan, prompts.PLAN, payload, lambda x: validate_plan_facts(x, spec, facts), max_retries)
        p = p.model_dump()
        p["open_questions"] = [{**q, "id": f"QP-{i:03d}"} for i, q in enumerate(unanswered(state, p["open_questions"]), 1)]
        alerts = errors_to_alerts(errs, "plan", "PLAN_INVALIDE", "plan")
        alerts += question_alerts("plan", p["open_questions"], "plan")
        render.write(out, "plan.md", render.plan_md({**state, "plan": p, "plan_errors": errs}))
        render.write(out, "plan.json", _dump(p))
        return {"plan": p, "plan_errors": errs, **report(state, "plan", alerts)}

    # ---------------- 7. tasks ----------------
    def tasks(state: RegistryState):
        facts = state["facts"]
        spec, p = Spec.model_validate(state["spec"]), Plan.model_validate(state["plan"])
        payload = f"SPEC :\n{_dump(state['spec'])}\n\nPLAN :\n{_dump(state['plan'])}"
        t, errs = gen(llm, TaskList, prompts.TASKS, payload,
                      lambda x: validate_tasks_facts(x, p, spec, facts, require_tests), max_retries)
        order = [x.id for x in t.tasks] if any("cycle" in e for e in errs) else topological_order(t)
        return {"tasks": t.model_dump(), "tasks_errors": errs, "task_order": order, "current": 0}

    # ---------------- 8. analyze (déterministe) ----------------
    def analyze_node(state: RegistryState):
        facts = state["facts"]
        spec, p, tl = Spec.model_validate(state["spec"]), Plan.model_validate(state["plan"]), \
            TaskList.model_validate(state["tasks"])
        res = analyze(spec, p, tl, fact_sources(facts), require_tests)
        groups = [("specify", "SPEC_INVALIDE", validate_spec_facts(spec, facts)),
                  ("plan", "PLAN_INVALIDE", validate_plan_facts(p, spec, facts)),
                  ("tasks", "TACHES_INVALIDES", validate_tasks_facts(tl, p, spec, facts, require_tests))]
        errors, alerts = [], []
        for redo, code, errs in groups:
            errs = [e for e in errs if e not in errors]
            errors += errs
            alerts += errors_to_alerts(errs, "analyze", code, redo)
        res = {"errors": errors, "warnings": res["warnings"]}
        alerts += [make_alert("ANALYSE", "info", "analyze", w, [], "tasks") for w in res["warnings"]]
        render.write(out, "tasks.md", render.tasks_md(state))
        render.write(out, "tasks.json", _dump(state["tasks"]))
        render.write(out, "analyze.md", render.analyze_md(state, res))
        return {"analysis": res, **report(state, "analyze", alerts)}

    # ---------------- 9. implement (une tâche à la fois) ----------------
    def implement(state: RegistryState):
        facts = state["facts"]
        tl = TaskList.model_validate(state["tasks"])
        tid = state["task_order"][state["current"]]
        task = next(t for t in tl.tasks if t.id == tid)
        reqs = [r for r in state["spec"]["requirements"] if r["id"] in task.requirement_ids]
        cited = {c["source_id"] for r in reqs for c in r["citations"]}
        cited |= {c["source_id"] for r in reqs for ac in r["acceptance_criteria"] for c in ac["citations"]}
        # faits de la tâche + toutes les règles de la constitution et les réponses humaines (elles s'appliquent partout)
        own = [f for f in active(facts) if f["id"] in cited or f["origin"] in ("constitution", "answer", "feedback")]
        items = [i for i in state["plan"]["items"] if i["id"] in task.plan_item_ids]
        payload = (
            f"TÂCHE :\n{task.model_dump_json()}\n\nEXIGENCES :\n{_dump(reqs)}\n\n"
            f"ÉLÉMENTS DU PLAN :\n{_dump(items)}\n\n"
            f"CHOIX TECHNIQUES :\n{_dump(state['plan'].get('tech_choices', []))}\n\n"
            f"FAITS :\n{fmt_registry(own)}\n\n"
            f"MESSAGES AUTORISÉS (seuls textes affichables, à l'identique) :\n{_dump(allowed_messages(facts))}\n\n"
            f"FICHIERS DU PROJET (déjà écrits) :\n{_fmt_files(_read_workspace(ws))}"
        )
        written = list(state.get("written", []))
        impl, errs = gen(llm, Implementation, prompts.IMPLEMENT + prompts.MESSAGES_RULE, payload,
                         lambda x: impl_errors(x, tl, tid, facts, state["plan"], written, require_tests), max_retries)
        alerts = errors_to_alerts(errs, "impl", "IMPL_INVALIDE", "implement")
        return {"impl": impl.model_dump(), "impl_errors": errs, **report(state, "impl", alerts, tid)}

    def apply_impl(state: RegistryState):
        written = list(state.get("written", []))
        for f in state["impl"]["files"]:
            render.write(ws, f["path"], f["content"])
            if f["path"] not in written:
                written.append(f["path"])
        return {"written": written, "current": state["current"] + 1}

    # ---------------- 10. verify (déterministe) ⇄ fix (LLM) ----------------
    def verify(state: RegistryState):
        res = run_tests(ws)
        render.write(out, "verify.md", f"# Vérification\n\nRésultat : {'✅ OK' if res['passed'] else '❌ échec'}\n\n"
                                       f"```\n{res['output']}\n```\n")
        final = res.get("env_error") or res["passed"] or state.get("fix_attempts", 0) >= max_fix_attempts
        upd: dict[str, Any] = {"verify": res, "stage": "verify"}
        if final:  # alertes seulement quand les corrections automatiques sont finies
            upd |= report(state, "verify", check_verify({"verify": res}, require_tests))
        else:
            upd["alerts"] = []
        return upd

    def fix(state: RegistryState):
        tl = TaskList.model_validate(state["tasks"])
        human = [f for f in active(state["facts"]) if f["origin"] in ("answer", "feedback")]
        payload = (
            f"SORTIE DES TESTS :\n{state['verify']['output']}\n\n"
            f"ALLOWED_FILES :\n{_dump(fixable_files(tl))}\n\n"
            f"FICHIERS DU PROJET :\n{_fmt_files(_read_workspace(ws))}\n\n"
            f"EXIGENCES :\n{_dump(state['spec']['requirements'])}\n\n"
            f"MESSAGES AUTORISÉS :\n{_dump(allowed_messages(state['facts']))}\n\n"
            f"RÉPONSES ET RETOURS HUMAINS :\n{fmt_registry(human) or '(aucun)'}"
        )
        patch, errs = gen(llm, Implementation, prompts.FIX + prompts.MESSAGES_RULE, payload,
                          lambda x: validate_fix(x, tl), max_retries)
        written = list(state.get("written", []))
        if not errs:
            for f in patch.files:
                render.write(ws, f.path, f.content)
                if f.path not in written:
                    written.append(f.path)
        return {"fix_attempts": state.get("fix_attempts", 0) + 1, "written": written}

    # ---------------- porte humaine (seule pause) ----------------
    def gate(state: RegistryState):
        stage, alerts = state["stage"], state.get("alerts", [])
        active_alerts = [a for a in alerts if a["severity"] != "info"]
        payload: dict[str, Any] = {
            "stage": stage, "archi": "archi-1",
            "kind": "alert" if active_alerts else "checkpoint",
            "blocking": any(a["severity"] == "blocking" for a in active_alerts),
            "alerts": active_alerts,
            "info": [a for a in alerts if a["severity"] == "info"],
            "open_questions": [a["question"] for a in active_alerts if a.get("question")],
            "file": str(out / STAGE_FILE[stage]),
            "gate_error": state.get("gate_error"),
            "errors": [a["message"] for a in active_alerts if a["severity"] == "blocking"],
            "warnings": [a["message"] for a in active_alerts if a["severity"] == "warning"],
            # registre : l'humain peut écarter des faits (conflits tranchés)
            "facts": [{"id": f["id"], "statement": f["statement"], "source_id": f["source_id"], "origin": f["origin"]}
                      for f in active(state.get("facts") or [])],
            "conflicts": state.get("conflicts", []) if stage == "facts" else [],
        }
        if stage == "impl":
            impl = state["impl"]
            payload |= {"task_id": impl["task_id"], "files": [f["path"] for f in impl["files"]],
                        "preview": {f["path"]: f["content"] for f in impl["files"]}}
        if stage == "verify":
            payload["passed"] = state["verify"]["passed"]
        raw = interrupt(payload)  # ⏸ pause : état sauvegardé par le checkpointer

        d = GateDecision.model_validate(raw)
        answers = {k: v.strip() for k, v in d.answers.items() if v.strip()}
        remove = [x.strip() for x in d.remove_facts if x.strip()]
        action = d.action
        if answers and action != "abort":
            action = "answer"  # des réponses saisies ne sont jamais perdues
        known = {f["id"] for f in active(state.get("facts") or [])}
        if action == "correct" and remove and not d.feedback.strip():
            error = None  # écarter des faits est une correction à part entière
        else:
            error = check_decision(action, answers, d.feedback, d.justification, alerts)
        if not error and (bad := sorted(set(remove) - known)):
            error = f"Fait(s) inconnu(s) ou déjà écarté(s) : {', '.join(bad)}."
        entry = {"time": _now(), "type": "décision", "stage": stage, "action": action,
                 "alerts": [a["id"] for a in active_alerts], "answers": answers, "feedback": d.feedback.strip(),
                 "justification": "; ".join(x for x in [d.justification.strip(),
                                                         f"faits écartés : {', '.join(remove)}" if remove else ""] if x),
                 "refused": error}
        render.write(out, "audit.md", render.audit_md(state.get("audit", []) + [entry]))
        if error:
            return {"decision": "invalid", "gate_error": error, "audit": [entry]}
        update: dict[str, Any] = {"decision": action, "gate_error": None, "audit": [entry]}
        facts = [dict(f) for f in state.get("facts") or []]
        changed = False
        if remove and action != "abort":
            why = d.justification.strip() or d.feedback.strip() or "; ".join(answers.values()) or "décision humaine"
            for f in facts:
                if f["id"] in remove:
                    f["status"], f["reason"] = REMOVED, why
            changed = True
        if action in ("answer", "correct"):
            qs = [a["question"] for a in active_alerts if a.get("question")]
            before = len(state["sources"])
            srcs = _add_human_input(state, answers, d.feedback, qs)
            n = next_fact_number(facts)
            for s in srcs[before:]:  # réponses et retours humains : faits recopiés mot pour mot, sans LLM
                facts.append(verbatim_fact(n, s, "humain"))
                n += 1
            changed = changed or len(srcs) > before
            update["sources"] = srcs
            update["answered"] = state.get("answered", []) + [_norm(q["question"]) for q in qs if q["id"] in answers]
            if stage == "facts":
                update["questions"] = [q for q in state.get("questions") or [] if q["id"] not in answers]
        elif action in ("accept_risk", "continue"):
            update["accepted"] = state.get("accepted", []) + [a["id"] for a in active_alerts]
        if changed:
            update["facts"] = facts
            render.write(out, "registre.md", registry_md({**state, **update}))
            render.write(out, "registre.json", _dump(facts))
        if action in ("answer", "correct"):
            if stage == "facts":
                update["redo"] = "detect_conflicts"
            elif changed and stage in ("spec", "plan", "analyze"):
                update["redo"] = "specify"  # un nouveau fait doit être cité : la spec est refaite
            else:
                targets = [a["redo"] for a in active_alerts if a["redo"] in REDO_ORDER]
                update["redo"] = min(targets, key=REDO_ORDER.index) if targets else \
                    {"impl": "implement", "verify": "fix"}.get(stage, "specify")
            if update["redo"] == "fix":
                update["fix_attempts"] = 0
        elif changed:  # faits écartés en continuant : le registre change, on recontrôle
            update["redo"] = "detect_conflicts" if stage == "facts" else "specify"
            update["decision"] = "correct"
        return update

    # ---------------- routage ----------------
    def needs_gate(state: RegistryState) -> bool:
        return any(a["severity"] != "info" for a in state.get("alerts", [])) or state["stage"] in checkpoints

    def route_checked(state: RegistryState):
        return "gate" if needs_gate(state) else NEXT[state["stage"]]

    def route_gate(state: RegistryState):
        d = state["decision"]
        if d == "invalid":
            return "gate"
        if d == "abort":
            return END
        if d in ("continue", "accept_risk"):
            return NEXT[state["stage"]]
        return state["redo"]

    def route_apply(state: RegistryState):
        return "implement" if state["current"] < len(state["task_order"]) else "verify"

    def route_verify(state: RegistryState):
        v = state["verify"]
        if not v.get("env_error") and not v["passed"] and state.get("fix_attempts", 0) < max_fix_attempts:
            return "fix"
        return "gate" if needs_gate(state) else END

    g = StateGraph(RegistryState)
    g.add_node("sources", sources)
    g.add_node("extract_facts", extract_facts)
    g.add_node("check_verbatim", check_verbatim_node)
    g.add_node("detect_conflicts", detect_conflicts_node)
    g.add_node("specify", specify)
    g.add_node("plan", plan)
    g.add_node("tasks", tasks)
    g.add_node("analyze", analyze_node)
    g.add_node("implement", implement)
    g.add_node("apply_impl", apply_impl)
    g.add_node("verify", verify)
    g.add_node("fix", fix)
    g.add_node("gate", gate)

    g.add_edge(START, "sources")
    g.add_edge("sources", "extract_facts")
    g.add_edge("extract_facts", "check_verbatim")
    g.add_edge("check_verbatim", "detect_conflicts")
    for node, nxt in (("detect_conflicts", "specify"), ("specify", "plan"), ("plan", "tasks"),
                      ("analyze", "implement"), ("implement", "apply_impl")):
        g.add_conditional_edges(node, route_checked, ["gate", nxt])
    g.add_edge("tasks", "analyze")
    g.add_conditional_edges("apply_impl", route_apply, ["implement", "verify"])
    g.add_conditional_edges("verify", route_verify, ["fix", "gate", END])
    g.add_edge("fix", "verify")
    g.add_conditional_edges("gate", route_gate, ["gate", "detect_conflicts", "specify", "plan", "tasks", "implement",
                                                 "apply_impl", "fix", "verify", END])
    return g.compile(checkpointer=checkpointer)
