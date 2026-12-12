"""Archi 1 : contrôles 100 % déterministes (aucun LLM vérificateur).

- check_verbatim     : chaque fait cite mot pour mot la source annoncée (sinon il est refusé) ;
- couverture inverse : chaque phrase du brief et de la constitution est reprise par au moins un fait ;
- detect_conflicts   : une interdiction de la constitution (« Pas de… », « Aucun… ») contre un fait du brief ;
- validateurs de génération : identifiants existants, couverture de chaque fait, littéraux recopiés ;
- contrôle du code : tout message affiché vient du registre, plus les contrôles de code de l'archi 0
  (dépendances non sourcées, fichiers de données inventés, tests factices, SQLite « :memory: »).
Chaque fonction renvoie des erreurs lisibles : elles sont renvoyées au modèle (reprise bornée), puis à l'humain.
"""
from __future__ import annotations

import ast
import re

from ..models import Citation, Implementation, Plan, Requirement, SourceStatement, Spec, TaskList
from ..validators import _norm, _strip_accents, _tokens, grounding_ratio, repair_spec, validate_plan, validate_spec, \
    validate_tasks, is_test_file
from .models import FACT_PREFIX, FactRegistry

MIN_GROUNDING = 0.7
ACTIVE = "actif"
REMOVED = "écarté"


# --------------------------------------------------------------------------- #
# Registre : faits sourcés
# --------------------------------------------------------------------------- #
def fact_id(n: int) -> str:
    return f"{FACT_PREFIX}-{n:03d}"


def active(facts: list[dict]) -> list[dict]:
    return [f for f in facts if f.get("status", ACTIVE) == ACTIVE]


def fact_errors(f, src: dict[str, SourceStatement]) -> list[str]:
    """Erreurs d'un fait : source inconnue, citation qui n'est pas mot pour mot, énoncé qui ajoute des termes."""
    where = f"{f.id} ({f.source_id})"
    if f.source_id not in src:
        return [f"{where} : source inconnue '{f.source_id}'."]
    text = src[f.source_id].text
    errs = []
    if len(_norm(f.quote)) < 2 or _norm(f.quote) not in _norm(text):
        errs.append(f"{where} : la citation « {f.quote} » n'est pas un extrait mot pour mot de {f.source_id} "
                    f"(« {text} »). Recopie un passage exact.")
    ratio, unknown = grounding_ratio(f.statement, [text])
    if ratio < MIN_GROUNDING:
        errs.append(f"{where} : l'énoncé ajoute des termes absents de la source {sorted(unknown)} "
                    f"(ancrage {ratio:.0%}). Reprends les mots de la source.")
    errs += literal_errors(where, f.statement, _norm(text))
    return errs


def check_verbatim(reg: FactRegistry, sources: list[SourceStatement]) -> list[str]:
    """Validateur de l'extraction : toutes les erreurs de faits, renvoyées au modèle pour une nouvelle extraction."""
    src = {s.id: s for s in sources}
    errs = [e for f in reg.facts for e in fact_errors(f, src)]
    errs += [f"{q.id} : source inconnue '{sid}'." for q in reg.questions for sid in q.source_ids if sid not in src]
    if not reg.facts:
        errs.append("Aucun fait extrait.")
    return errs


def keep_verified(reg: FactRegistry, sources: list[SourceStatement]) -> tuple[list[dict], list[dict]]:
    """Faits gardés (renumérotés FAIT-001…, dans l'ordre des sources) et faits refusés (avec le motif)."""
    src = {s.id: s for s in sources}
    order = {s.id: i for i, s in enumerate(sources)}
    kept, refused = [], []
    for f in reg.facts:
        errs = fact_errors(f, src)
        if errs:
            refused.append({**f.model_dump(), "reasons": errs})
        else:
            kept.append(f)
    kept.sort(key=lambda f: order[f.source_id])  # tri stable : l'ordre du modèle est gardé pour une même source
    facts = [{"id": fact_id(i), "statement": f.statement.strip(), "source_id": f.source_id, "quote": f.quote.strip(),
              "origin": src[f.source_id].origin, "status": ACTIVE, "by": "extraction"}
             for i, f in enumerate(kept, 1)]
    return facts, refused


def verbatim_fact(n: int, s: dict, by: str) -> dict:
    """Fait recopié mot pour mot d'une source (sans LLM) : couverture inverse et réponses humaines."""
    return {"id": fact_id(n), "statement": s["text"], "source_id": s["id"], "quote": s["text"], "origin": s["origin"],
            "status": ACTIVE, "by": by}


def uncovered_sources(facts: list[dict], sources: list[dict]) -> list[dict]:
    """Couverture inverse : sources (brief, constitution) qu'aucun fait ne reprend, même écarté."""
    cited = {f["source_id"] for f in facts}
    return [s for s in sources if s["origin"] in ("brief", "constitution") and s["id"] not in cited]


def next_fact_number(facts: list[dict]) -> int:
    nums = [int(m.group(1)) for f in facts if (m := re.match(rf"{FACT_PREFIX}-(\d+)$", f["id"]))]
    return max(nums, default=0) + 1


def fact_text(f: dict) -> str:
    """Texte d'un fait tel que les étapes de génération peuvent le citer : énoncé + citation exacte."""
    if _norm(f["quote"]) == _norm(f["statement"]):
        return f["statement"]
    return f"{f['statement']} — « {f['quote']} »"


def fact_sources(facts: list[dict]) -> list[SourceStatement]:
    """Les faits actifs vus comme des sources citables (FAIT-xxx) : les validateurs de l'archi 0 s'appliquent."""
    return [SourceStatement(id=f["id"], text=fact_text(f), origin=f["origin"]) for f in active(facts)]


# --------------------------------------------------------------------------- #
# Détection de conflits brief ↔ constitution (déterministe)
# --------------------------------------------------------------------------- #
# Concepts fréquemment interdits par une constitution, avec leurs formulations usuelles (liste fermée, comme
# les imports connus de testenv) : « Pas d'authentification » doit attraper « se connecte avec son mot de passe ».
CONCEPTS: dict[str, list[str]] = {
    "authentification": ["authentification", "authentifier", "authentifie", "se connecte", "se connecter",
                         "connexion", "login", "mot de passe", "mots de passe", "identifiants de connexion"],
    "e-mail": ["e-mail", "e-mails", "email", "emails", "mail", "mails", "courriel", "courriels", "smtp"],
    "interface web": ["interface web", "site web", "page web", "navigateur", "html"],
    "interface graphique": ["interface graphique", "fenetre", "gui", "tkinter"],
    "réseau": ["reseau", "internet", "service externe", "api externe", "appel externe", "webhook"],
    "base de données": ["base de donnees", "sqlite", "sql", "database", "postgresql", "mysql"],
    "déploiement": ["deploiement", "deployer", "deploye", "mise en production", "docker", "cloud"],
    "framework": ["framework", "frameworks"],
}
_NEG = re.compile(r"^\s*(?:pas\s+d[e']|pas\s+de\s|aucun(?:e|s|es)?\s|sans\s|jamais\s|interdit|ni\s+d[e']|ni\s)", re.I)
_GENERIC = {"donnees", "donnee", "application", "service", "fichier", "fichiers", "utilisateur", "inutile", "reelle",
            "reel", "appel", "envoi", "ecran", "module", "python", "seule", "seul", "possible", "demo"}


def _plain(text: str) -> str:
    return _strip_accents(_norm(text)).replace("’", "'")


def _has(text: str, kw: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(kw)}(?![\w-])", text) is not None


def prohibitions(text: str) -> list[str]:
    """Clauses d'interdiction d'un texte : « Pas d'authentification. Pas d'envoi d'e-mail ni d'appel… »."""
    out = []
    for sent in re.split(r"[.;\n]", _plain(text)):
        for clause in re.split(r",|\bet\b(?=\s+(?:pas|aucun|sans))|\s(?=ni\s)", sent):
            if _NEG.match(clause):
                out.append(clause.strip())
    return out


def _terms(clause: str) -> tuple[set[str], set[str]]:
    """(concepts nommés par la clause, mots rares de la clause)."""
    concepts = {c for c, kws in CONCEPTS.items() if any(_has(clause, k) for k in kws)}
    words = {w for w in _tokens(clause) if len(w) >= 6 and w not in _GENERIC
             and not any(_has(w, k) for kws in CONCEPTS.values() for k in kws)}
    words -= {"aucun", "aucune", "jamais", "interdit"}
    return concepts, words


def detect_conflicts(facts: list[dict]) -> list[dict]:
    """Paires (fait du brief, fait de la constitution) en conflit : la constitution interdit ce que le brief demande.

    Un fait du brief qui est lui-même une interdiction n'est pas en conflit. La décision revient à l'humain
    (« l'IA signale au lieu de trancher ») : ce contrôle ne fait que repérer."""
    found, seen = [], set()
    rules = [(f, c) for f in active(facts) if f["origin"] == "constitution"
             for c in prohibitions(f["quote"] + ". " + f["statement"])]
    for b in active(facts):
        if b["origin"] != "brief":
            continue
        text = _plain(b["quote"] + " " + b["statement"])
        if prohibitions(text):
            continue
        btoks = _tokens(text)
        for c, clause in rules:
            concepts, words = _terms(clause)
            hit = sorted(k for k in concepts if any(_has(text, kw) for kw in CONCEPTS[k]))
            hit += sorted(w for w in words if w in btoks)
            if hit and (b["id"], c["id"]) not in seen:
                seen.add((b["id"], c["id"]))
                found.append({"brief_fact": b["id"], "constitution_fact": c["id"], "terms": hit,
                              "sources": [b["source_id"], c["source_id"]],
                              "message": f"{b['id']} (« {b['quote']} », {b['source_id']}) est contraire à "
                                         f"{c['id']} (« {c['quote']} », {c['source_id']}) : {', '.join(hit)}."})
    return found


# --------------------------------------------------------------------------- #
# Littéraux : tout texte exact entre guillemets doit être recopié d'un fait
# --------------------------------------------------------------------------- #
_QUOTED = re.compile(r"«\s*([^»]+?)\s*»|\"([^\"\n]+)\"|“([^”\n]+)”")


def quoted(text: str) -> list[str]:
    return [next(g for g in m.groups() if g) for m in _QUOTED.finditer(text or "")]


def literal_errors(where: str, text: str, pool: str) -> list[str]:
    """Littéraux de `text` absents de `pool` (texte normalisé des faits)."""
    return [f"{where} : le texte exact « {lit} » ne figure dans aucun fait du registre. Recopie-le d'un fait ou "
            "retire-le." for lit in quoted(text) if len(lit.strip()) >= 2 and _norm(lit) not in pool]


def facts_pool(facts: list[dict]) -> str:
    return " ".join(_norm(f["statement"] + " " + f["quote"]) for f in active(facts))


# --------------------------------------------------------------------------- #
# Validateurs de génération
# --------------------------------------------------------------------------- #
def validate_spec_facts(spec: Spec, facts: list[dict]) -> list[str]:
    """Spec : citations de faits actifs (mot pour mot), ancrage, chaque fait cité au moins une fois, littéraux."""
    srcs = fact_sources(facts)
    errs = validate_spec(spec, srcs, MIN_GROUNDING)
    cited = {c.source_id for r in spec.requirements for c in r.citations}
    cited |= {c.source_id for r in spec.requirements for ac in r.acceptance_criteria for c in ac.citations}
    cited |= {sid for q in spec.open_questions for sid in q.source_ids}
    # validate_spec contrôle déjà les faits du brief et des réponses ; ici, ceux de la constitution et des retours
    for s in srcs:
        if s.origin in ("constitution", "feedback") and s.id not in cited:
            errs.append(f"Le fait {s.id} (« {s.text} ») n'est cité par aucune exigence : chaque fait du registre doit "
                        "être utilisé (une règle de la constitution donne une exigence 'constraint').")
    pool = facts_pool(facts)
    for r in spec.requirements:
        errs += literal_errors(r.id, r.statement, pool)
        for i, ac in enumerate(r.acceptance_criteria, 1):
            errs += literal_errors(f"{r.id}/CA{i}", ac.text, pool)
    return errs


def repair_spec_facts(spec: Spec, facts: list[dict]) -> tuple[Spec, list[str]]:
    """Réparation déterministe (rien n'est inventé) : celle de l'archi 0 sur les faits, plus une contrainte
    recopiée mot pour mot pour chaque fait de la constitution ou retour humain jamais cité."""
    srcs = fact_sources(facts)
    data, notes = repair_spec(spec, srcs, MIN_GROUNDING)
    cited = {c.source_id for r in data.requirements for c in r.citations}
    cited |= {c.source_id for r in data.requirements for ac in r.acceptance_criteria for c in ac.citations}
    for s in srcs:
        if s.origin in ("constitution", "feedback") and s.id not in cited:
            nums = [int(m.group(1)) for r in data.requirements if (m := re.match(r"REQ-(\d+)$", r.id))]
            rid = f"REQ-{max(nums, default=0) + 1:03d}"
            data.requirements.append(Requirement(id=rid, kind="constraint", statement=s.text,
                                                 citations=[Citation(source_id=s.id, quote=s.text)]))
            notes.append(f"{rid} : contrainte ajoutée, reprenant mot pour mot le fait {s.id}")
    return data, notes


def validate_plan_facts(plan: Plan, spec: Spec, facts: list[dict]) -> list[str]:
    errs = validate_plan(plan, spec, fact_sources(facts))
    pool = facts_pool(facts)
    for it in plan.items:
        errs += literal_errors(it.id, f"{it.title} {it.description}", pool)
    known = {f["id"] for f in active(facts)}
    errs += [f"{q.id} : fait inconnu '{sid}'." for q in plan.open_questions for sid in q.source_ids if sid not in known]
    return errs


def validate_tasks_facts(tasks: TaskList, plan: Plan, spec: Spec, facts: list[dict],
                         require_tests: bool = False) -> list[str]:
    errs = validate_tasks(tasks, plan, spec, require_tests)
    pool = facts_pool(facts)
    for t in tasks.tasks:
        errs += literal_errors(t.id, f"{t.title} {t.description}", pool)
    return errs


# --------------------------------------------------------------------------- #
# Contrôle du code : messages affichés
# --------------------------------------------------------------------------- #
_DISPLAY_CALLS = {"print", "exit", "error", "warning", "write", "echo", "abort", "fail"}
_DISPLAY_KW = {"detail", "message", "msg", "error"}


def allowed_messages(facts: list[dict]) -> list[str]:
    """Messages exacts du registre : textes entre guillemets des faits actifs (énoncé et citation)."""
    out: list[str] = []
    for f in active(facts):
        for lit in quoted(f["statement"]) + quoted(f["quote"]):
            if lit.strip() and lit not in out:
                out.append(lit.strip())
    return out


def _const_text(node) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):  # f-string : seules les parties fixes comptent
        return " ".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        parts = [_const_text(node.left), _const_text(node.right)]
        return " ".join(p for p in parts if p) or None
    return None


def displayed_strings(code: str) -> list[str]:
    """Chaînes affichées à l'utilisateur : arguments de print/exit/…error/write, messages d'exception levées,
    arguments nommés detail/message (ex. HTTPException(detail=…))."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            calls.append(node.exc)
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if name in _DISPLAY_CALLS:
                calls.append(node)
            elif any(k.arg in _DISPLAY_KW for k in node.keywords):
                calls.append(ast.Call(func=f, args=[], keywords=[k for k in node.keywords if k.arg in _DISPLAY_KW]))
    out = []
    for c in calls:
        for arg in [*c.args, *(k.value for k in c.keywords if k.arg in _DISPLAY_KW or k.arg is None)]:
            if (t := _const_text(arg)) is not None and t.strip():
                out.append(t)
    return out


_PLACEHOLDER = re.compile(r"\{[^}]*\}|%[-#0 +]*\d*(?:\.\d+)?[sdifr]")


def message_errors(path: str, code: str, facts: list[dict]) -> list[str]:
    """Un message affiché doit contenir un message exact du registre, ou n'être fait que de mots des faits."""
    messages = [_norm(m) for m in allowed_messages(facts)]
    pool = " ".join(f["statement"] + " " + f["quote"] for f in active(facts))
    errs: list[str] = []
    for s in dict.fromkeys(displayed_strings(code)):  # même message affiché plusieurs fois : une seule erreur
        text = _PLACEHOLDER.sub(" ", s)
        if not re.search(r"[A-Za-zÀ-ÿ]{3,}", text):
            continue  # séparateurs, nombres, mise en forme
        n = _norm(text)
        if any(m and m in n for m in messages):
            continue
        ratio, unknown = grounding_ratio(text, [pool])
        if unknown:
            errs.append(f"{path} : message affiché « {s.strip()} » absent du registre (mots inconnus "
                        f"{sorted(unknown)}). Utilise un des MESSAGES AUTORISÉS, à l'identique.")
    return errs


def impl_errors(impl: Implementation, tasks: TaskList, task_id: str, facts: list[dict], plan: dict,
                written: list[str], require_tests: bool = False) -> list[str]:
    """Contrôle du code d'une tâche, en code pur : périmètre et syntaxe, contrôles de code de l'archi 0
    (dépendances, fichiers de données, tests factices, « :memory: »), sur les faits actifs seulement, et messages."""
    from ..guardian import check_impl

    a = {"tasks": tasks.model_dump(), "impl": impl.model_dump(), "task_id": task_id,
         "sources": [s.model_dump() for s in fact_sources(facts)], "plan": {**plan, "open_questions": []},
         "written": written, "clarifications": []}
    errs = [al["message"] for al in check_impl(a, require_tests) if al["severity"] == "blocking"]
    for fc in impl.files:
        if fc.path.endswith(".py") and not is_test_file(fc.path):
            errs += message_errors(fc.path, fc.content, facts)
    return errs
