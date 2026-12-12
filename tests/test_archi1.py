"""Archi 1 (registre de faits) : tests sans réseau, avec un faux LLM aux sorties scriptées."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from sdd import archis
from sdd.archi1.checks import (
    check_verbatim, detect_conflicts, keep_verified, literal_errors, message_errors, uncovered_sources,
    validate_spec_facts, verbatim_fact,
)
from sdd.archi1.models import FactRegistry
from sdd.ingest import split_statements, unwrap_lines
from sdd.models import Implementation, Plan, Spec, TaskList

from test_pipeline import FakeLLM, cite

CONSTITUTION = "- Python 3.11, bibliothèque standard uniquement.\n\n## Hors cadre\nPas d'authentification. Pas d'envoi d'e-mail."
BRIEF = """# Salles
- On peut réserver une salle.
- Chaque salarié se connecte avec son mot de passe.
- Un chevauchement est refusé avec le message « Salle déjà réservée ».
"""


def sources():
    s = split_statements(CONSTITUTION, "C", "constitution", unwrap=True)
    s += split_statements(BRIEF, "B", "brief", unwrap=True)
    return s


def fact(i, sid, quote, statement=None):
    return {"id": f"FAIT-{i:03d}", "statement": statement or quote, "source_id": sid, "quote": quote}


# --------------------------------------------------------------------------- #
def test_unwrap_joins_wrapped_sentences_and_skips_fences():
    text = ("Cette constitution fixe les règles que l'IA doit respecter\n(specify, plan).\n"
            "- Tests d'acceptance : un test par scénario,\n  exécuté dans un navigateur.\n"
            "```gherkin\nScénario: Réserver\n  Étant donné la salle \"Atlas\"\n```\n")
    assert unwrap_lines(text)[:2] == ["Cette constitution fixe les règles que l'IA doit respecter (specify, plan).",
                                      "- Tests d'acceptance : un test par scénario, exécuté dans un navigateur."]
    got = [s.text for s in split_statements(text, "B", "brief", unwrap=True)]
    assert "```gherkin" not in got and "```" not in got
    assert got[2:] == ["Scénario: Réserver", "Étant donné la salle \"Atlas\""]
    # l'archi 0 garde le découpage historique (runs déjà mesurés comparables)
    assert "```gherkin" in [s.text for s in split_statements(text, "B", "brief")]


def test_check_verbatim_refuses_inexact_quote_and_reverse_coverage_fills_gaps():
    srcs = sources()
    ids = {s.text: s.id for s in srcs}
    b3 = ids["Un chevauchement est refusé avec le message « Salle déjà réservée »."]
    reg = FactRegistry.model_validate({"facts": [
        fact(1, "B-001", "réserver une salle", "On peut réserver une salle"),
        fact(2, b3, "La salle est déjà réservée", "Message « La salle est déjà réservée »"),  # citation inventée
    ]})
    errs = check_verbatim(reg, srcs)
    assert any("mot pour mot" in e for e in errs) and any("La salle est déjà réservée" in e for e in errs)
    kept, refused = keep_verified(reg, srcs)
    assert [f["source_id"] for f in kept] == ["B-001"] and len(refused) == 1
    missing = {s["id"] for s in uncovered_sources(kept, [s.model_dump() for s in srcs])}
    assert b3 in missing and "C-001" in missing and "B-001" not in missing


def test_detect_conflicts_constitution_forbids_brief():
    srcs = {s.id: s for s in sources()}
    facts = [verbatim_fact(i, srcs[sid].model_dump(), "test") for i, sid in enumerate(srcs, 1)]
    facts = [{**f, "id": f"FAIT-{i:03d}"} for i, f in enumerate(facts, 1)]
    found = detect_conflicts(facts)
    pairs = {(f["brief_fact"], f["constitution_fact"]) for f in found}
    by_src = {f["source_id"]: f["id"] for f in facts}
    assert pairs == {(by_src["B-002"], by_src["C-002"])}  # « se connecte … mot de passe » contre « Pas d'authentification »
    assert "authentification" in found[0]["terms"]


def test_literals_must_come_from_a_fact():
    pool = "un chevauchement est refusé avec le message « salle déjà réservée »."
    assert literal_errors("REQ-001", "Refus avec « Salle déjà réservée »", pool) == []
    assert literal_errors("REQ-002", "Refus avec « Erreur : salle introuvable »", pool)


def test_code_messages_must_come_from_the_registry():
    facts = [{**fact(1, "B-003", "Un chevauchement est refusé avec le message « Salle déjà réservée »."),
              "origin": "brief", "status": "actif", "by": "test"}]
    good = 'def f(x):\n    if x:\n        print("Salle déjà réservée")\n    print(f"{x} : {x}")\n'
    bad = 'def f(x):\n    raise ValueError(f"Erreur : salle introuvable ({x})")\n'
    assert message_errors("src/app.py", good, facts) == []
    errs = message_errors("src/app.py", bad, facts)
    assert errs and "introuvable" in errs[0]


# --------------------------------------------------------------------------- #
# Run complet : extraction -> conflit + question -> décision humaine -> génération -> code
# --------------------------------------------------------------------------- #
# Sources : C-001 Python…, C-002 Pas d'authentification., C-003 Pas d'envoi d'e-mail., B-001, B-002, B-003
BAD_REG = FactRegistry.model_validate({"facts": [fact(1, "B-001", "réserver une sale")]})
GOOD_REG = FactRegistry.model_validate({
    "facts": [
        fact(1, "C-001", "Python 3.11, bibliothèque standard uniquement"),
        fact(2, "C-002", "Pas d'authentification"),
        fact(3, "B-001", "On peut réserver une salle"),
        fact(4, "B-002", "se connecte avec son mot de passe", "Chaque salarié se connecte avec son mot de passe"),
        fact(5, "B-003", "refusé avec le message « Salle déjà réservée »",
             "Un chevauchement est refusé avec le message « Salle déjà réservée »"),
    ],
    "questions": [{"id": "Q-001", "question": "Quel message si la salle est inconnue ?", "source_ids": ["B-001"]}],
})
# Après renumérotation (ordre des sources) : FAIT-001 C-001, FAIT-002 C-002, FAIT-003 C-003 (couverture inverse),
# FAIT-004 B-001, FAIT-005 B-002 (écarté par l'humain), FAIT-006 B-003 ; réponses : FAIT-007 (Q-001), FAIT-008 (QC-001)
SPEC = Spec.model_validate({"requirements": [
    {"id": "REQ-001", "kind": "functional", "statement": "On peut réserver une salle",
     "citations": [cite("FAIT-004", "On peut réserver une salle")]},
    {"id": "REQ-002", "kind": "functional", "statement": "Un chevauchement est refusé avec le message « Salle déjà réservée »",
     "citations": [cite("FAIT-006", "Un chevauchement est refusé avec le message « Salle déjà réservée »")]},
    {"id": "REQ-003", "kind": "functional", "statement": "Salle inconnue : message « Salle inconnue »",
     "citations": [cite("FAIT-007", "Réponse : « Salle inconnue »"), cite("FAIT-004", "réserver une salle")]},
    {"id": "REQ-004", "kind": "constraint", "statement": "Python 3.11, bibliothèque standard uniquement",
     "citations": [cite("FAIT-001", "Python 3.11, bibliothèque standard uniquement")]},
    {"id": "REQ-005", "kind": "constraint", "statement": "Pas d'authentification",
     "citations": [cite("FAIT-002", "Pas d'authentification"), cite("FAIT-008", "pas d'authentification")]},
    {"id": "REQ-006", "kind": "constraint", "statement": "Pas d'envoi d'e-mail",
     "citations": [cite("FAIT-003", "Pas d'envoi d'e-mail")]},
]})
PLAN = Plan.model_validate({"items": [
    {"id": "PLN-001", "kind": "component", "title": "Réservation", "description": "réserver une salle",
     "requirement_ids": ["REQ-001", "REQ-002", "REQ-003", "REQ-004", "REQ-005", "REQ-006"]}],
    "tech_choices": [{"name": "Python 3.11", "source_ids": ["FAIT-001"]}]})
TASKS = TaskList.model_validate({"tasks": [
    {"id": "T-001", "title": "Réservation", "description": "réserver",
     "requirement_ids": ["REQ-001", "REQ-002", "REQ-003", "REQ-004", "REQ-005", "REQ-006"],
     "plan_item_ids": ["PLN-001"], "files": ["src/salles.py"]}]})
INVENTED = Implementation.model_validate({"task_id": "T-001", "files": [{"path": "src/salles.py", "content":
    'def reserver(salle, salles):\n    if salle not in salles:\n        print("Erreur : salle introuvable")\n'}]})
IMPL = Implementation.model_validate({"task_id": "T-001", "files": [{"path": "src/salles.py", "content":
    'def reserver(salle, salles, prises):\n    if salle not in salles:\n        print("Salle inconnue")\n'
    '    elif salle in prises:\n        print("Salle déjà réservée")\n'}]})


def test_archi1_full_run_with_human_review(tmp_path, monkeypatch):
    monkeypatch.setenv("SDD_ARCHI", "archi-1")
    llm = FakeLLM({"FactRegistry": [BAD_REG, GOOD_REG], "Spec": [SPEC], "Plan": [PLAN], "TaskList": [TASKS],
                   "Implementation": [INVENTED, IMPL]})
    g = archis.build_graph(llm, tmp_path, max_retries=2, checkpointer=MemorySaver(), guardian_llm=object(),
                           corrector_llm=object())
    cfg = {"configurable": {"thread_id": "a1"}}
    res = g.invoke({"brief": BRIEF, "constitution": CONSTITUTION}, cfg)

    # 1. relecture du registre : un conflit et une question, rien n'est généré avant la décision humaine
    pause = res["__interrupt__"][0].value
    assert pause["stage"] == "facts" and pause["archi"] == "archi-1" and pause["blocking"]
    codes = sorted(a["code"] for a in pause["alerts"])
    assert codes == ["CONFLIT_CONSTITUTION", "QUESTION_OUVERTE"]
    assert llm.calls["FactRegistry"] == 2 and llm.calls["Spec"] == 0  # 1 reprise : citation « sale » refusée
    facts = {f["id"]: f for f in g.get_state(cfg).values["facts"]}
    assert facts["FAIT-003"]["source_id"] == "C-003" and facts["FAIT-003"]["by"] == "couverture inverse"
    assert pause["conflicts"][0]["brief_fact"] == "FAIT-005"
    assert (tmp_path / "registre.md").exists()

    # 2. continuer sans trancher est refusé
    res = g.invoke(Command(resume={"action": "continue"}), cfg)
    assert res["__interrupt__"][0].value["gate_error"]

    # 3. l'humain répond et écarte le fait du brief contraire à la constitution
    res = g.invoke(Command(resume={"action": "answer", "remove_facts": ["FAIT-005"], "answers": {
        "QC-001": "La constitution prime : pas d'authentification.", "Q-001": "« Salle inconnue »"}}), cfg)
    assert "__interrupt__" not in res, res.get("__interrupt__")
    st = g.get_state(cfg).values
    assert st["frozen"] and {f["id"]: f["status"] for f in st["facts"]}["FAIT-005"] == "écarté"
    assert [f["source_id"] for f in st["facts"][-2:]] == ["A-001", "A-002"]
    # 4. le message inventé par le code est refusé en code, puis corrigé par le modèle
    assert llm.calls["Implementation"] == 2
    assert (tmp_path / "workspace/src/salles.py").read_text().count("Salle inconnue") == 1
    assert st["verify"]["passed"]
    # aucun LLM vérificateur : seuls l'extraction et les étapes de production appellent le modèle
    assert set(llm.calls) == {"FactRegistry", "Spec", "Plan", "TaskList", "Implementation"}


def test_spec_must_cite_every_fact_and_no_removed_fact():
    facts = [{**fact(1, "C-001", "Pas d'authentification"), "origin": "constitution", "status": "actif", "by": "t"},
             {**fact(2, "B-001", "On peut réserver une salle"), "origin": "brief", "status": "actif", "by": "t"},
             {**fact(3, "B-002", "se connecte avec son mot de passe"), "origin": "brief", "status": "écarté", "by": "t"}]
    spec = Spec.model_validate({"requirements": [
        {"id": "REQ-001", "kind": "functional", "statement": "se connecte avec son mot de passe",
         "citations": [cite("FAIT-003", "se connecte avec son mot de passe")]}]})
    errs = validate_spec_facts(spec, facts)
    assert any("FAIT-003" in e and "inconnue" in e for e in errs)   # fait écarté : plus citable
    assert any("FAIT-002" in e for e in errs)                        # fait du brief non couvert
    assert any("FAIT-001" in e for e in errs)                        # règle de la constitution non citée
