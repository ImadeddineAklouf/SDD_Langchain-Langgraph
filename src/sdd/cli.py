"""CLI interactive : lance le graphe SDD et traite les alertes du Gardien dans le terminal.

Usage : python -m sdd.cli examples/brief.md [--constitution examples/constitution.md] [--out out]

Mode non interactif (scripts, runs enchaînés) : --batch arrête le run à la première pause du Gardien et écrit
la boîte d'alertes dans <out>/pending-<session>.json ; on reprend avec
  --thread <session> --decision '{"action": "answer", "answers": {"Q-001": "..."}}'   (ou --decision @fichier.json)
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from . import archis, costs
from .llm import PROVIDERS, corrector_rounds, get_corrector_llm, get_fallback_llm, get_guardian_llm, get_llm


SEV = {"blocking": "⛔", "warning": "⚠️ ", "info": "ℹ️ "}


def _ask_gate(payload: dict) -> dict:
    """Boîte d'alertes du Gardien en mode terminal."""
    print("\n" + "=" * 70)
    title = "ALERTE DU GARDIEN" if payload["kind"] == "alert" else "POINT DE CONTRÔLE"
    print(f"{title} — étape : {payload['stage']}")
    if payload.get("file"):
        print(f"Artefact : {payload['file']}")
    if payload.get("gate_error"):
        print(f"  ❌ Décision refusée : {payload['gate_error']}")
    if payload.get("preview"):
        for path, content in payload["preview"].items():
            print(f"\n--- {path} ---\n{content}")
    if "passed" in payload:
        print("Tests :", "✅ OK" if payload["passed"] else "❌ échec")
    for a in payload["alerts"] + payload.get("info", []):
        print(f"  {SEV[a['severity']]} [{a['code']}] {a['message']}  (refs : {', '.join(a['refs']) or '—'})")
    qs = payload.get("open_questions", [])
    remove: list[str] = []
    if payload.get("conflicts"):  # archi 1 : registre de faits, l'humain tranche les conflits en écartant un fait
        for c in payload["conflicts"]:
            print(f"  ⛔ Conflit : {c['message']}")
        raw = input("Faits à écarter (ids séparés par des virgules, vide = aucun) > ").strip()
        remove = [x.strip() for x in raw.replace(";", ",").split(",") if x.strip()]
    menu = "[r]épondre / [c]orriger / [a]ccepter le risque / [q]uitter"
    if not payload["blocking"]:
        menu = "[ENTRÉE] continuer / " + menu
    choice = input(f"\n{menu} > ").strip().lower()
    if choice.startswith("q"):
        return {"action": "abort"}
    if choice.startswith("a"):
        return {"action": "accept_risk", "justification": input("Justification (obligatoire) > ").strip(),
                "remove_facts": remove}
    if choice.startswith("r"):
        answers = {}
        for q in qs:
            ans = input(f"Réponse à {q['id']} {q['question']} (vide = passer) > ").strip()
            if ans:
                answers[q["id"]] = ans
        return {"action": "answer", "answers": answers, "remove_facts": remove}
    if choice.startswith("c"):
        return {"action": "correct", "feedback": input("Correction attendue (vide si seulement écarter) > ").strip(),
                "remove_facts": remove}
    return {"action": "continue", "remove_facts": remove}


def main() -> None:
    load_dotenv()
    from .llm import setup_logging

    setup_logging()  # chaque appel au modèle (étape, essai, durée) s'affiche dans le terminal
    ap = argparse.ArgumentParser()
    ap.add_argument("brief")
    ap.add_argument("--constitution", default=None)
    ap.add_argument("--out", default="out")
    ap.add_argument("--thread", default=None, help="Reprendre une session existante")
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--require-tests", action="store_true", help="Chaque exigence fonctionnelle doit avoir une tâche de test")
    ap.add_argument("--supervised", action="store_true",
                    help="Pause à chaque étape (sinon mode usine : pause seulement sur alerte du Gardien)")
    ap.add_argument("--no-semantic", action="store_true", help="Gardien : contrôles déterministes seulement (sans LLM)")
    ap.add_argument("--no-corrector", action="store_true", help="Sans Correcteur : toute alerte va directement à l'humain")
    ap.add_argument("--provider", choices=PROVIDERS, default=None, help="Fournisseur (sinon SDD_PROVIDER, défaut gemini)")
    ap.add_argument("--model", default=None, help="Modèle (sinon SDD_MODEL, défaut selon le fournisseur)")
    ap.add_argument("--archi", choices=list(archis.ARCHIS), default=None,
                    help="Architecture (sinon SDD_ARCHI, défaut archi-0)")
    ap.add_argument("--cas", default=None, help="Cas de test noté dans l'Excel (sinon reconnu d'après le brief)")
    ap.add_argument("--batch", action="store_true",
                    help="Non interactif : à une pause, écrit <out>/pending-<session>.json et s'arrête")
    ap.add_argument("--decision", default=None,
                    help="Avec --thread : décision à la pause en attente (JSON, ou @fichier.json)")
    args = ap.parse_args()
    if args.cas:
        os.environ["SDD_CAS"] = args.cas
    if args.archi:
        os.environ["SDD_ARCHI"] = args.archi
    if args.provider:
        os.environ["SDD_PROVIDER"] = args.provider
        if not args.model:  # le modèle et le secours du .env visaient peut-être un autre fournisseur
            os.environ.pop("SDD_MODEL", None)
            os.environ.pop("SDD_FALLBACK_MODEL", None)
    if args.model:
        os.environ["SDD_MODEL"] = args.model

    from langgraph.checkpoint.sqlite import SqliteSaver

    Path(args.out).mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(Path(args.out) / "checkpoints.db", check_same_thread=False))
    a0 = archis.uses_guardian()  # archi 1 : ni Gardien LLM ni Correcteur, tout est vérifié en code
    graph = archis.build_graph(get_llm(), args.out, args.max_retries, checkpointer=saver,
                               require_tests=args.require_tests, fallback_llm=get_fallback_llm(),
                               guardian_llm=None if args.no_semantic or not a0 else get_guardian_llm(),
                               checkpoints=archis.supervised() if args.supervised else (),
                               corrector_llm=None if args.no_corrector or not a0 else get_corrector_llm(),
                               max_corrections=corrector_rounds())
    thread = args.thread or uuid.uuid4().hex[:8]
    cfg = {"configurable": {"thread_id": thread}}
    print(f"Session : {thread} ({archis.current()}, reprendre avec --thread {thread})")

    if args.thread:
        inp = None
        if args.decision:
            raw = args.decision
            if raw.startswith("@"):
                raw = Path(raw[1:]).read_text(encoding="utf-8")
            inp = Command(resume=json.loads(raw))
    else:
        inp = {
            "brief": Path(args.brief).read_text(encoding="utf-8"),
            "constitution": Path(args.constitution).read_text(encoding="utf-8") if args.constitution else "",
        }
    # coûts LLM (tokens, appels API, prix) : relevés en direct, puis versés dans l'Excel à chaque pause et à la fin
    brief_txt = inp["brief"] if isinstance(inp, dict) else ""
    costs.begin(thread, args.out, costs.run_meta(brief_txt, "supervisé" if args.supervised else "usine"))
    status = "erreur"
    try:
        while True:
            result = graph.invoke(inp, cfg)
            intr = result.get("__interrupt__")
            if not intr:
                status = "terminé"
                break
            status = "en pause : décision humaine attendue"
            if args.batch:  # non interactif : la boîte d'alertes est écrite, la décision viendra avec --decision
                pending = Path(args.out) / f"pending-{thread}.json"
                pending.write_text(json.dumps(intr[0].value, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"\n⏸ Pause du Gardien ({intr[0].value['stage']}) : {pending}\n"
                      f"Reprendre avec --thread {thread} --decision '<JSON>'")
                break
            print("\n" + costs.finish(thread, status))
            inp = Command(resume=_ask_gate(intr[0].value))
            status = "erreur"
    finally:
        try:  # indicateurs de qualité du run (interventions, alertes, tests), versés dans l'Excel
            costs.outcome(thread, graph.get_state(cfg).values)
        except Exception:  # noqa: BLE001
            pass
        print("\n" + costs.summary_text(thread))
        print(costs.finish(thread, status))
    if status == "terminé":
        (Path(args.out) / f"pending-{thread}.json").unlink(missing_ok=True)
        print("\nTerminé. Fichiers écrits :", json.dumps(result.get("written", []), ensure_ascii=False))


if __name__ == "__main__":
    main()
