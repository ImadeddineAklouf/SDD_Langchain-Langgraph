"""Interface web locale (Streamlit) du pipeline SDD.

Lancement depuis la racine du dépôt :  sdd-ui   (ou : streamlit run src/sdd/ui.py)

L'interface ne fait que remplacer le terminal de `cli.py` : elle envoie le brief et la constitution
au graphe, affiche chaque étape et chaque artefact, présente les alertes du Gardien (boîte d'alertes)
et transmet la décision humaine (répondre / corriger / accepter le risque / continuer / arrêter) via
`Command(resume=...)`. Les garde-fous (validateurs, Gardien, journal d'audit) restent ceux du graphe.
"""
from __future__ import annotations

import io
import json
import os
import sqlite3
import sys
import uuid
import zipfile
from pathlib import Path

ROOT_OUT = Path(os.getenv("SDD_UI_OUT", "out/ui"))
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
ARTIFACTS = ["alerts.md", "audit.md", "registre.md", "spec.md", "plan.md", "tasks.md", "analyze.md", "verify.md", "sources.json"]


def launch() -> None:
    """Point d'entrée de la commande `sdd-ui`."""
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), "--browser.gatherUsageStats=false",
                "--client.toolbarMode=minimal",
                "--runner.magicEnabled=false", *sys.argv[1:]]
    sys.exit(stcli.main())


# --------------------------------------------------------------------------- #
def _example(name: str) -> str:
    p = EXAMPLES / name
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _graph(thread: str, max_retries: int, require_tests: bool, factory: bool):
    """Un graphe par session, avec son checkpointer SQLite (reprise possible, comme la CLI)."""
    import streamlit as st

    from sdd.llm import (
        corrector_enabled, corrector_name, corrector_rounds, fallback_label, guardian_name,
        guardian_semantic_enabled, model_name, provider,
    )

    @st.cache_resource(show_spinner=False)
    def build(thread: str, max_retries: int, require_tests: bool, factory: bool, _llm_key: tuple):
        from langgraph.checkpoint.sqlite import SqliteSaver

        from sdd import archis
        from sdd.llm import corrector_rounds, get_corrector_llm, get_fallback_llm, get_guardian_llm, get_llm

        out = ROOT_OUT / thread
        out.mkdir(parents=True, exist_ok=True)
        saver = SqliteSaver(sqlite3.connect(out / "checkpoints.db", check_same_thread=False))
        a0 = archis.uses_guardian()  # archi 1 : ni Gardien LLM ni Correcteur
        return archis.build_graph(get_llm(), out, max_retries, checkpointer=saver, require_tests=require_tests,
                                  fallback_llm=get_fallback_llm(), guardian_llm=get_guardian_llm() if a0 else None,
                                  checkpoints=() if factory else archis.supervised(),
                                  corrector_llm=get_corrector_llm() if a0 else None,
                                  max_corrections=corrector_rounds())

    # le graphe est reconstruit si l'on change d'architecture, de fournisseur, de modèle ou de réglage du Gardien
    key = (os.getenv("SDD_ARCHI", "archi-0"), provider(), model_name(), fallback_label(), guardian_name(),
           guardian_semantic_enabled(), corrector_enabled(), corrector_name(), corrector_rounds())
    return build(thread, max_retries, require_tests, factory, key)


def _cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


def _zip(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.name != "checkpoints.db" and "__pycache__" not in p.parts:
                z.write(p, p.relative_to(folder))
    return buf.getvalue()


def _costs_panel(thread: str, out: Path, message: str) -> None:
    """Coûts LLM de la session : totaux, détail par étape et modèle, fichier Excel rempli."""
    import streamlit as st

    from sdd import costs

    calls = costs.session_calls(thread, out)
    st.subheader("💰 Coûts LLM de la session")
    if not calls:
        st.caption("Aucun appel au modèle pour l'instant.")
        return
    t = costs.totals(calls)
    c = st.columns(5)
    c[0].metric("Appels API", t["calls"], help=f"{t['failed']} sans réponse (délai, quota, erreur)")
    c[1].metric("Tokens en entrée", f"{t['input_tokens']:,}".replace(",", " "))
    c[2].metric("Tokens en sortie", f"{t['output_tokens']:,}".replace(",", " "),
                help=f"dont {t['reasoning_tokens']} tokens de raisonnement")
    c[3].metric("Coût si payant", f"{t['cost_usd']:.4f} $" if t["priced"] else "prix inconnu",
                help="Tokens × prix public du modèle (feuille Tarifs de l'Excel). Offre gratuite : 0 $.")
    c[4].metric("Temps passé dans le modèle", f"{t['seconds']:.0f} s")
    with st.expander("Détail par étape et par modèle"):
        st.dataframe([{"Étape": s["step"], "Fournisseur": s["provider"], "Modèle": s["model"], "Appels": s["calls"],
                       "Sans réponse": s["failed"], "Tokens entrée": s["input_tokens"],
                       "Tokens sortie": s["output_tokens"], "Coût si payant ($)": round(s["cost_usd"], 6)}
                      for s in costs.by_step(calls)], hide_index=True)
    if message:
        st.caption(message)


# --------------------------------------------------------------------------- #
def render() -> None:
    import streamlit as st
    from dotenv import load_dotenv

    from langgraph.types import Command

    from sdd.runner import STAGE_TITLES, advance, current_pending, steps_for, summarize

    st.cache_resource(load_dotenv)()  # une seule fois par processus : les choix de la barre latérale priment ensuite
    from sdd.llm import setup_logging

    setup_logging()  # chaque appel au modèle est tracé dans le terminal qui a lancé sdd-ui
    st.set_page_config(page_title="SDD Pipeline", page_icon="📐", layout="wide")
    ss = st.session_state
    ss.setdefault("thread", None)
    ss.setdefault("log", [])          # [(node, résumé)]
    ss.setdefault("pending", None)    # charge utile de l'interrupt en attente
    ss.setdefault("finished", False)
    ss.setdefault("error", None)
    ss.setdefault("cost_msg", "")

    @st.cache_data(ttl=600, show_spinner=False)
    def _models_or_raise(_key):
        from sdd.llm import gemini_models

        models = gemini_models()
        if models is None:  # une exception n'est pas mise en cache : on réessaiera au prochain affichage
            raise RuntimeError("liste des modèles Gemini indisponible")
        return models

    def _cached_gemini_models(key):
        """Liste mise en cache 10 min si elle a été obtenue ; un échec passager n'est PAS gardé en mémoire
        (avant, il masquait la liste déroulante pendant 10 minutes)."""
        try:
            return _models_or_raise(key)
        except RuntimeError:
            return None

    # ------------------------------ barre latérale ------------------------------
    with st.sidebar:
        st.header("Configuration")
        from sdd.archis import ARCHIS

        arch_cur = os.getenv("SDD_ARCHI", "archi-0") if os.getenv("SDD_ARCHI", "archi-0") in ARCHIS else "archi-0"
        arch = st.selectbox("Architecture", list(ARCHIS), index=list(ARCHIS).index(arch_cur),
                            format_func=lambda a: f"{a} : {ARCHIS[a]}", disabled=bool(ss.get("thread")),
                            help="Même dépôt, mêmes modèles et mêmes cas de test : seule l'architecture change. "
                                 "Les coûts vont dans les feuilles de cette architecture de l'Excel.")
        os.environ["SDD_ARCHI"] = arch
        a1 = arch == "archi-1"
        from sdd.llm import API_KEYS, DEFAULTS, PROVIDERS, fallback_label, gemini_models, ollama_models, provider

        prov = st.selectbox("Fournisseur", PROVIDERS, index=PROVIDERS.index(provider()) if provider() in PROVIDERS else 0,
                            help="gemini / groq : API en ligne gratuites (avec quotas). ollama : LLM local, à installer soi-même.")
        if prov != provider():  # changement de fournisseur : on repart de son modèle par défaut
            os.environ.pop("SDD_MODEL", None)
            os.environ.pop("SDD_FALLBACK_MODEL", None)
            os.environ.pop("SDD_FALLBACK_PROVIDER", None)
        os.environ["SDD_PROVIDER"] = prov
        wanted = os.getenv("SDD_MODEL") or DEFAULTS[prov]
        available = _cached_gemini_models(os.getenv("GOOGLE_API_KEY")) if prov == "gemini" else None
        if available:  # liste réelle des modèles ouverts pour cette clé
            if wanted not in available:
                st.warning(f"`{wanted}` n'est pas disponible pour votre clé : choisissez un modèle ci-dessous.")
                wanted = DEFAULTS[prov] if DEFAULTS[prov] in available else available[0]
            model = st.selectbox("Modèle", available, index=available.index(wanted), key=f"model_{prov}_list")
            # secours chez l'autre fournisseur cloud (clé présente) : proposé en premier, c'est le plus robuste
            cross = [f"groq/{DEFAULTS['groq']}"] if prov == "gemini" and os.getenv(API_KEYS["groq"]) else []
            fb_options = ["(aucun)"] + cross + [m for m in available if m != model]
            current = fallback_label()
            fb = current if current in fb_options else (cross[0] if cross else "(aucun)")
            fb = st.selectbox("Modèle de secours (panne, lenteur, quota)", fb_options, index=fb_options.index(fb))
            if fb in cross:
                os.environ["SDD_FALLBACK_PROVIDER"], os.environ["SDD_FALLBACK_MODEL"] = fb.split("/", 1)
            else:
                os.environ.pop("SDD_FALLBACK_PROVIDER", None)
                os.environ["SDD_FALLBACK_MODEL"] = "" if fb == "(aucun)" else fb
        else:
            model = st.text_input("Modèle", value=wanted, key=f"model_{prov}").strip()
            if fallback_label():
                st.caption(f"Modèle de secours : **{fallback_label()}**")
        os.environ["SDD_MODEL"] = model
        if prov == "ollama":
            pulled = ollama_models()
            if pulled is None:
                st.error("Ollama ne répond pas (ou `pip install -e \".[ollama]\"` manquant).")
            elif model not in pulled and f"{model}:latest" not in pulled:
                st.warning(f"Modèle absent. Dans un terminal : `ollama pull {model}`")
                if pulled:
                    st.caption("Modèles disponibles : " + ", ".join(pulled))
            else:
                st.caption("✅ Ollama prêt, modèle disponible localement.")
        key_var = API_KEYS.get(prov)
        if key_var and not os.getenv(key_var):
            st.warning(f"{key_var} absente du fichier .env")
            key = st.text_input(f"{key_var} (gardée en mémoire, jamais écrite sur disque)", type="password")
            if key:
                os.environ[key_var] = key.strip()
                st.rerun()
        max_retries = st.number_input("Corrections automatiques par étape", 0, 6, 3)
        require_tests = st.checkbox("Exiger une tâche de test par exigence fonctionnelle", value=True)
        st.divider()
        if a1:
            st.subheader("📒 Registre de faits")
            factory = st.checkbox("Pause seulement sur conflit, question ou erreur persistante", value=True,
                                  help="Décoché (mode supervisé) : relecture du registre et pause à chaque étape.")
            st.caption("Archi 1 : aucun LLM vérificateur ni Correcteur, toute la vérification est du code.")
        else:
            st.subheader("🛡️ Gardien")
            factory = st.checkbox("Mode usine : pause uniquement sur alerte du Gardien", value=True,
                                  help="Décoché (mode supervisé) : pause aussi à la fin de chaque étape.")
        if not a1:
            semantic = st.checkbox("Contrôle sémantique par LLM (en plus des contrôles déterministes)", value=True,
                                   help="Le LLM du Gardien ne peut que lever des alertes, jamais valider.")
            os.environ["SDD_GUARDIAN_SEMANTIC"] = "1" if semantic else "0"
            if semantic:
                g_opts = ["(même modèle)"] + [m for m in (available or []) if m != model]
                g_cur = os.getenv("SDD_GUARDIAN_MODEL") or "(même modèle)"
                if available:
                    g_model = st.selectbox("Modèle du Gardien (idéalement différent du producteur)", g_opts,
                                           index=g_opts.index(g_cur) if g_cur in g_opts else 0)
                else:  # liste indisponible : champ texte, sinon un ancien choix resterait actif sans être visible
                    g_model = st.text_input("Modèle du Gardien (vide = même modèle)",
                                            value="" if g_cur == "(même modèle)" else g_cur).strip() or "(même modèle)"
                os.environ["SDD_GUARDIAN_MODEL"] = "" if g_model == "(même modèle)" else g_model
            st.divider()
            st.subheader("🩹 Correcteur")
            corr = st.checkbox("Corriger automatiquement ce que le Gardien refuse (avant de vous solliciter)", value=True,
                               help="3e agent : il propose des corrections ciblées (patchs) ; chacune est revalidée par "
                                    "le code et n'est gardée que si elle réduit les erreurs. Les questions restent à vous.")
            os.environ["SDD_CORRECTOR"] = "1" if corr else "0"
            if corr:
                c_opts = ["(même modèle)"] + [m for m in (available or []) if m != model]
                c_cur = os.getenv("SDD_CORRECTOR_MODEL") or "(même modèle)"
                if available:
                    c_model = st.selectbox("Modèle du Correcteur", c_opts,
                                           index=c_opts.index(c_cur) if c_cur in c_opts else 0)
                else:
                    c_model = st.text_input("Modèle du Correcteur (vide = même modèle)",
                                            value="" if c_cur == "(même modèle)" else c_cur).strip() or "(même modèle)"
                os.environ["SDD_CORRECTOR_MODEL"] = "" if c_model == "(même modèle)" else c_model
                os.environ["SDD_CORRECTOR_ROUNDS"] = str(st.number_input("Tours du Correcteur avant de vous solliciter",
                                                                          1, 5, int(os.getenv("SDD_CORRECTOR_ROUNDS", "2"))))
        st.divider()
        from sdd.costs import archi, xlsx_path

        st.caption(f"💰 Coûts versés dans l'Excel ({archi()}) : `{xlsx_path() or 'désactivé'}`")
        st.subheader("Reprendre une session")
        old = st.text_input("Identifiant de session", placeholder="ex. 3f9a1c2b")
        if st.button("Reprendre", disabled=not old):
            ss.update(thread=old.strip(), log=[], finished=False, error=None)
            snap = _graph(ss.thread, max_retries, require_tests, factory).get_state(_cfg(ss.thread))
            if not snap.values:
                ss.error = f"Session {ss.thread} introuvable dans {ROOT_OUT}."
                ss.thread = None
            else:
                ss.pending = snap.interrupts[0].value if snap.interrupts else None
                ss.finished = not snap.next
            st.rerun()
        if ss.thread:
            st.divider()
            st.caption(f"Session en cours : `{ss.thread}`  \nDossier : `{ROOT_OUT / ss.thread}`")
            if st.button("Nouvelle session"):
                ss.update(thread=None, log=[], pending=None, finished=False, error=None)
                st.rerun()

    st.title("📐 SDD Pipeline déterministe · 🛡️ Gardien")
    st.caption("constitution → specify → clarify → plan → tasks → analyze → implement. "
               "Le modèle transforme vos textes ; il n'a pas le droit d'inventer. Chaque phrase devient une source "
               "citable (C-001, B-001…). Après chaque étape, le Gardien, un vérificateur indépendant, contrôle la "
               "cohérence brief ↔ spec ↔ plan ↔ tâches ↔ code et met le workflow en pause au moindre problème.")

    if ss.error:
        st.error(ss.error)

    # Avancement des 7 étapes
    steps_box = st.empty()

    def draw_steps(running: bool = False) -> None:
        """Rangée des étapes, redessinée à chaque nœud terminé : elle avance en direct pendant un run."""
        STEPS, NODE_TO_STEP = steps_for(os.getenv("SDD_ARCHI", "archi-0"))
        reached = {NODE_TO_STEP.get(n) for n, _ in ss.log}
        current = NODE_TO_STEP.get(ss.log[-1][0]) if ss.log else None
        if running:
            # pendant un run, l'étape en cours est celle qui SUIT la dernière étape terminée (le graphe ne
            # signale un nœud qu'une fois fini) : on l'affiche ⏳ dès qu'elle démarre
            order = [k for k, _ in STEPS if k != "guardian"]
            main = [NODE_TO_STEP.get(n) for n, _ in ss.log if NODE_TO_STEP.get(n) in order]
            i = order.index(main[-1]) + 1 if main else 0
            current = order[i] if i < len(order) and order[i] not in reached else None
        with steps_box.container():
            cols = st.columns(len(STEPS))
            for col, (key, label) in zip(cols, STEPS):
                done = key in reached and (key != current or ss.finished)
                icon = "✅" if done else ("⏳" if key == current else "○")
                col.markdown(f"**{icon} {label}**")

    draw_steps()

    def on_update(container):
        def cb(node: str, update: dict) -> None:
            ss.log.append((node, summarize(node, update)))
            container.write(f"✔︎ **{node}** — {ss.log[-1][1]}")
            draw_steps(running=True)
        return cb

    def run(inp, label: str) -> None:
        graph = _graph(ss.thread, max_retries, require_tests, factory)
        from sdd import costs

        # coûts LLM : chaque appel est relevé (tokens réels, durée, prix), puis versé dans l'Excel à la pause/fin
        costs.begin(ss.thread, ROOT_OUT / ss.thread,
                    costs.run_meta(inp.get("brief", "") if isinstance(inp, dict) else "", "usine" if factory else "supervisé"))
        run_status = "erreur"
        with st.status(label, expanded=True) as status:
            live = status.empty()  # progression en direct : appel au modèle en cours, durée, validation
            money = status.empty()  # coût en direct : tokens du dernier appel et cumul de la session
            draw_steps(running=True)

            def on_progress(msg: str) -> None:
                if msg.startswith("💰"):
                    money.caption(msg)
                else:
                    live.caption("⏳ " + msg)

            try:
                ss.pending = advance(graph, inp, _cfg(ss.thread), on_update(status), on_progress)
                live.empty()
                ss.finished = ss.pending is None
                ss.error = None
                run_status = "terminé" if ss.finished else "en pause : décision humaine attendue"
                status.update(label="Point de contrôle : à vous de décider" if ss.pending else "Workflow terminé", state="complete")
            except Exception as exc:  # erreur API (clé, modèle, quota, réseau) : la session reste reprenable
                from sdd.llm import explain_error

                ss.error = (f"{explain_error(exc)}\n\nLa session `{ss.thread}` est conservée, vos réponses aussi : "
                            "corrigez puis cliquez sur « Reprendre là où le workflow s'est arrêté ».")
                # le graphe n'est plus en pause : on n'affiche plus l'ancienne boîte d'alertes (bug : les mêmes
                # questions réapparaissaient et une 2e saisie partait vers un graphe qui n'attendait rien)
                ss.pending = current_pending(graph, _cfg(ss.thread))
                run_status = f"erreur : {type(exc).__name__}"
                status.update(label="Erreur", state="error")
            finally:
                try:  # indicateurs de qualité du run (interventions, alertes, tests), versés dans l'Excel
                    costs.outcome(ss.thread, graph.get_state(_cfg(ss.thread)).values)
                except Exception:  # noqa: BLE001
                    pass
                ss.cost_msg = costs.finish(ss.thread, run_status)
        st.rerun()

    def run_resume(review: dict, label: str) -> None:
        graph = _graph(ss.thread, max_retries, require_tests, factory)
        if current_pending(graph, _cfg(ss.thread)) is None:  # plus de pause en attente : simple reprise
            run(None, "Reprise depuis le dernier checkpoint…")
        else:
            run(Command(resume=review), label)

    # ------------------------------ 1. saisie ------------------------------
    if not ss.thread:
        if st.button("Charger l'exemple (gestionnaire de tâches)"):
            ss.brief_txt, ss.const_txt = _example("brief.md"), _example("constitution.md")
            st.rerun()
        with st.form("inputs"):
            brief = st.text_area("Brief : votre besoin, une idée par phrase ou par puce", key="brief_txt", height=260)
            constitution = st.text_area("Constitution (facultative) : règles du projet (langage, tests, dépendances…)",
                                        key="const_txt", height=160)
            start = st.form_submit_button("▶ Lancer le workflow SDD", type="primary")
        if start and not brief.strip():
            st.warning("Le brief est vide.")
        elif start:
            ss.update(thread=uuid.uuid4().hex[:8], log=[], pending=None, finished=False, error=None)
            run({"brief": brief, "constitution": constitution}, "Exécution : constitution → specify → clarify…")
        return

    # ------------------------------ 2. boîte d'alertes du Gardien ------------------------------
    p = ss.pending
    if p:
        stage = p["stage"]
        if p["kind"] == "alert":
            st.subheader("🚨 Boîte d'alertes du Gardien : " + STAGE_TITLES.get(stage, stage))
            st.caption("Le Gardien a détecté un problème : le workflow SDD est **en pause** et attend votre décision. "
                       "Rien n'est écrit ni généré tant que vous n'avez pas tranché.")
        else:
            st.subheader("⏸ Point de contrôle : " + STAGE_TITLES.get(stage, stage))
            st.caption("Mode supervisé : le Gardien n'a rien trouvé, mais vous validez chaque étape.")
        if p.get("gate_error"):
            st.error("Décision refusée : " + p["gate_error"])
        for a in p.get("alerts", []):
            refs = f" · {', '.join(a['refs'])}" if a["refs"] else ""
            text = (f"**{a['code']}** ({a['origin']}{refs})  \n{a['message']}  \n"
                    f"_Reprise à l'étape : {a['redo']}_")
            (st.error if a["severity"] == "blocking" else st.warning)(text, icon="⛔" if a["severity"] == "blocking" else "⚠️")
        if p.get("info"):
            with st.expander(f"Informations du Gardien ({len(p['info'])})"):
                for a in p["info"]:
                    st.info(("Risque déjà accepté : " if a.get("accepted") else "") + f"**{a['code']}** {a['message']}")
        if p.get("conflicts"):
            for c in p["conflicts"]:
                st.error("Conflit brief ↔ constitution : " + c["message"], icon="⛔")
        if p.get("file") and Path(p["file"]).exists():
            with st.expander(f"Artefact : {Path(p['file']).name}", expanded=p["kind"] != "alert"):
                st.markdown(Path(p["file"]).read_text(encoding="utf-8"))
        if stage == "impl":
            st.caption(f"Tâche **{p['task_id']}** : les fichiers ne sont écrits qu'après votre décision.")
            for path, content in p.get("preview", {}).items():
                with st.expander(path, expanded=p["kind"] != "alert"):
                    st.code(content, language="python" if path.endswith(".py") else None)
        if "passed" in p:
            (st.success if p["passed"] else st.error)("Tests : " + ("OK" if p["passed"] else "échec"))

        with st.form(f"gate-{stage}-{len(ss.log)}"):
            answers = {}
            qs = p.get("open_questions", [])
            if qs:
                st.markdown("**Questions ouvertes** : vos réponses deviennent des sources citables (A-001…) "
                            "et le workflow reprend à l'étape concernée.")
            for q in qs:
                answers[q["id"]] = st.text_input(f"{q['id']} — {q['question']}")
            remove: list[str] = []
            if p.get("archi") == "archi-1" and p.get("facts"):
                labels = {f"{f['id']} ({f['source_id']}) {f['statement'][:90]}": f["id"] for f in p["facts"]}
                remove = [labels[k] for k in st.multiselect(
                    "Faits à écarter du registre (conflit tranché, fait hors sujet) : ils ne seront plus utilisés",
                    list(labels))]
            feedback = st.text_area("Correction (devient une source F-xxx, puis l'étape fautive est relancée)")
            justification = st.text_area("Justification (obligatoire pour accepter le risque, tracée dans l'audit)")
            cols = st.columns(5)
            b_answer = cols[0].form_submit_button("💬 Répondre et reprendre", type="primary", disabled=not qs)
            b_correct = cols[1].form_submit_button("✏️ Corriger et reprendre")
            b_accept = cols[2].form_submit_button("⚠️ Accepter le risque", disabled=p["kind"] != "alert")
            b_continue = cols[3].form_submit_button("▶ Continuer", disabled=p["blocking"],
                                                    type="primary" if not qs else "secondary")
            b_abort = cols[4].form_submit_button("⏹ Arrêter")
        filled = {k: v.strip() for k, v in answers.items() if v.strip()}
        decision = None
        if b_answer:
            decision = {"action": "answer", "answers": filled, "feedback": feedback, "remove_facts": remove}
        elif b_correct:
            decision = {"action": "correct", "answers": filled, "feedback": feedback, "remove_facts": remove}
        elif b_accept:
            decision = {"action": "accept_risk", "answers": filled, "justification": justification,
                        "remove_facts": remove}
        elif b_continue:
            decision = {"action": "continue", "answers": filled, "remove_facts": remove}
        elif b_abort:
            decision = {"action": "abort"}
        if decision:  # la validation (justification, réponses…) est faite par le graphe, pas par l'UI
            run_resume(decision, "Reprise du workflow…")
    elif not ss.finished:  # interrompu par une erreur (quota, réseau…) : reprise depuis le dernier checkpoint
        if st.button("↻ Reprendre là où le workflow s'est arrêté", type="primary"):
            run(None, "Reprise depuis le dernier checkpoint…")
    else:
        st.success(f"Workflow terminé (ou arrêté à votre demande). Fichiers produits dans `{ROOT_OUT / ss.thread}`.")

    # ------------------------------ 3. coûts LLM, journal, artefacts ------------------------------
    out = ROOT_OUT / ss.thread
    _costs_panel(ss.thread, out, ss.cost_msg)
    with st.expander("Journal des étapes", expanded=False):
        for node, msg in ss.log:
            st.write(f"**{node}** — {msg}")
    st.subheader("Fichiers générés")
    present = [a for a in ARTIFACTS if (out / a).exists()]
    ws = out / "workspace"
    code = [str(f.relative_to(ws)) for f in sorted(ws.rglob("*")) if f.is_file() and "__pycache__" not in f.parts] \
        if ws.exists() else []
    if not present and not code:
        st.caption("Aucun fichier pour l'instant.")
        return
    tabs = st.tabs(present + (["Code (workspace)"] if code else []))
    for tab, name in zip(tabs, present):
        with tab:
            txt = (out / name).read_text(encoding="utf-8")
            if name.endswith(".json"):
                st.json(json.loads(txt), expanded=False)
            else:
                st.markdown(txt)
    if code:
        with tabs[-1]:
            f = st.selectbox("Fichier", code)
            st.code((ws / f).read_text(encoding="utf-8", errors="replace"),
                    language="python" if f.endswith(".py") else None)
    st.download_button("⬇ Télécharger tous les fichiers (.zip)", _zip(out), file_name=f"sdd-{ss.thread}.zip")


if __name__ == "__main__":  # exécuté par `streamlit run`
    render()
