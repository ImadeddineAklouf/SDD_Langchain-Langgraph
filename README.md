# SDD Pipeline déterministe (LangChain + LangGraph)

Workflow **Spec-Driven Development** complet, avec les mêmes étapes que GitHub spec-kit :
**constitution → specify → clarify → plan → tasks → analyze → implement**.
Le LLM **transforme** les entrées mais n'a jamais le droit d'**inventer**.

📘 Le rapport complet (concepts, architecture, code, choix, exécution réelle) est dans
[`docs/rapport-sdd-pipeline.pdf`](docs/rapport-sdd-pipeline.pdf).

## Deux architectures dans le même dépôt (`SDD_ARCHI`)

| | `archi-0` (défaut) | `archi-1` |
|---|---|---|
| Idée | Producteur + **Gardien** (contrôles en code + LLM sémantique) + **Correcteur** + porte humaine | **Registre de faits** : une extraction unique, puis génération contrainte par identifiants |
| Code | `src/sdd/graph.py`, `guardian.py`, `corrector.py` | `src/sdd/archi1/` |
| Vérification | code + LLM vérificateur | **100 % code** (aucun LLM vérificateur, pas de Correcteur) |
| Pauses humaines | à chaque alerte du Gardien | relecture du registre (conflits, questions), puis seulement en cas d'erreur persistante |

Tout le reste est commun (modèles et secours, coûts et Excel, environnement de test, interface, CLI) : on compare
les architectures à armes égales. Choix : `SDD_ARCHI=archi-1` dans `.env`, `sdd … --archi archi-1`, ou la liste
« Architecture » de l'interface. Les coûts vont dans les feuilles `archi-1 …` de l'Excel.

### Archi 1 : chaîne linéaire à registre de faits

```
sources ⚙ → extract_facts 🤖 → check_verbatim ⚙ → detect_conflicts ⚙ → (conflit / question ?) gate ⏸ 👤
  → specify 🤖 → plan 🤖 → tasks 🤖 → analyze ⚙ → implement 🤖 (une tâche à la fois) → verify ⚙ ⇄ fix 🤖
```

1. **sources** : découpage de la constitution (`C-xxx`) et du brief (`B-xxx`) ; les phrases repliées sur
   plusieurs lignes sont recollées et les délimiteurs de blocs ```` ``` ```` ignorés (l'archi 0 garde le
   découpage historique pour rester comparable à ses runs déjà mesurés).
2. **extract_facts** : un seul appel LLM produit les faits atomiques `FAIT-xxx` (préfixe distinct des retours
   humains `F-xxx`), chacun avec sa source et une **citation mot pour mot**, et les questions bloquantes.
3. **check_verbatim** (code) : une citation qui n'est pas une sous-chaîne de sa source, ou un énoncé qui ajoute
   des termes, est **refusé** (reprise de l'extraction, `SDD_FACT_RETRIES`, défaut 2) ; **couverture inverse** :
   toute phrase qu'aucun fait ne reprend devient un fait recopié mot pour mot.
4. **detect_conflicts** (code) : chaque interdiction de la constitution (« Pas de… », « Aucun… », « Sans… ») est
   comparée aux faits du brief (liste fermée de concepts : authentification ↔ « se connecte… mot de passe »,
   e-mail, interface web, réseau, base de données, déploiement…). L'IA signale, l'humain tranche.
5. **gate** ⏸ : l'humain répond aux questions (ses réponses deviennent des faits) et **écarte** les faits qui ne
   s'appliquent pas (`remove_facts`) ; le registre est ensuite **figé**.
6. **specify / plan / tasks** ne reçoivent que le registre (et l'artefact amont) : chaque exigence cite des
   `FAIT-xxx` existants, **chaque fait est cité au moins une fois**, tout texte entre guillemets est recopié
   d'un fait ; plan et tâches ne référencent que des identifiants existants.
7. **implement** : en plus des contrôles de code de l'archi 0 (dépendances, fichiers de données, tests factices,
   SQLite « :memory: »), **tout message affiché** (`print`, exception levée, `detail=`…) doit être un message du
   registre ou n'être fait que de mots des faits. Toute erreur est renvoyée au modèle (reprise bornée), puis à
   l'humain si elle persiste.

Compteurs propres versés dans l'Excel : faits du registre, faits refusés par `check_verbatim`, faits écartés par
l'humain, et pour toutes les architectures les reprises (sorties rejetées par le validateur).

## Archi 0 : « AI factory », un producteur, un Gardien, un Correcteur

D'un côté, le **graphe SDD** produit (spec, plan, tâches, code). De l'autre, le **Gardien**, un graphe LangGraph
compilé à part, vérifie après **chaque** étape la cohérence brief ↔ spec ↔ plan ↔ tâches ↔ code. Au moindre
problème, il lève une alerte et **met le workflow en pause** (`interrupt()` + checkpointer) jusqu'à la décision
humaine : **répondre** (sources `A-xxx`), **corriger** (sources `F-xxx`), **accepter le risque** (justification
obligatoire), **continuer** (avertissements seulement) ou **arrêter**. Le workflow reprend ensuite **au bon nœud**
(celui qui a produit l'erreur), et chaque contrôle et chaque décision sont écrits dans un **journal d'audit**.

| Gravité | Effet | Exemples |
|---|---|---|
| ⛔ bloquante | pause obligatoire | question ouverte, réponse humaine ignorée, citation inventée, exigence sans tâche, fichier de données ou dépendance qu'aucune source ne demande, tests en échec |
| ⚠️ avertissement | pause, l'humain acquitte | nom de fichier choisi par l'IA (format demandé, nom non), élément de plan sans tâche, constat sémantique mineur |
| ℹ️ info | tracé, sans pause | modules de la bibliothèque standard utilisés, fichier partagé entre tâches, risque déjà accepté |

- **Déterministe d'abord** (`guardian.py`) : le gros des contrôles est du code pur. Le Gardien ne fait pas confiance
  aux erreurs rapportées par le producteur : il revalide tout à partir des artefacts.
- **Sémantique ensuite** (LLM, facultatif, idéalement un autre modèle) : contradiction, déformation, hors périmètre.
  Il ne peut **qu'ajouter** des alertes ; un constat qui cite un id inexistant est écarté.
- **Plus d'implémentation tant qu'une question reste ouverte**, et une question sans réponse ne disparaît jamais d'elle-même.
- **Correcteur** (`corrector.py`, 3e agent) : avant de vous solliciter, il propose des corrections **ciblées**
  (patchs `set` / `append` / `remove`) pour les alertes mécaniques (citation manquante, réponse non reprise,
  exigence non couverte…). Chaque patch est revalidé par le code et n'est gardé que s'il réduit les erreurs ;
  le Gardien revérifie ensuite tout. Tours bornés (`SDD_CORRECTOR_ROUNDS`, 2), modèle réglable
  (`SDD_CORRECTOR_MODEL`), désactivable (`--no-corrector`). Les questions ouvertes restent à l'humain.
- **Mode usine** (défaut) : pause uniquement sur alerte. **Mode supervisé** : pause aussi à chaque étape.

## Garde-fous du producteur : le LLM propose, du code déterministe dispose

| Garde-fou | Où | Ce qu'il empêche |
|---|---|---|
| Découpage constitution/brief en énoncés `C-001`, `B-001`… **sans LLM** | `ingest.py` | sources non identifiables |
| Sortie structurée `json_schema` + Pydantic `extra="forbid"`, température 0 | `llm.py`, `models.py` | champs inventés, texte libre |
| Citation **mot pour mot** obligatoire pour chaque exigence | `validate_spec` | exigences sans origine |
| **Ancrage lexical** (≥ 70 % des mots porteurs présents dans les sources) | `grounding_ratio` | ajouts (« priorité », « OAuth »…) |
| Chaque phrase du brief → exigence **ou** question ; chaque réponse `A-xxx` → citée par une exigence | `validate_spec` | oublis silencieux, réponses perdues |
| `clarify` ne produit que des questions ; les réponses humaines deviennent des sources `A-xxx` | `clarify`, `gate` | suppositions |
| Choix techno uniquement s'ils sont **nommés** dans une source | `validate_plan` | stack inventée |
| Tâches liées à exigence + plan, critères d'acceptation **copiés** | `validate_tasks` | tâches « bonus » |
| L'implémentation ne touche **que** les fichiers déclarés ; écrite seulement après le feu vert du Gardien | `validate_implementation`, `apply_impl` | effets de bord |
| `verify` lance pytest ; `fix` n'a pas le droit de modifier les tests | `run_tests`, `validate_fix` | « triche » sur les tests |

## Graphe LangGraph

```
START → constitution → specify → clarify ─► guardian ─(alerte)─► gate ⏸ ─► reprise au bon nœud
                                   plan ─► guardian ─(ok)─► tasks → analyze ─► guardian ─► implement ─► guardian
                                   ─► apply_impl ─► (tâche suivante | verify ⇄ fix) ─► guardian ─► END
```

Usage standard de LangGraph : `StateGraph`, arêtes conditionnelles, sous-graphe (le Gardien), réducteur
(`Annotated[list, operator.add]` pour le journal d'audit), `interrupt()` + `Command(resume=…)`, checkpointer SQLite
(reprise avec `--thread`). Côté LangChain : `ChatPromptTemplate | llm.with_structured_output(...)` (LCEL) et
`with_fallbacks` pour le modèle de secours.

## Modèle : Gemini (gratuit) par défaut

Par défaut **Google Gemini `gemini-3.5-flash-lite`** (Gardien identique, secours `gemini-3.1-flash-lite`) via l'API gratuite : les modèles « flash » gratuits sont limités à 20 requêtes par jour, trop peu pour un run complet (clé sur https://aistudio.google.com/apikey).
Rien ne tourne sur votre machine. Les modèles ouverts dépendent du compte (`gemini-2.5-flash` est fermé aux
nouveaux comptes) : la barre latérale de l'UI liste ceux **réellement disponibles pour votre clé** et permet de
choisir le modèle principal et un modèle de secours (même clé, quota séparé). Si `GROQ_API_KEY` est aussi
renseignée, le secours par défaut est Groq : une panne, un délai dépassé ou un quota épuisé chez Gemini bascule
automatiquement l'appel chez Groq (`SDD_FALLBACK_PROVIDER`). La sortie structurée passe le JSON Schema à Gemini (`response_json_schema`),
qui contraint la génération.

Toujours disponibles, via la barre latérale de l'UI, `--provider`/`--model` en CLI, ou le `.env` :
`groq` (`openai/gpt-oss-120b`, rapide mais quota journalier) et `ollama` (LLM local, optionnel :
`pip install -e ".[ollama]"`).

## Démarrage

Python **3.11 à 3.13** (sur macOS, si `python3` est en 3.14+ : `brew install python@3.13`).

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"
cp .env.example .env              # puis coller la clé Gemini après GOOGLE_API_KEY=
```

### Interface web locale (recommandé)

```bash
sdd-ui                            # ouvre http://localhost:8501
```

Collez un brief (et une constitution facultative), lancez : chaque étape s'affiche au fil de l'eau. Quand le
Gardien lève une alerte, la **boîte d'alertes** affiche le détail (code, gravité, ids concernés, étape de reprise)
et vous **répondez**, **corrigez**, **acceptez le risque** (avec justification), **continuez** ou **arrêtez**.
La barre latérale règle le Gardien (mode usine / supervisé, contrôle sémantique, modèle du Gardien). Les artefacts et le code générés
sont visibles dans l'onglet « Fichiers générés », téléchargeables en zip, et écrits dans `out/ui/<session>/`.
L'interface ne parle jamais au modèle elle-même : elle passe par le même graphe et les mêmes validateurs que la CLI.

### Ligne de commande

```bash
sdd examples/brief.md --constitution examples/constitution.md --require-tests
sdd examples/brief.md --supervised      # pause à chaque étape, pas seulement sur alerte
sdd examples/brief.md --no-semantic     # Gardien 100 % déterministe (aucun appel LLM de contrôle)
sdd examples/brief.md --provider groq   # changer de fournisseur ponctuellement
sdd examples/brief.md --archi archi-1   # architecture 1 : registre de faits
# archi 1 en non interactif : écarter un fait à la relecture du registre
sdd x --thread <session> --batch --decision '{"action": "answer", "answers": {"QC-001": "..."}, "remove_facts": ["FAIT-005"]}'
python -m pytest                  # tests hors ligne avec un faux LLM (dont les briefs piégés du Gardien)
```

### Coûts LLM : tokens, appels API, prix (rempli automatiquement)

Chaque appel au modèle est mesuré par un callback LangChain standard qui lit `usage_metadata` (tokens réels
renvoyés par le fournisseur, raisonnement compris), y compris les appels en échec (délai, quota, erreur API).

- **En direct** : une ligne 💰 après chaque appel (terminal et interface), avec le cumul de la session ; dans
  l'interface, un panneau « Coûts LLM de la session » (totaux et détail par étape et par modèle).
- **Relevés bruts** : `couts-<session>.jsonl` dans le dossier de la session (écrit au fil de l'eau).
- **Excel** : à chaque pause, fin ou erreur du workflow, la session est versée (sans doublon) dans
  `SDD_COSTS_XLSX` (défaut : `~/Documents/SDD_Langchain/couts-et-comparaison/couts-sdd.xlsx` si ce dossier
  existe, sinon `out/couts-sdd.xlsx`). Feuilles : `Comparaison` (une ligne par architecture), puis pour
  l'architecture `SDD_ARCHI` (défaut `archi-0`) : `runs` (une ligne par session), `étapes` (par étape et modèle),
  `appels` (chaque appel API), et `Tarifs` (prix payants par million de tokens, modifiables : les formules de
  coût s'y réfèrent et vos corrections sont conservées). Coût réel en offre gratuite : 0 $.
- Si l'Excel était ouvert au moment de l'écriture, rien n'est perdu : `sdd-costs out/` reverse toutes les
  sessions trouvées.
- Limite : les nouveaux essais faits en interne par le client Google (`max_retries`) ne sont pas visibles ;
  un appel abandonné pour délai dépassé est compté sans tokens (le fournisseur peut l'avoir facturé).

Le code généré est exécuté par pytest dans un **environnement de test isolé** (`SDD_TEST_VENV`, défaut
`~/.cache/sdd-pipeline/venv-tests`, réutilisé d'un run à l'autre) : avant les tests, les dépendances déclarées
(`requirements.txt` du workspace) et les bibliothèques connues importées par le code (FastAPI, httpx, Playwright…,
liste fermée : un nom inconnu n'est jamais installé) y sont installées, ainsi que Chromium si les tests utilisent
Playwright. pytest tourne dans son propre groupe de processus : tout serveur démarré par les tests est arrêté à la
fin, le port est libéré pour l'essai suivant. Un module connu introuvable, une installation impossible ou un port
déjà occupé avant les tests donnent l'alerte `ENVIRONNEMENT_TESTS` (problème d'environnement) au lieu d'être
envoyés au modèle comme un bug de code ; « Corriger et reprendre » relance alors les tests. `SDD_TEST_INSTALL=0`
désactive l'installation, `SDD_TEST_TIMEOUT` (300 s) borne la durée des tests.
