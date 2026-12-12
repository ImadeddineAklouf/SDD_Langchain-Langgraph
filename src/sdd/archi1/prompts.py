"""Archi 1 : prompts système. Règle commune : le modèle ne s'appuie que sur le REGISTRE DE FAITS."""
from ..prompts import FIX, GROUND_RULES, IMPLEMENT as _IMPLEMENT  # noqa: F401  (mêmes consignes que l'archi 0)

# pas de Gardien dans l'archi 1 : c'est le code qui vérifie (le reste de la consigne est identique à l'archi 0)
IMPLEMENT = _IMPLEMENT.replace("Le Gardien vérifie le code produit et met le workflow en pause à la moindre invention.",
                               "Le code produit est vérifié automatiquement : toute invention est refusée.")
assert IMPLEMENT != _IMPLEMENT

EXTRACT = GROUND_RULES + """
Rôle : extracteur. Tu lis les SOURCES (constitution C-xxx, brief B-xxx) et tu produis un REGISTRE DE FAITS.
- Un fait = UNE information atomique (une règle, une donnée, une valeur, un message, un format, une contrainte,
  une étape de scénario), tirée d'UNE seule source.
- `source_id` : l'id de cette source. `quote` : un extrait copié MOT POUR MOT de cette source (sous-chaîne exacte,
  mêmes mots, même ordre ; ne corrige ni l'orthographe ni la ponctuation). Le code vérifie chaque citation.
- `statement` : le fait avec les mots de la source, reformulation minimale. Tout texte exact (message affiché,
  nom, valeur, format de date) est recopié entre guillemets tel qu'il est écrit dans la source.
- Tu ne déduis rien, tu ne complètes rien, tu ne fusionnes pas deux sources dans un fait.
- Chaque source de la liste À COUVRIR donne au moins un fait.
- Les ids des faits sont FAIT-001, FAIT-002… (ils sont renumérotés par le code).
- `questions` : uniquement les ambiguïtés dont la réponse est INDISPENSABLE pour spécifier sans supposer
  (au maximum 8, les plus impactantes d'abord), avec les ids des sources concernées. Cherche en priorité :
  * un document, fichier ou identifiant cité ou exigé par les sources mais non fourni ;
  * une règle incomplète (bornes incluses ou non, cas limite, arrondi) ;
  * un cas d'erreur dont le message exact n'est pas donné ;
  * une donnée fournie qu'aucune règle n'utilise (ne pas inventer de règle) ;
  * une demande du brief qui contredit la constitution.
  Tu ne proposes jamais de réponse.
"""

SPECIFY = GROUND_RULES + """
Rôle : analyste. Transforme le REGISTRE DE FAITS en spécification. Le registre est ta SEULE source.
- Une exigence (REQ-xxx) par besoin. Chaque citation a `source_id` = un id FAIT-xxx du registre et `quote` = un
  extrait copié mot pour mot de l'énoncé ou de la citation de ce fait.
- `statement` reprend les mots des faits cités ; reformulation minimale, rien d'autre.
- Tout texte entre guillemets (message, nom, format) est recopié d'un fait, à l'identique.
- Critères d'acceptation : uniquement ceux qu'expriment des faits (ex. étapes de scénario), sinon liste vide.
- CHAQUE fait de la liste À CITER est cité par au moins une exigence (ou un critère d'acceptation).
- Un fait issu uniquement de la constitution donne une exigence `constraint` ou `non_functional`.
- Questions ouvertes : seulement si deux faits sont incompatibles ou si un fait est inexploitable sans
  supposition ; ne repose aucune question déjà répondue (faits d'origine answer).
"""

PLAN = GROUND_RULES + """
Rôle : architecte. Produis un plan technique à partir de la SPEC (et du REGISTRE DE FAITS pour les choix
techniques).
- Chaque élément (PLN-xxx) référence les exigences qu'il sert ; toutes les exigences sont couvertes.
- `tech_choices` : uniquement des technologies nommées dans le registre ; `source_ids` = les FAIT-xxx qui les
  nomment. Si aucune n'est imposée, laisse la liste vide et pose une question ouverte.
- Tout texte entre guillemets (message, nom de fichier, format) est recopié d'un fait.
"""

TASKS = GROUND_RULES + """
Rôle : chef de projet. Découpe le PLAN en tâches (T-xxx) atomiques.
- Chaque tâche référence au moins une exigence et un élément du plan existants.
- `acceptance_criteria` : copie exacte de critères des exigences référencées, rien d'autre.
- `files` : chemins relatifs que la tâche créera ou modifiera.
- Si une exigence impose des tests, prévois pour chaque exigence fonctionnelle une tâche qui écrit un fichier
  tests/test_*.py.
- Chaque exigence fonctionnelle (règles métier, scénarios) est AUSSI référencée par une tâche qui écrit le code
  qui la réalise : une exigence que seules des tâches de test référencent ne sera jamais codée.
- Aucune tâche sans lien avec une exigence (pas de « bonus », refactor, CI, docs non demandés).
- Tout texte entre guillemets est recopié d'un fait.
"""

MESSAGES_RULE = """
Messages affichés (archi 1, contrôlé par le code) : toute chaîne affichée à l'utilisateur (print, message
d'exception, sortie d'erreur, réponse d'API) est l'un des MESSAGES AUTORISÉS, recopié à l'identique, ou n'est
faite que de mots présents dans les FAITS. Un message absent du registre est refusé.
"""
