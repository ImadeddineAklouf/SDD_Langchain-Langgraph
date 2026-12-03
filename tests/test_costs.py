"""Coûts LLM : tokens réels lus par callback, relevés par appel, Excel rempli automatiquement et sans doublon."""
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from sdd import costs, llm


class Out(BaseModel):
    value: str


class UsageChat(BaseChatModel):
    """Faux modèle qui renvoie, comme Gemini, un AIMessage avec usage_metadata et model_name."""
    model: str = "gemini-3.8-flash"
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "usage-chat"

    def _generate(self, messages, stop=None, run_manager=None, **kw: Any) -> ChatResult:
        self.calls += 1
        msg = AIMessage('{"value": "ok"}', response_metadata={"model_name": self.model},
                        usage_metadata={"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200,
                                        "output_token_details": {"reasoning": 50}})
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def with_structured_output(self, schema, **_kw):
        return self | RunnableLambda(lambda m: schema.model_validate_json(m.content))


def test_generate_records_real_tokens_of_each_call(tmp_path):
    costs.begin("s1", tmp_path, {"brief": "Mon brief", "provider": "gemini", "model": "gemini-3.8-flash"})
    # hors graphe, la session est « hors-graphe » : on rattache aussi ce nom au dossier
    costs.begin("hors-graphe", tmp_path)
    m = UsageChat()
    calls = {"n": 0}

    def validate(o):  # 1er essai refusé par le validateur, 2e accepté : 2 appels API
        calls["n"] += 1
        return ["corrige"] if calls["n"] == 1 else []

    obj, errs = llm.generate(m, Out, "sys", "payload", validate, max_retries=2)
    assert obj.value == "ok" and errs == []
    rec = costs.session_calls("hors-graphe")
    assert [r["status"] for r in rec] == ["rejetée par le validateur", "ok"]
    assert rec[0]["input_tokens"] == 1000 and rec[0]["output_tokens"] == 200 and rec[0]["reasoning_tokens"] == 50
    t = costs.totals(rec)
    assert t["calls"] == 2 and t["total_tokens"] == 2400
    assert t["cost_usd"] == pytest.approx(2 * (1000 * 0.75 + 200 * 3.75) / 1e6)


def test_failed_call_counts_as_api_call_without_tokens(tmp_path):
    costs.begin("hors-graphe", tmp_path / "x")

    class Boom(UsageChat):
        def _generate(self, *a, **k):
            from langchain_core.exceptions import ModelNotFoundError
            raise ModelNotFoundError("404 model not found")

    with pytest.raises(Exception):
        llm.generate(Boom(), Out, "sys", "p", lambda o: [], max_retries=0)
    rec = costs.session_calls("hors-graphe")
    assert len(rec) == 1 and rec[0]["status"] == "erreur API" and rec[0]["total_tokens"] == 0
    assert costs.totals(rec)["failed"] == 1


def test_step_and_session_come_from_langgraph(tmp_path):
    from langgraph.graph import END, START, StateGraph
    from typing_extensions import TypedDict

    class S(TypedDict):
        v: str

    def specify(state):
        obj, _ = llm.generate(UsageChat(), Out, "sys", "p", lambda o: [], max_retries=0)
        return {"v": obj.value}

    g = StateGraph(S)
    g.add_node("specify", specify)
    g.add_edge(START, "specify")
    g.add_edge("specify", END)
    costs.begin("t42", tmp_path)
    g.compile().invoke({"v": ""}, {"configurable": {"thread_id": "t42"}})
    rec = costs.session_calls("t42")
    assert len(rec) == 1 and rec[0]["step"] == "specify" and rec[0]["object"] == "Out"


def test_excel_is_filled_and_updated_without_duplicates(tmp_path, monkeypatch):
    from openpyxl import load_workbook

    xlsx = tmp_path / "couts.xlsx"
    monkeypatch.setenv("SDD_COSTS_XLSX", str(xlsx))
    monkeypatch.setattr(costs, "_graph_context", lambda: ("e1", "specify"))
    costs.begin("e1", tmp_path, {"brief": "Charge des équipes", "provider": "gemini", "model": "gemini-3.5-flash"})
    u = costs.UsageHandler()
    u.usages.append(("gemini-3.5-flash", {"input_tokens": 4000, "output_tokens": 800, "total_tokens": 4800}))
    costs.record(u, "Spec", "principal (gemini-3.5-flash)", "gemini", "gemini-3.5-flash", 3.0, "ok")
    assert "Excel" in costs.finish("e1", "en pause : décision humaine attendue")
    # l'utilisateur corrige un prix à la main : il doit être conservé
    wb = load_workbook(xlsx)
    for row in wb["Tarifs"].iter_rows(min_row=2):
        if row[0].value == "gemini-3.5-flash":
            row[1].value = 9.0
    wb.save(xlsx)
    u2 = costs.UsageHandler()
    u2.usages.append(("unknown-model", {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}))
    costs.record(u2, "Plan", "principal (unknown-model)", "gemini", "unknown-model", 1.0, "ok")
    costs.finish("e1", "terminé")

    wb = load_workbook(xlsx)
    assert wb.sheetnames == ["Comparaison", "archi-0 runs", "archi-0 étapes", "archi-0 appels", "Tarifs"]
    runs = list(wb["archi-0 runs"].iter_rows(min_row=2, values_only=True))
    assert len(runs) == 1  # une seule ligne par session, mise à jour
    r = dict(zip(costs.RUN_COLS, runs[0]))
    assert (r["Statut"], r["Brief"], r["Appels API"], r["Tokens entrée"], r["Tokens total"]) == \
        ("terminé", "Charge des équipes", 2, 4010, 4815)
    assert str(r["Coût si payant ($)"]).startswith("=SUMIFS(")
    assert len(list(wb["archi-0 appels"].iter_rows(min_row=2))) == 2
    tarifs = {row[0]: row[1] for row in wb["Tarifs"].iter_rows(min_row=2, values_only=True)}
    assert tarifs["gemini-3.5-flash"] == 9.0 and "unknown-model" in tarifs
    cmp_rows = {row[0]: row for row in wb["Comparaison"].iter_rows(min_row=2, values_only=True)}
    assert cmp_rows["archi-0"][2].startswith("=COUNTA") and cmp_rows["archi-1"][2] == "pas encore testée"


def test_excel_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("SDD_COSTS_XLSX", "0")
    costs.begin("d1", tmp_path)
    assert "désactivé" in costs.finish("d1", "terminé")
    assert costs.jsonl_of(tmp_path, "d1").exists()
