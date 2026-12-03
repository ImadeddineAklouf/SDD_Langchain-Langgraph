"""Les tests n'écrivent jamais dans le vrai fichier Excel des coûts."""
import pytest


@pytest.fixture(autouse=True)
def costs_xlsx_in_tmp(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("SDD_COSTS_XLSX", str(tmp_path_factory.mktemp("excel") / "couts-test.xlsx"))
    monkeypatch.delenv("SDD_ARCHI", raising=False)
