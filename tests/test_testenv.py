"""Environnement des tests du code généré : dépendances installées à part, module manquant = environnement."""
from pathlib import Path

from sdd import testenv
from sdd.graph import run_tests
from sdd.guardian import check_verify


def _ws(tmp_path: Path, files: dict) -> Path:
    for name, content in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return tmp_path


APP = {
    "main.py": "from fastapi import FastAPI\nimport sqlite3\nfrom models import taux\napp = FastAPI()\n",
    "models.py": "def taux(c, p):\n    return round(p / c * 100)\n",
    "tests/test_api.py": "from fastapi.testclient import TestClient\nfrom main import app\n\ndef test_x():\n    pass\n",
    "tests/test_ui.py": "def test_S1_vert(page):\n    page.goto('http://localhost:8000')\n",
    "tests/test_model.py": "import inventemoi\n",
}


def test_requirements_from_imports_only_known_libraries(tmp_path):
    ws = _ws(tmp_path, APP)
    pkgs, unknown = testenv.requirements(ws)
    # stdlib (sqlite3) et modules locaux (models, main) exclus ; httpx pour TestClient ; Playwright pour `page`
    assert pkgs == ["fastapi", "httpx", "playwright", "pytest-playwright"]
    assert unknown == ["inventemoi"]  # jamais installé au hasard


def test_declared_requirements_are_installed_too(tmp_path):
    ws = _ws(tmp_path, {"requirements.txt": "uvicorn>=0.30  # serveur\n-r autre.txt\n", "a.py": "x = 1\n"})
    assert testenv.requirements(ws)[0] == ["uvicorn>=0.30"]


def test_known_missing_module_is_an_environment_problem(tmp_path):
    ws = _ws(tmp_path, APP)
    assert "fastapi" in testenv.environment_problem("E   ModuleNotFoundError: No module named 'fastapi'", ws)
    # module inconnu : vrai bug du code, à corriger par le modèle
    assert testenv.environment_problem("E   ModuleNotFoundError: No module named 'inventemoi'", ws) is None


def test_env_error_gives_dedicated_alert_and_skips_corrections(tmp_path, monkeypatch):
    ws = _ws(tmp_path, {"tests/test_a.py": "import modulequinexistepas\n\ndef test_a():\n    pass\n"})
    monkeypatch.setattr(testenv, "ensure", lambda ws, progress=None: (__import__("sys").executable, None))
    monkeypatch.setattr(testenv, "environment_problem", lambda out, ws: "fastapi introuvable")
    res = run_tests(ws)
    assert not res["passed"]
    assert res["env_error"] == "fastapi introuvable"
    alerts = check_verify({"verify": res})
    assert [a["code"] for a in alerts] == ["ENVIRONNEMENT_TESTS"] and alerts[0]["redo"] == "verify"


def test_install_failure_is_reported_without_running_pytest(tmp_path, monkeypatch):
    ws = _ws(tmp_path, {"tests/test_a.py": "import fastapi\n"})
    monkeypatch.setattr(testenv, "ensure", lambda ws, progress=None: ("python", "Installation impossible"))
    res = run_tests(ws)
    assert res == {"passed": False, "ran": False, "output": "Installation impossible",
                   "env_error": "Installation impossible"}


def test_server_started_by_tests_is_stopped_afterwards(tmp_path):
    """Un serveur lancé par les tests (comme uvicorn dans conftest) ne survit pas à pytest : le port est libéré."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ws = _ws(tmp_path, {"tests/test_srv.py": (
        "import subprocess, sys, time\n"
        f"def test_start():\n"
        f"    subprocess.Popen([sys.executable, '-m', 'http.server', '{port}', '--bind', '127.0.0.1'])\n"
        "    time.sleep(1)\n")})
    res = run_tests(ws)
    assert res["passed"], res["output"]
    import time
    time.sleep(0.5)
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", port)) != 0  # plus personne n'écoute


def test_port_already_busy_is_an_environment_problem(tmp_path):
    import socket

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    port = srv.getsockname()[1]
    try:
        ws = _ws(tmp_path, {"tests/test_ui.py": f"BASE = 'http://localhost:{port}'\n\ndef test_a():\n    pass\n"})
        res = run_tests(ws)
        assert not res["passed"] and str(port) in res["env_error"]
        assert check_verify({"verify": res})[0]["code"] == "ENVIRONNEMENT_TESTS"
    finally:
        srv.close()
