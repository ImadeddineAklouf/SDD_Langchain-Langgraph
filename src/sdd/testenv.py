"""Environnement d'exécution des tests du code généré (étape verify), séparé de celui du pipeline.

Problème corrigé : le code généré importe des bibliothèques (FastAPI, Playwright…) absentes de l'environnement du
pipeline ; pytest échouait sur « ModuleNotFoundError » et cette erreur d'ENVIRONNEMENT était envoyée au modèle
comme un bug de code à corriger, ce qu'il ne peut pas faire.

Désormais, avant de lancer pytest :
1. on lit les dépendances DÉCLARÉES (requirements.txt du workspace) et les imports du code (analyse AST) ;
2. seules les bibliothèques connues (table KNOWN ci-dessous) ou déclarées sont installées : un nom inconnu n'est
   jamais installé au hasard (il peut s'agir d'un module local manquant, donc d'un vrai bug, ou d'un nom inventé) ;
3. l'installation se fait dans un environnement virtuel dédié et réutilisé (SDD_TEST_VENV), jamais dans celui du
   pipeline ; les navigateurs Playwright sont installés si les tests en ont besoin ;
4. si un module connu reste introuvable, ou si l'installation échoue, c'est signalé comme un problème
   d'environnement (alerte ENVIRONNEMENT_TESTS), sans appel au modèle.

SDD_TEST_INSTALL = 1 (défaut) | 0 : 0 = tests lancés avec le Python du pipeline, sans rien installer
SDD_TEST_VENV    = dossier de l'environnement de test (défaut ~/.cache/sdd-pipeline/venv-tests)
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# module importé -> paquet pip. Liste fermée : rien d'autre n'est installé automatiquement.
KNOWN = {
    "fastapi": "fastapi", "starlette": "starlette", "uvicorn": "uvicorn", "httpx": "httpx",
    "requests": "requests", "pydantic": "pydantic", "flask": "flask", "jinja2": "jinja2",
    "multipart": "python-multipart", "aiofiles": "aiofiles", "sqlalchemy": "sqlalchemy",
    "playwright": "playwright", "pytest_playwright": "pytest-playwright", "yaml": "pyyaml",
    "dotenv": "python-dotenv", "numpy": "numpy", "pandas": "pandas", "bs4": "beautifulsoup4",
    "PIL": "pillow", "click": "click", "typer": "typer", "rich": "rich", "openpyxl": "openpyxl",
    "pytest_asyncio": "pytest-asyncio", "anyio": "anyio",
}
ALWAYS = {"pytest", "_pytest", "conftest"}
_PAGE_FIXTURE = re.compile(r"def\s+test_\w*\s*\([^)]*\bpage\b", re.S)
_MISSING = re.compile(r"No module named '([\w.]+)'")


def _py_files(ws: Path) -> list[Path]:
    return [p for p in ws.rglob("*.py") if "__pycache__" not in p.parts and ".venv" not in p.parts]


def local_modules(ws: Path) -> set[str]:
    """Modules du projet lui-même (fichiers et paquets à la racine, dans src/ et tests/)."""
    names = set()
    for base in (ws, ws / "src", ws / "tests"):
        if base.is_dir():
            names |= {p.stem for p in base.glob("*.py")}
            names |= {p.name for p in base.iterdir() if p.is_dir()}
    return names


def imported_modules(ws: Path) -> set[str]:
    """Modules de premier niveau importés par le code (imports absolus)."""
    mods: set[str] = set()
    for f in _py_files(ws):
        try:
            tree = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods.add(node.module.split(".")[0])
    return mods - set(sys.stdlib_module_names) - ALWAYS - local_modules(ws)


def declared(ws: Path) -> list[str]:
    """Lignes de requirements.txt (dépendances déclarées par le code généré), sans options pip."""
    f = ws / "requirements.txt"
    if not f.exists():
        return []
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            out.append(line)
    return out


def needs_browser(ws: Path) -> bool:
    tests = [f for f in _py_files(ws) if f.name.startswith("test_") or f.name == "conftest.py"]
    text = "\n".join(f.read_text(encoding="utf-8", errors="replace") for f in tests)
    return "playwright" in text or bool(_PAGE_FIXTURE.search(text))


def requirements(ws: Path) -> tuple[list[str], list[str]]:
    """(paquets à installer, modules importés inconnus non installés)."""
    imports = imported_modules(ws)
    pkgs = set(declared(ws)) | {KNOWN[m] for m in imports if m in KNOWN}
    if "fastapi" in pkgs or "starlette" in pkgs:
        pkgs.add("httpx")  # requis par fastapi.testclient / starlette.testclient
    if needs_browser(ws):
        pkgs |= {"playwright", "pytest-playwright"}
    unknown = sorted(m for m in imports if m not in KNOWN)
    return sorted(pkgs), unknown


def venv_dir() -> Path:
    return Path(os.getenv("SDD_TEST_VENV", str(Path.home() / ".cache" / "sdd-pipeline" / "venv-tests"))).expanduser()


def _venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _run(cmd: list[str], timeout: int) -> tuple[bool, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        return False, f"Délai dépassé ({timeout} s) : {' '.join(cmd[:4])}…"
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc}"


def ensure(ws: Path, progress=lambda _m: None) -> tuple[str, str | None]:
    """Prépare l'environnement de test. Renvoie (python à utiliser, erreur d'environnement ou None)."""
    pkgs, _unknown = requirements(ws)
    if not pkgs or os.getenv("SDD_TEST_INSTALL", "1").strip().lower() in ("0", "false", "non", "no"):
        return sys.executable, None
    venv = venv_dir()
    py = _venv_python(venv)
    if not py.exists():
        progress(f"Tests : création de l'environnement de test isolé ({venv})…")
        ok, out = _run([sys.executable, "-m", "venv", str(venv)], 300)
        if not ok:
            return sys.executable, f"Création de l'environnement de test impossible ({venv}) : {out}"
    marker = venv / ".sdd-installed.json"
    try:
        done = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        done = {"packages": [], "browser": False}
    missing = sorted((set(pkgs) | {"pytest"}) - set(done["packages"]))
    if missing:
        progress(f"Tests : installation des dépendances du code généré ({', '.join(missing)})…")
        ok, out = _run([str(py), "-m", "pip", "install", "-q", "--disable-pip-version-check", *missing], 900)
        if not ok:
            return str(py), (f"Installation des dépendances impossible ({', '.join(missing)}) dans {venv}. "
                             f"Vérifiez la connexion Internet ou les noms dans requirements.txt. Détail : {out}")
        done["packages"] = sorted(set(done["packages"]) | set(missing))
    if needs_browser(ws) and not done.get("browser"):
        progress("Tests : installation du navigateur Chromium pour Playwright (une seule fois, ≈ 150 Mo)…")
        ok, out = _run([str(py), "-m", "playwright", "install", "chromium"], 900)
        if not ok:
            return str(py), f"Installation du navigateur Playwright impossible. Détail : {out}"
        done["browser"] = True
    marker.write_text(json.dumps(done), encoding="utf-8")
    return str(py), None


def environment_problem(output: str, ws: Path) -> str | None:
    """Si pytest a échoué parce qu'une bibliothèque CONNUE manque (problème d'environnement, pas de code)."""
    missing = sorted({m.split(".")[0] for m in _MISSING.findall(output)})
    known = [m for m in missing if m in KNOWN or m in {"pytest_playwright"}]
    if not known:
        return None  # module inconnu (module local manquant, nom inventé…) : c'est un bug du code, à corriger
    return (f"Bibliothèque(s) introuvable(s) dans l'environnement de test : {', '.join(known)}. Ce n'est pas un "
            f"bug du code généré : installez-les (pip install {' '.join(KNOWN.get(m, m) for m in known)}) "
            f"dans {venv_dir()} ou vérifiez SDD_TEST_INSTALL, puis reprenez : les tests seront relancés.")


_PORT = re.compile(r"(?:localhost|127\.0\.0\.1|0\.0\.0\.0)(?::|[\"']\s*,\s*)(\d{2,5})|port\s*=\s*(\d{2,5})")


def ports_used(ws: Path) -> list[int]:
    """Ports réseau cités par le code généré (ex. localhost:8000, port=8000)."""
    found: set[int] = set()
    for f in _py_files(ws):
        for a, b in _PORT.findall(f.read_text(encoding="utf-8", errors="replace")):
            n = int(a or b)
            if 1024 <= n <= 65535:
                found.add(n)
    return sorted(found)


def busy_ports(ws: Path) -> list[int]:
    """Ports cités par le code et déjà occupés AVANT les tests (serveur oublié, autre application)."""
    import socket

    busy = []
    for port in ports_used(ws):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.3)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                busy.append(port)
    return busy


def run_isolated(cmd: list[str], cwd: Path, env: dict, timeout: int) -> tuple[int | None, str]:
    """Lance pytest dans son propre groupe de processus et, à la fin (même en cas de délai dépassé), arrête
    TOUT ce qu'il a démarré (ex. serveur uvicorn des tests d'acceptance) : aucun serveur ne reste en vie pour
    occuper le port lors de l'essai suivant. Renvoie (code de retour ou None si délai dépassé, sortie)."""
    import signal

    posix = os.name == "posix"
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=posix)
    try:
        out, _ = p.communicate(timeout=timeout)
        code = p.returncode
    except subprocess.TimeoutExpired:
        out, code = "", None
    finally:
        if posix:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(p.pid, sig)
                except (ProcessLookupError, PermissionError):
                    break
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    continue
        elif p.poll() is None:
            p.kill()
        if code is None:
            try:
                out = p.communicate(timeout=5)[0] or ""
            except Exception:  # noqa: BLE001
                out = ""
    return code, out or ""
