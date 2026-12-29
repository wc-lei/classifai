"""Tests for the Qdrant deployment example script's .env loader."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "DEMO" / "qdrant_deployment.py"


def load_deployment_module():
    """Load the deployment example module without executing main()."""
    spec = importlib.util.spec_from_file_location("qdrant_deployment_example", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_dotenv_sets_missing_values_and_preserves_existing(tmp_path, monkeypatch):
    """A provided .env file should populate missing allowed vars only."""
    module = load_deployment_module()
    monkeypatch.delenv("QDRANT_DEPLOYMENT_TEST_URL", raising=False)
    monkeypatch.delenv("API_DEPLOYMENT_TEST_EXISTING", raising=False)
    monkeypatch.delenv("OPENROUTER_DEPLOYMENT_TEST_QUOTED", raising=False)
    monkeypatch.delenv("UNRELATED_SECRET", raising=False)
    monkeypatch.setenv("API_DEPLOYMENT_TEST_EXISTING", "keep-me")

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "export QDRANT_DEPLOYMENT_TEST_URL=https://example.qdrant.io # inline comment\n"
        "API_DEPLOYMENT_TEST_EXISTING=override-me\n"
        "OPENROUTER_DEPLOYMENT_TEST_QUOTED='quoted value'\n"
        "UNRELATED_SECRET=should-not-load\n",
        encoding="utf-8",
    )

    loaded = module._load_dotenv(env_file)

    assert loaded == env_file.resolve()
    assert os.environ["QDRANT_DEPLOYMENT_TEST_URL"] == "https://example.qdrant.io"
    assert os.environ["API_DEPLOYMENT_TEST_EXISTING"] == "keep-me"
    assert os.environ["OPENROUTER_DEPLOYMENT_TEST_QUOTED"] == "quoted value"
    assert "UNRELATED_SECRET" not in os.environ


def test_load_dotenv_ignores_missing_file(tmp_path):
    """A missing .env path should be a no-op."""
    module = load_deployment_module()

    assert module._load_dotenv(tmp_path / "does-not-exist.env") is None


def test_server_max_query_length_from_dotenv_is_applied_before_import(tmp_path):
    """SERVER_MAX_QUERY_LENGTH loaded from .env should affect server config import."""
    env_file = tmp_path / ".env"
    env_file.write_text("SERVER_MAX_QUERY_LENGTH=123\n", encoding="utf-8")

    env = os.environ.copy()
    env.pop("SERVER_MAX_QUERY_LENGTH", None)
    src_path = str(REPO_ROOT / "src")
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src_path + (os.pathsep + existing_pythonpath if existing_pythonpath else "")

    code = (
        "import importlib.util, pathlib\n"
        f"spec = importlib.util.spec_from_file_location('qdrant_deployment_example', {str(SCRIPT_PATH)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        f"module._load_dotenv(pathlib.Path({str(env_file)!r}))\n"
        "from classifai.servers.pydantic_models import MAX_QUERY_LENGTH\n"
        "print(MAX_QUERY_LENGTH)\n"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )

    assert result.stdout.strip() == "123"
