"""Tests for the Qdrant deployment example script's .env loader."""

from __future__ import annotations

import importlib.util
import os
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
    """A provided .env file should populate missing vars only."""
    module = load_deployment_module()
    monkeypatch.delenv("CLASSIFAI_TEST_QDRANT_URL", raising=False)
    monkeypatch.delenv("CLASSIFAI_TEST_EXISTING", raising=False)
    monkeypatch.delenv("CLASSIFAI_TEST_QUOTED", raising=False)
    monkeypatch.setenv("CLASSIFAI_TEST_EXISTING", "keep-me")

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "export CLASSIFAI_TEST_QDRANT_URL=https://example.qdrant.io # inline comment\n"
        "CLASSIFAI_TEST_EXISTING=override-me\n"
        "CLASSIFAI_TEST_QUOTED='quoted value'\n",
        encoding="utf-8",
    )

    module._load_dotenv(env_file)

    assert os.environ["CLASSIFAI_TEST_QDRANT_URL"] == "https://example.qdrant.io"
    assert os.environ["CLASSIFAI_TEST_EXISTING"] == "keep-me"
    assert os.environ["CLASSIFAI_TEST_QUOTED"] == "quoted value"


def test_load_dotenv_ignores_missing_file(tmp_path):
    """A missing .env path should be a no-op."""
    module = load_deployment_module()

    module._load_dotenv(tmp_path / "does-not-exist.env")
