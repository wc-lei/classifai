"""Regression tests for the evaluation module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from classifai.evaluation.main import Evaluation
from classifai.evaluation.metrics import ClassificationAccuracy
from classifai.indexers import VectorStore
from classifai.vectorisers.base import VectoriserBase

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


class DummyVectoriser(VectoriserBase):
    """Small deterministic vectoriser that needs no optional dependencies."""

    vocabulary = ("hello", "world", "goodbye", "moon")

    def transform(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return np.array(
            [[float(token in text.lower().split()) for token in self.vocabulary] for text in texts],
            dtype=float,
        )


@pytest.fixture
def vector_store(tmp_path):
    """Build an in-memory VectorStore for evaluation tests."""
    csv_path = tmp_path / "kb.csv"
    csv_path.write_text(
        "label,text\na,hello world\nb,goodbye moon\n",
        encoding="utf-8",
    )
    return VectorStore(
        str(csv_path),
        "csv",
        DummyVectoriser(),
        skip_save=True,
        quiet_mode=True,
    )


def test_evaluation_handles_duplicate_ground_truth_index(vector_store):
    """Duplicate DataFrame indexes should not produce duplicate internal qids."""
    ground_truths = pd.DataFrame(
        {"text": ["hello world", "goodbye moon"], "label": ["a", "b"]},
        index=[0, 0],
    )
    evaluator = Evaluation(ground_truths, ["accuracy"])

    results = evaluator.evaluate([vector_store], ["dummy"])

    assert evaluator.ground_truths["qid"].is_unique
    assert results.loc["dummy", "accuracy"] == 1.0


def test_evaluate_length_mismatch_error_is_single_message(vector_store):
    """Length-mismatch ValueError should carry one formatted message, not a tuple."""
    ground_truths = pd.DataFrame({"text": ["hello world"], "label": ["a"]})
    evaluator = Evaluation(ground_truths, ["accuracy"])

    with pytest.raises(ValueError) as exc_info:
        evaluator.evaluate([vector_store], [])

    assert len(exc_info.value.args) == 1
    assert "Length vectorStores = 1" in str(exc_info.value)


def test_accuracy_on_empty_frame_returns_zero():
    """Accuracy should return 0.0 instead of dividing by zero for empty input."""
    empty = pd.DataFrame({"doc_label": [], "ground_truth_label": []})

    result = ClassificationAccuracy().evaluate(empty)

    assert result.value == 0.0
