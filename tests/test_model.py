from src.model import build_tfidf_logreg_pipeline


def test_build_tfidf_logreg_pipeline_has_expected_steps() -> None:
    pipeline = build_tfidf_logreg_pipeline()
    assert list(pipeline.named_steps) == ["tfidf", "classifier"]
