"""judge_params_from_config carries the bound rubric's provenance (version + hash) to the
judge audit trail, and falls back to the built-in rubric when a name was never bound."""
import hashlib
import logging

from znyx_core.engine.judge_runtime import judge_params_from_config


def _config(**detector):
    return {"enabled": True, **detector,
            "strategy": {"order": ["local_deterministic", "remote_llm"]},
            "backends": {"remote_llm": {"provider": "openai", "model": "gpt-4o-mini",
                                        "auth_value": "sk-test", "rubric_name": "support-tox"}}}


def test_bound_rubric_carries_version_and_hash():
    text = "BLOCK slurs; ALLOW civil complaints."
    params = judge_params_from_config("toxicity", _config(
        rubric=text, rubric_version=3, rubric_hash="ignored", rubric_source="registry"))
    assert params["rubric"] == text
    assert params["rubric_version"] == "3"
    assert params["rubric_hash"] == hashlib.sha256(text.encode()).hexdigest()


def test_typed_rubric_has_hash_but_no_version():
    params = judge_params_from_config("toxicity", _config(rubric="typed"))
    assert params["rubric_version"] is None
    assert params["rubric_hash"] == hashlib.sha256(b"typed").hexdigest()


def test_unbound_name_falls_back_to_builtin_and_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="znyx_core.engine.judge_runtime"):
        params = judge_params_from_config("toxicity", _config())
    assert params is not None and params["rubric"]          # the catalog's toxicity rubric
    assert params["rubric_version"] is None
    assert "support-tox" in caplog.text
