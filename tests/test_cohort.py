import json

from xai_aml.cohort import resolve_models
from xai_aml.common import ROOT


def test_models_are_chosen_on_validation_only(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    results = {"M2 Multi-GIN": {
        "seed42": {"validation_average_precision": 0.10, "test_average_precision": 0.30},
        "seed43": {"validation_average_precision": 0.20, "test_average_precision": 0.01}}}
    (out / "models.json").write_text(json.dumps({"results": results}))
    config = {"output": str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
              "models": {"M2": {"kind": "m2", "select": "best_validation_ap",
                                "family": "M2 Multi-GIN", "runs": "outputs/x/m2"},
                         "M1": {"kind": "m1", "run": "outputs/y/m1/seed42"}}}
    resolve_models(config)
    assert config["models"]["M2"]["run"] == "outputs/x/m2/seed43"
    assert config["models"]["M1"]["run"] == "outputs/y/m1/seed42"
