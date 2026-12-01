import pytest
import yaml

from autotrain.parser import AutoTrainConfigParser


@pytest.mark.parametrize("username", [None, "local-user"])
def test_local_config_accepts_hub_without_credentials(tmp_path, username):
    hub = {"push_to_hub": False}
    if username is not None:
        hub["username"] = username
    config = {
        "task": "text-classification",
        "base_model": "bert-base-uncased",
        "project_name": "local-classifier",
        "backend": "local",
        "log": "none",
        "data": {
            "path": "local-data",
            "column_mapping": {"text_column": "text", "target_column": "label"},
            "train_split": "train",
            "valid_split": None,
        },
        "hub": hub,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    params = AutoTrainConfigParser(str(config_path)).parsed_config

    assert params["username"] == username
    assert params["token"] is None
    assert params["push_to_hub"] is False
