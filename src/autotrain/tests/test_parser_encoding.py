import pytest

from autotrain import parser


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_local_yaml_preserves_non_ascii_values(tmp_path, monkeypatch, encoding):
    def open_with_ascii_default(path, mode="r", **kwargs):
        if "b" not in mode:
            kwargs.setdefault("encoding", "ascii")
        return open(path, mode, **kwargs)

    monkeypatch.setattr(parser, "open", open_with_ascii_default, raising=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """\
task: text-classification
backend: local
base_model: bert-base-uncased
project_name: demo
log: none
data:
  path: données
  train_split: train
  valid_split: null
  column_mapping:
    text_column: text
    target_column: label
""",
        encoding=encoding,
    )

    assert parser.AutoTrainConfigParser(str(config_path)).parsed_config["data_path"] == "données"
