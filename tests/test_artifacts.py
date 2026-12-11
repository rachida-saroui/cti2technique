import gzip
import json
from types import SimpleNamespace

from cti2technique.artifacts import read_jsonl, served_model


class Model:
    def __init__(self, **fields):
        self.fields = fields

    def model_dump(self):
        return dict(self.fields)


def test_served_model_records_the_checkpoint_files(tmp_path):
    (tmp_path / "config.json").write_text('{"architectures": ["X"]}')
    (tmp_path / "model.safetensors").write_bytes(b"0" * 10)
    client = SimpleNamespace(models=SimpleNamespace(
        list=lambda: SimpleNamespace(data=[Model(id="Qwen/Qwen3.8-27B", root=str(tmp_path))])))
    info = served_model(client)
    assert info[0]["id"] == "Qwen/Qwen3.8-27B"
    assert set(info[0]["checkpoint_files"]) == {"config.json"}
    assert info[0]["checkpoint_weight_bytes"] == 10


def test_read_jsonl_reads_plain_and_gzipped_files(tmp_path):
    rows = [{"doc": "a", "sentence_index": 0}, {"doc": "a", "sentence_index": 1}]
    plain = tmp_path / "plain" / "traces_test.jsonl"
    plain.parent.mkdir()
    plain.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    packed = tmp_path / "packed" / "traces_test.jsonl"
    packed.parent.mkdir()
    with gzip.open(str(packed) + ".gz", "wt") as f:
        f.write("\n".join(json.dumps(r) for r in rows))
    assert read_jsonl(plain) == rows
    assert read_jsonl(packed) == rows
