"""Run directory handling: a manifest that identifies the code, config and inputs of a run."""
import gzip
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                         default=lambda o: sorted(o) if isinstance(o, (set, frozenset)) else str(o))
    return hashlib.sha256(payload.encode()).hexdigest()


def read_jsonl(path):
    """Rows of a JSON-lines file, or of its gzipped copy (runs/ stores traces gzipped)."""
    path = str(path)
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        f = gzip.open(path + ".gz", "rt")
    else:
        f = open(path)
    with f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _git_commit():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "cti2technique", "experiments"],
                                        cwd=ROOT, text=True).strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def served_model(client):
    """What the endpoint reports about the model it serves, plus a fingerprint of the
    checkpoint's config and weight index when its files are readable from here."""
    info = [m.model_dump() for m in client.models.list().data]
    for model in info:
        root = Path(model.get("root") or "")
        files = [p for name in ("config.json", "model.safetensors.index.json") if (p := root / name).is_file()]
        if files:
            model["checkpoint_files"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
            model["checkpoint_weight_bytes"] = sum(p.stat().st_size for p in root.glob("*.safetensors"))
    return info


class RunDirectory:
    """Refuses to overwrite a finished run. status stays "incomplete" until complete() is called."""

    def __init__(self, cfg, args):
        self.path = Path(cfg.output_dir)
        if (self.path / "run_manifest.json").exists():
            with open(self.path / "run_manifest.json") as f:
                if json.load(f).get("status") == "complete":
                    raise FileExistsError(f"{self.path} already holds a finished run; choose another --output-dir")
        self.path.mkdir(parents=True, exist_ok=True)
        sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for package in ("cti2technique", "experiments") for p in sorted((ROOT / package).rglob("*.py"))}
        self.manifest = {"status": "incomplete", "config": asdict(cfg), "arguments": vars(args),
                         "git_commit": _git_commit(), "source_hashes": sources}
        self.save()

    def save(self):
        atomic_json(self.path / "run_manifest.json", self.manifest)

    def write(self, name, value):
        atomic_json(self.path / name, value)

    def complete(self):
        self.manifest["status"] = "complete"
        self.save()
