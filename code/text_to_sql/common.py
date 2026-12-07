import hashlib
import json
import os
import tempfile
import tomllib
from pathlib import Path


class Project:
    def __init__(self, config_path):
        config_path = Path(config_path).resolve()
        self.root = config_path.parent
        with config_path.open("rb") as file:
            self.config = tomllib.load(file)

    def path(self, name):
        return self.root / self.config["paths"][name]

    def split(self, name):
        return self.path("artifacts") / "splits" / f"{name}.jsonl"

    def database_root(self, split):
        return self.path("dev_databases" if split == "final" else "train_databases")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            file.write(content)
            file.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_jsonl(path, records):
    payload = "".join(
        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n" for record in records
    )
    write_text(path, payload)


def sha256_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
