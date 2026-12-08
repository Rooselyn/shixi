import hashlib
import json
import os
import tempfile
import tomllib
from pathlib import Path


BIRD_DEV_DATABASES = "data/bird-dev-2025-11-06/dev_databases"
LEGACY_DEV_DATABASES = "data/bird-mini-dev-2026/dev_databases"


class Project:
    def __init__(self, config_path):
        config_path = Path(config_path).resolve()
        self.root = config_path.parent
        with config_path.open("rb") as file:
            self.config = tomllib.load(file)

    def path(self, name):
        relative = self.config["paths"][name]
        path = self.root / relative
        if name == "dev_databases" and relative == BIRD_DEV_DATABASES and not path.exists():
            legacy = self.root / LEGACY_DEV_DATABASES
            if legacy.is_dir():
                return legacy
        return path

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
