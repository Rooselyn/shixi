import json
import re
from pathlib import Path


def opd_teacher_settings(project, manifest=None):
    settings = project.config["opd"]
    if manifest is None:
        return settings
    snapshot = json.loads(Path(manifest).read_text())
    hashes = snapshot["sha256"]
    required = {"config.json", "tokenizer.json", "chat_template.jinja", "model.safetensors.index.json"}
    if not required <= hashes.keys() or any(
        Path(name).name != name or not re.fullmatch("[0-9a-f]{64}", digest)
        for name, digest in hashes.items()
    ):
        raise ValueError("Invalid OPD teacher metadata digests")
    if not re.fullmatch("[0-9a-f]{40}", snapshot["revision"]):
        raise ValueError("An OPD teacher manifest must pin a model commit")
    if snapshot["alignment"] not in {"shared_vocabulary", "shared_token_bytes"}:
        raise ValueError("An OPD teacher manifest must specify its token alignment")
    if not re.fullmatch("opd-[a-z0-9-]+", snapshot["evaluation_name"]):
        raise ValueError("Invalid OPD teacher evaluation name")
    path = Path(snapshot["local_path"])
    if len(path.parts) != 2 or path.parts[0] != "models" or path.parts[1] == "..":
        raise ValueError("An OPD teacher manifest must point to a model directory")
    return {
        **settings, "teacher_model": snapshot["model"], "teacher_revision": snapshot["revision"],
        "teacher_sha256": hashes, "teacher_path": str(path), "alignment": snapshot["alignment"],
        "evaluation_name": snapshot["evaluation_name"],
    }
