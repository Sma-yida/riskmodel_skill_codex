"""Optional, portable project context, including legacy label meaning.

Execution progress stays in logs/task.json and logs/stages/. This file is not an
authorization token, a second task log, or a copy of the modeling configuration.
"""
from pathlib import Path

from common import load_json, save_json

PROJECT_FILE = "config/project.json"


def validate_labels(value):
    if (not isinstance(value, dict) or set(value) != {"0", "1"}
            or any(not isinstance(v, str) or not v.strip() for v in value.values())
            or value["0"].strip() == value["1"].strip()):
        raise ValueError("标签含义必须同时提供不同的 0/1 含义；不能自动推断")
    return {key: value[key].strip() for key in ("0", "1")}


def read_project(root):
    path = Path(root) / PROJECT_FILE
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("项目记录不能是符号链接：" + str(path))
    if not path.exists():
        return {}
    data = load_json(str(path))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("项目记录格式或版本无效：" + str(path))
    if "label_meaning" in data:
        validate_labels(data["label_meaning"])
    # Old projects can contain absolute paths from a different machine.
    # Ignore the obsolete binding in memory; opening a project never rewrites it.
    data.pop("environment", None)
    return data


def update_project(root, *, label_meaning):
    from execution_state import mutation_lock, within, work_root
    root = work_root(root)
    labels = validate_labels(label_meaning)
    with mutation_lock(root):
        data = read_project(root)
        data.setdefault("schema_version", 1)
        data["label_meaning"] = labels
        save_json(str(within(root, PROJECT_FILE)), data)
    return data
