"""在个人建模根目录下列出、新建或补齐项目，不覆盖已有文件。"""
import argparse
import json
import os
from pathlib import Path

from common import (BASE_COLUMNS, DEFAULT_WORKDIR, RESULT_KEYS, SKILL_DIR, STAGE_IDS,
                    STARTUP_KEYS, WORKDIR_SUBDIRS, emit, resolve_workdir, sandbox_root,
                    template_path)
from execution_state import TaskError, lock_busy, stage_statuses
from project_state import read_project, update_project, validate_labels


def _directory(path):
    return not path.is_symlink() and path.is_dir()


def _file(path):
    return not path.is_symlink() and path.is_file()


def list_projects():
    """Inspect only standard paths, without opening any project files."""
    base = sandbox_root()
    projects, incomplete = [], []
    for child in sorted(base.iterdir()):
        if not _directory(child):
            continue
        config = child / "config"
        count = 0
        if _directory(config):
            count = sum(_file(config / (stage + "_config.json")) for stage in STAGE_IDS)
        if count == len(STAGE_IDS) and all(_directory(child / d) for d in WORKDIR_SUBDIRS):
            projects.append(child.name)
            continue
        stages = child / "logs" / "stages"
        if count or (_directory(child / "logs") and _directory(stages)
                     and any(_file(stages / (stage + ".json")) for stage in STAGE_IDS)):
            incomplete.append(child.name)

    suggested = DEFAULT_WORKDIR
    number = 2
    while os.path.lexists(base / suggested):  # Broken links also reserve names.
        suggested = f"{DEFAULT_WORKDIR}_{number}"
        number += 1
    return {"ok": True, "projects": projects, "incomplete": incomplete, "suggested_name": suggested}


def plan_workspace(workdir=None, *, new=False):
    """Validate the proposed location and compute missing files without writing."""
    if not workdir or not Path(workdir).is_absolute():
        raise ValueError("请明确指定项目目录的绝对路径")
    requested = Path(workdir)
    if new and os.path.lexists(requested):
        raise ValueError("项目名称已占用，请更换名称或选择继续已有项目：" + requested.name)
    if requested.is_symlink():
        raise ValueError("工作目录不能是符号链接：" + str(requested))
    root = requested.parent.resolve() / requested.name if new else requested.resolve()
    skill = Path(SKILL_DIR).resolve()
    if root == skill or skill in root.parents or root in skill.parents:
        raise ValueError("工作目录必须与 skill 目录分开，不能使用 skill 内部目录或其父目录")
    # Check all collisions and templates before creating anything.
    paths = [root] + [root / d for d in WORKDIR_SUBDIRS]
    if not new:
        for path in paths:
            if path.is_symlink() or (path.exists() and not path.is_dir()):
                raise ValueError("目录位置被文件或链接占用：" + str(path))
        read_project(root)  # A damaged project record must not be overwritten.
    templates = {}
    for stage in STAGE_IDS:
        dest = root / "config" / (stage + "_config.json")
        if not new and os.path.lexists(dest):
            if not _file(dest):
                raise ValueError("配置位置被目录或链接占用：" + str(dest))
            continue
        raw = Path(template_path(stage)).read_bytes()
        json.loads(raw)
        templates[dest] = raw
    return root, paths, templates


def initialize(workdir=None, check=False, label_meaning=None, *, new=False):
    root, paths, templates = plan_workspace(workdir, new=new)
    labels = validate_labels(label_meaning) if label_meaning is not None else None
    if check:
        return {"ok": True, "mode": "check", "workdir": str(root),
                "would_create": [str(p.relative_to(root)) if p != root else "."
                                 for p in paths if new or not p.exists()]
                                + [str(p.relative_to(root)) for p in templates],
                "project": {} if new else read_project(root), "proposed_label_meaning": labels,
                "data_files": [] if new else sorted(p.name for p in (root / "data").glob("*") if _file(p)),
                "message": "仅预览，未创建目录或写文件；确认后去掉 --check"}
    created = []
    if not new and (root / "logs").is_dir() and templates and lock_busy(root):
        raise ValueError("任务运行期间不能补写配置，请等待任务结束")
    for path in paths:
        if new or not path.exists():
            # A new project must claim its name exclusively, even after a successful preview.
            path.mkdir(parents=not new, exist_ok=not new)
            created.append(str(path.relative_to(root)) if path != root else ".")
    for path, raw in templates.items():
        try:
            with path.open("xb") as f:  # Never overwrite, even with concurrent initializers.
                f.write(raw)
            created.append(str(path.relative_to(root)))
        except FileExistsError:
            if new or not _file(path):
                raise
    if labels is not None:
        update_project(root, label_meaning=labels)
    statuses = {}
    for stage in STAGE_IDS:
        config = root / "config" / (stage + "_config.json")
        status = {"config": str(config), "state": "not_started"}
        try:
            cfg = json.loads(config.read_text(encoding="utf-8"))
            output = cfg["output_path"]
            result = root / output[RESULT_KEYS[stage]]
            startup = root / output[STARTUP_KEYS[stage]]
            # Do not inspect paths outside the selected workspace.
            if any(root not in p.resolve().parents for p in (result, startup)):
                raise ValueError("结果或启动标记路径位于工作目录之外")
            if result.is_file():
                status.update(state="untracked", result=str(result),
                              modified_at=result.stat().st_mtime)
                try:
                    json.loads(result.read_text(encoding="utf-8"))
                except (ValueError, OSError):
                    status["state"] = "invalid_result"
            elif startup.exists():
                status["state"] = "startup_marker_present"
                status["note"] = "存在启动标记；仅凭标记不能判断进程仍在运行"
        except (ValueError, TypeError, KeyError, OSError) as exc:
            status.update(state="invalid_config", error=str(exc))
        statuses[stage] = status
    verified = stage_statuses(root)
    for stage, status in verified.items():
        if (root / "logs/stages" / (stage + ".json")).exists():
            statuses[stage].update(status)
    task = {}
    if (root / "logs/task.json").exists():
        from run_stage import inspect
        task = inspect(root)["task"]
    return {"ok": True, "workdir": str(root), "created": created,
            "project": read_project(root),
            "data_files": sorted(p.name for p in (root / "data").iterdir() if _file(p)),
            "stages": statuses, "task": task,
            "guidance": {"data": "将主数据命名为 data.csv、data.parquet 或 data.feather，放入 data/",
                         "required_columns": BASE_COLUMNS,
                         "optional": "时间外样本使用 oot_*.csv / parquet / feather；映射表默认放 data/mapping/",
                         "next": "先确认数据与五份配置，再执行数据质量分析；本工具不会启动建模"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="只读列出个人根目录下的项目和建议名称")
    parser.add_argument("-w", "--workdir", help="当前个人根目录下项目的绝对路径")
    parser.add_argument("--new", action="store_true", help="新建项目，拒绝任何同名文件或目录")
    parser.add_argument("--check", action="store_true", help="预览创建位置和缺失文件，不写入")
    parser.add_argument("--label-zero", help="用户已说明的标签 0 含义，与 --label-one 同时提供")
    parser.add_argument("--label-one", help="用户已说明的标签 1 含义，与 --label-zero 同时提供")
    args = parser.parse_args()
    try:
        if args.list:
            if (args.workdir is not None or args.new or args.check
                    or args.label_zero is not None or args.label_one is not None):
                raise ValueError("--list 只能单独使用")
            emit(list_projects())
        labels = None if args.label_zero is None and args.label_one is None else {"0": args.label_zero, "1": args.label_one}
        emit(initialize(resolve_workdir(args.workdir), check=args.check, label_meaning=labels, new=args.new))
    except (OSError, ValueError, TaskError) as exc:
        emit({"ok": False, "error_kind": "workspace_error", "error": str(exc)})


if __name__ == "__main__":
    main()
