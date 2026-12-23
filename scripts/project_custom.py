"""Project-local script versions, reviewed invocations, hooks and execution receipts."""
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tempfile
import time
import uuid

from common import STAGE_IDS, load_json, save_json, sha256
from custom_sandbox import BOOTSTRAP, command, environment, provider
from execution_state import TaskError, read_record, stage_statuses, within


def fail(message):
    raise TaskError("invalid_custom_request", message)


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def fields(value, allowed, required=()):
    if not isinstance(value, dict) or set(value) - set(allowed) or set(required) - set(value):
        fail("请核对字段；允许 %s，必需 %s" % (", ".join(allowed), ", ".join(required)))


def filename(value):
    # One portable component. Exclude Windows devices, drive names and hidden files.
    if (not isinstance(value, str) or not re.fullmatch(r"[\w-][\w. -]{0,119}", value)
            or value.endswith((" ", ".")) or re.match(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)", value, re.I)):
        fail("无效的项目文件名：" + str(value))
    return value


def business_path(root, relative, replace=False):
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        fail("需要项目内相对路径：" + str(relative))
    parts = relative.split("/")
    if any(not p or p in (".", "..") or p.startswith(".") for p in parts):
        fail("不支持该相对路径：" + relative)
    if replace and (parts[0].casefold() in ("custom", "logs", "config") or relative.casefold().startswith("outputs/custom/")):
        fail("脚本版本、运行记录、运行配置及历史自定义产物由控制器维护：" + relative)
    path = within(root, relative)
    if replace and any((parent / "pyvenv.cfg").is_file() or (parent / "conda-meta").is_dir()
                       for parent in path.parents if root in parent.parents):
        fail("项目 Python 环境由环境工具维护：" + relative)
    return path


def business_file(root, relative, replace=False):
    path = business_path(root, relative, replace=replace)
    mode = path.lstat()
    if not stat.S_ISREG(mode.st_mode) or mode.st_nlink != 1:
        fail("必须是项目内独立的普通文件：" + relative)
    return path


def audit_path(root, run_id):
    return within(root, "logs/custom/" + filename(run_id) + ".json")


def read_workflow(root):
    path = within(root, "custom/workflow.json")
    if not path.exists():
        return []
    value = load_json(path)
    if not isinstance(value, list):
        fail("custom/workflow.json 应为有序列表")
    for hook in value:
        fields(hook, ("stage", "when", "enabled", "request", "revision"),
               ("stage", "when", "request", "revision"))
        if hook["stage"] not in STAGE_IDS or hook["when"] not in ("before", "after") or type(hook.get("enabled", True)) != bool:
            fail("项目流程含无效的环节、顺序或启用标识")
    return value


def has_hooks(root, stages):
    return any(hook["stage"] in stages and hook.get("enabled", True) for hook in read_workflow(root))


def version_dir(root, name, version):
    return within(root, "custom/%s/%s" % (filename(name), filename(version)))


def load_version(root, name, version):
    directory = version_dir(root, name, version)
    manifest = load_json(within(root, (directory / "spec.json").relative_to(root)))
    fields(manifest, ("spec", "revision"), ("spec", "revision"))
    spec = manifest["spec"]
    source = within(root, (directory / "run.py").relative_to(root)).read_bytes().decode("utf-8")
    if digest([spec, source]) != manifest["revision"]:
        fail("项目脚本或说明已被编辑，请展示差异并建立新版本：" + str(directory))
    return spec, source


def inventory(root):
    base = within(root, "custom")
    versions = []
    verified = succeeded_versions(root)
    for path in sorted(base.glob("*/*/spec.json")):
        name, version = path.parents[1].name, path.parent.name
        spec, source = load_version(root, name, version)
        versions.append({"name": name, "version": version, "spec": spec, "revision": digest([spec, source]),
                         "verified": (name, version, digest([spec, source])) in verified})
    return {"versions": versions, "workflow": read_workflow(root)}


def check_spec(spec):
    keys = ("description", "inputs", "outputs", "defaults", "requires", "validation")
    fields(spec, keys, keys)
    for key in ("description", "validation"):
        if not isinstance(spec[key], str) or not spec[key].strip():
            fail(key + " 需要具体说明")
    for key in ("inputs", "outputs"):
        if not isinstance(spec[key], dict) or (key == "outputs" and not spec[key]):
            fail(key + " 应为名称到必需字段列表的映射")
        names = set()
        for name, columns in spec[key].items():
            filename(name)
            if name.casefold() in names:
                fail("名称重复：" + name)
            names.add(name.casefold())
            if not isinstance(columns, list) or not all(isinstance(c, str) and c for c in columns):
                fail(name + " 需要字段名称列表")
            if key == "outputs" and columns and not name.lower().endswith(".csv"):
                fail("输出字段校验用于 CSV，其他格式请在脚本中校验并填写 validation")
    if not isinstance(spec["defaults"], dict):
        fail("defaults 应为参数默认值对象")
    requires = spec["requires"]
    if not isinstance(requires, list) or not all(isinstance(x, str) and x.isidentifier() for x in requires):
        fail("requires 应列出需要导入的模块名")


def csv_columns(path, columns):
    for encoding in ("utf-8-sig", "gbk"):
        try:
            with path.open(encoding=encoding, newline="") as stream:
                header = next(csv.reader(stream), [])
            missing = set(columns) - set(header)
            if missing:
                fail("%s 缺少字段：%s" % (path.name, ", ".join(sorted(missing))))
            return
        except UnicodeDecodeError:
            if encoding == "gbk":
                raise


def stage_owner(relative):
    path = PurePosixPath(relative)
    if path.parts[0] == "results" and len(path.parts) == 2 and path.stem in STAGE_IDS:
        return path.stem
    if path.parts[0] == "outputs" and len(path.parts) > 2:
        if path.parts[1] == "baseline_model":
            return "data_clean_split"
        if path.parts[1] in STAGE_IDS:
            return path.parts[1]
    return None


def input_state(root, relative, columns, scheduled=(), ancestry=()):
    business_path(root, relative)
    owner = stage_owner(relative.casefold())
    if owner and owner in scheduled:
        return {"from_stage": owner}
    path = business_file(root, relative)
    if owner and stage_statuses(root)[owner]["state"] != "succeeded":
        fail("上游结果尚未成功或已过期：" + relative)
    if columns:
        if path.suffix.lower() == ".csv":
            csv_columns(path, columns)
        elif path.suffix.lower() not in (".parquet", ".feather"):
            fail("无法核对此格式的必需字段：" + relative)
    value = sha256(path)
    parts = PurePosixPath(relative).parts
    if tuple(p.casefold() for p in parts[:2]) == ("outputs", "custom"):
        if len(parts) != 4 or relative in ancestry:
            fail("自定义产物路径或来源无效：" + relative)
        record = read_record(audit_path(root, parts[2]))
        if record.get("status") != "succeeded" or record.get("outputs", {}).get(parts[3]) != value:
            fail("自定义产物与成功运行记录不一致：" + relative)
        for origin, stamp in record["inputs"].items():
            # A reviewed in-place replacement legitimately advances its own input.
            expected = record.get("published", {}).get(origin, stamp)
            if input_state(root, origin, [], ancestry=ancestry + (relative,)) != expected:
                fail("自定义产物的上游输入已变化：" + origin)
    return value


def review(root, request, scheduled=(), writers=None):
    writers = writers or {}
    fields(request, ("name", "version", "spec", "source", "inputs", "params", "replace"),
           ("name", "version", "inputs"))
    name, version = request["name"], request["version"]
    directory = version_dir(root, name, version)
    if "source" in request or "spec" in request:
        spec, source = request.get("spec"), request.get("source")
        if not isinstance(source, str) or not source.strip():
            fail("新增版本需要完整 Python 源码")
        if directory.exists() and load_version(root, name, version) != (spec, source):
            fail("该版本已有其他内容，请使用新版本号并展示差异")
    else:
        spec, source = load_version(root, name, version)
    check_spec(spec)
    bindings = request["inputs"]
    fields(bindings, spec["inputs"], spec["inputs"])
    overrides = request.get("params", {})
    fields(overrides, spec["defaults"])
    params = dict(spec["defaults"], **overrides)
    for key, default in spec["defaults"].items():
        if default is not None and type(default) is not type(params[key]):
            fail("参数类型与默认值不同：" + key)
    stamps = {}
    for role, relative in bindings.items():
        if not isinstance(relative, str):
            fail("输入绑定应为项目内文件路径")
        stamps[relative] = writers.get(relative) or input_state(root, relative, spec["inputs"][role], scheduled)
    replacements = request.get("replace", {})
    fields(replacements, spec["outputs"])
    targets = {}
    for relative in replacements.values():
        business_path(root, relative, replace=True)
        if relative.casefold() in {other.casefold() for other in targets}:
            fail("多个输出不能替换同一个文件")
        owner = stage_owner(relative.casefold())
        if relative in writers:
            targets[relative] = writers[relative]
        elif owner and owner in scheduled:
            targets[relative] = {"from_stage": owner}
        else:
            targets[relative] = sha256(business_file(root, relative, replace=True))
    return {"name": name, "version": version, "spec": spec, "source": source,
            "revision": digest([spec, source]), "inputs": bindings, "params": params,
            "replace": replacements, "input_state": stamps, "target_state": targets}


def save_version(root, action):
    target = version_dir(root, action["name"], action["version"])
    if target.exists():
        if load_version(root, action["name"], action["version"]) != (action["spec"], action["source"]):
            fail("已保存版本发生变化")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(target.parent)) as temp:
        staged = Path(temp) / "version"
        staged.mkdir()
        (staged / "run.py").write_bytes(action["source"].encode("utf-8"))
        save_json(staged / "spec.json", {"spec": action["spec"], "revision": action["revision"]})
        staged.rename(target)


def succeeded_versions(root):
    verified = set()
    for path in within(root, "logs/custom").glob("*.json"):
        record = read_record(within(root, path.relative_to(root)))
        if record.get("operation") == "run" and record.get("status") == "succeeded":
            verified.add((record["name"], record["version"], record["revision"]))
    return verified


def check_hook(root, hook, registering=False):
    fields(hook, ("stage", "when", "enabled", "request", "revision"), ("stage", "when", "request"))
    if hook["stage"] not in STAGE_IDS or hook["when"] not in ("before", "after"):
        fail("挂接位置需要标准环节名及 before/after")
    if type(hook.get("enabled", True)) != bool:
        fail("enabled 应为布尔值")
    request = hook["request"]
    fields(request, ("name", "version", "inputs", "params", "replace"), ("name", "version", "inputs"))
    spec, source = load_version(root, request["name"], request["version"])
    revision = digest([spec, source])
    if not registering and hook.get("revision") != revision:
        fail("挂接的脚本版本已变化，需要重新审阅：" + request["name"])
    if (request["name"], request["version"], revision) not in succeeded_versions(root):
        fail("只有实际成功过的版本才能固定到流程：" + request["name"])
    return dict(hook, revision=revision, enabled=hook.get("enabled", True))


def sequence(root, stages, standalone=None):
    if standalone is not None:
        return [review(root, standalone)]
    hooks = read_workflow(root)
    ordered, completed, writers = [], [], {}
    for stage in stages:
        for when in ("before", "after"):
            if when == "after":
                ordered.append(stage)
                completed.append(stage)
                writers = {rel: writer for rel, writer in writers.items() if stage_owner(rel.casefold()) != stage}
            for hook in hooks:
                if not isinstance(hook, dict):
                    fail("项目流程步骤损坏")
                if hook.get("stage") == stage and hook.get("enabled", True) and hook.get("when") == when:
                    check_hook(root, hook)
                    step = review(root, hook["request"], completed, writers)
                    for target in step["replace"].values():
                        writers[target] = {"from_custom_step": len(ordered)}
                    ordered.append(step)
    return ordered


def approval(root, payload):
    # A completed/started task consumes a preview, including for identical inputs.
    previous = read_record(within(root, "logs/task.json")).get("launch_token")
    return digest([str(root), previous, payload])


def require_approval(expected, received):
    if not received or received != expected:
        raise TaskError("confirmation_required", "需要用户确认本次完整预览；方案、输入或项目状态变化时请重新预检")


def workflow_change(root, hooks, approved=None):
    if not isinstance(hooks, list):
        fail("流程应为有序挂接列表")
    updated = []
    previous = read_workflow(root)
    for hook in hooks:
        if isinstance(hook, dict) and hook.get("enabled") is False:
            prior = next((h for h in previous if all(h.get(k) == hook.get(k) for k in ("stage", "when", "request"))), None)
            if prior:
                updated.append(dict(prior, enabled=False))
                continue
        item = check_hook(root, hook, registering=True)
        upstream = [item["stage"]] if item["when"] == "after" else []
        review(root, item["request"], upstream)
        updated.append(item)
    token = approval(root, ["workflow", previous, updated])
    if approved is None:
        return {"before": previous, "after": updated, "approval": token}
    require_approval(token, approved)
    path = audit_path(root, uuid.uuid4().hex)
    record = {"operation": "workflow", "status": "running", "before": previous, "after": updated,
              "approval": token, "started_at": time.time()}
    save_json(path, record)
    try:
        save_json(within(root, "custom/workflow.json"), updated)
        record["status"] = "succeeded"
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        record["finished_at"] = time.time()
        save_json(path, record)
    return {"workflow": updated, "audit": str(path)}


def atomic_copy(source, target):
    with tempfile.NamedTemporaryFile(dir=str(target.parent), delete=False) as stream:
        temp = Path(stream.name)
    try:
        shutil.copy2(source, temp)
        # Legacy stages track non-JSON files by size and mtime. Guarantee that
        # even a same-size replacement with a preserved timestamp invalidates them.
        old_time = target.stat().st_mtime_ns
        if temp.stat().st_mtime_ns == old_time:
            os.utime(temp, ns=(temp.stat().st_atime_ns, old_time + 1_000_000_000))
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def publish(root, action, output, record, receipt, check_stop):
    checked = {}
    for name, columns in action["spec"]["outputs"].items():
        path = output / name
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_size:
            fail("输出须为非空普通文件：" + name)
        if columns:
            csv_columns(path, columns)
        if path.suffix.lower() == ".json":
            load_json(path)
        checked[name] = sha256(path)
    if set(p.name for p in output.iterdir()) != set(checked):
        fail("实际输出文件与确认清单不同")
    destination = within(root, "outputs/custom/" + record["run_id"])
    backups = {}
    for target, stamp in action["target_state"].items():
        path = business_file(root, target, replace=True)
        if sha256(path) != stamp:
            fail("待替换文件自确认后发生变化：" + target)
        backup = within(root, "logs/custom/backups/%s/%s" % (record["run_id"], target))
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)
        if sha256(backup) != stamp:
            fail("备份校验失败：" + target)
        backups[target] = str(backup.relative_to(root))
    record.update(outputs=checked, backups=backups, published={})
    save_json(receipt, record)
    check_stop()
    output.rename(destination)
    try:
        for name, target in action["replace"].items():
            check_stop()
            path = business_file(root, target, replace=True)
            if sha256(path) != action["target_state"][target]:
                fail("替换前原文件已变化：" + target)
            atomic_copy(destination / name, path)
            record["published"][target] = checked[name]
            save_json(receipt, record)
    except BaseException:
        for target, expected in list(record["published"].items()):
            path = business_file(root, target, replace=True)
            if sha256(path) == expected:
                atomic_copy(within(root, backups[target]), path)
                del record["published"][target]
        raise
    return destination


def execute(root, action, task, run_child, on_begin, check_stop, published):
    # Resolve a declared producer against its actual committed output, never
    # against an arbitrary file found later at the same pathname.
    def resolve(stamps):
        resolved = {}
        for relative, stamp in stamps.items():
            if isinstance(stamp, dict) and "from_custom_step" in stamp:
                stamp = published[stamp["from_custom_step"]][relative]
            resolved[relative] = stamp
        return resolved

    action = dict(action, input_state=resolve(action["input_state"]), target_state=resolve(action["target_state"]))
    run_id = uuid.uuid4().hex
    receipt = audit_path(root, run_id)
    record = {k: action[k] for k in ("name", "version", "revision", "params", "replace", "target_state")}
    record.update(operation="run", status="running", run_id=run_id, started_at=time.time(),
                  script=str(version_dir(root, action["name"], action["version"]) / "run.py"),
                  approval=task["approval"], bindings=action["inputs"], inputs=action["input_state"],
                  validation=action["spec"]["validation"], expected_outputs=action["spec"]["outputs"],
                  python=sys.executable, isolation=provider(), task=task["launch_token"])
    save_json(receipt, record)
    try:
        on_begin(run_id)
        for relative, stamp in action["target_state"].items():
            if isinstance(stamp, dict):
                action["target_state"][relative] = input_state(root, relative, [])
        record["target_state"] = action["target_state"]
        spec, source = load_version(root, action["name"], action["version"])
        if digest([spec, source]) != action["revision"]:
            fail("脚本版本在确认后发生变化，请重新预览")
        inputs = {}
        for role, relative in action["inputs"].items():
            current = input_state(root, relative, action["spec"]["inputs"][role])
            old = action["input_state"][relative]
            if isinstance(old, str) and current != old:
                fail("确认后输入已变化：" + relative)
            inputs[relative] = current
        record["inputs"] = inputs
        save_json(receipt, record)
        base = within(root, "outputs/custom")
        base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".work-", dir=str(base)) as temporary:
            work = Path(temporary)
            scratch = work / "scratch"
            output = scratch / "out"
            output.mkdir(parents=True)
            # The working copy is immutable to the generated code. Compare exact bytes.
            script = work / "run.py"
            script.write_bytes(source.encode("utf-8"))
            request = work / "request.json"
            # Freeze only the approved input bytes. Neither edits in another app
            # nor a link swap can expose a different business file to the script.
            frozen = {}
            for index, (relative, expected) in enumerate(inputs.items()):
                original = business_file(root, relative)
                snapshot = work / ("input-%d%s" % (index, original.suffix))
                shutil.copyfile(original, snapshot)
                if sha256(snapshot) != expected:
                    fail("生成输入快照时文件已变化：" + relative)
                frozen[relative] = str(snapshot)
            paths = {role: frozen[rel] for role, rel in action["inputs"].items()}
            save_json(request, {"inputs": paths, "params": action["params"], "output_dir": str(output),
                                "columns": action["spec"]["inputs"], "requires": action["spec"]["requires"]})
            guard = work / "private"
            guard.write_bytes(b"isolation check")
            args = ["-c", BOOTSTRAP, str(request), str(script), str(guard)]
            cmd = command(record["python"], root, scratch, [request, script] + list(map(Path, paths.values())), args)
            run_child(cmd, scratch, environment(scratch))
            if not output.is_dir() or output.is_symlink() or scratch.is_symlink():
                fail("输出目录已被替换")
            for relative, stamp in inputs.items():
                if input_state(root, relative, []) != stamp:
                    fail("运行期间输入发生变化：" + relative)
            if load_version(root, action["name"], action["version"]) != (spec, source):
                fail("运行期间脚本版本发生变化")
            record["output_dir"] = str(publish(root, action, output, record, receipt, check_stop))
        record["status"] = "succeeded"
    except BaseException as exc:
        record.update(status="stopped" if getattr(exc, "kind", "") == "stopped" else "failed", error=str(exc))
        raise
    finally:
        record["finished_at"] = time.time()
        save_json(receipt, record)
    return record


def restore(root, run_id, approved=None):
    """Restore backups only while the target still matches the published result."""
    source = read_record(audit_path(root, run_id))
    backups = source.get("backups", {})
    if not backups or source.get("operation") != "run":
        fail("该运行没有已记录的备份")
    files = {}
    for output, target in source["replace"].items():
        original = source["target_state"][target]
        current = sha256(business_file(root, target, replace=True))
        backup = within(root, backups[target])
        if sha256(backup) != original:
            fail("备份与原始内容不一致：" + target)
        if current == original:
            continue
        if current != source["outputs"][output]:
            fail("替换后文件又有修改，不能自动回退：" + target)
        files[target] = {"current": current, "original": original, "backup": backups[target]}
    token = approval(root, ["restore", run_id, files])
    if approved is None:
        return {"restore": files, "approval": token}
    require_approval(token, approved)
    receipt = audit_path(root, uuid.uuid4().hex)
    record = {"operation": "restore", "run": run_id, "approval": token, "files": files,
              "started_at": time.time(), "restored": [], "status": "running"}
    save_json(receipt, record)
    try:
        for target, details in files.items():
            path = business_file(root, target, replace=True)
            if sha256(path) != details["current"]:
                fail("恢复前文件发生变化：" + target)
            atomic_copy(within(root, details["backup"]), path)
            record["restored"].append(target)
            save_json(receipt, record)
        record["status"] = "succeeded"
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        record["finished_at"] = time.time()
        save_json(receipt, record)
    return {"restored": record["restored"], "audit": str(receipt)}


def close_interrupted(root, previous):
    """Called under the project lock before superseding a crashed task."""
    for run_id in previous.get("custom_runs", []):
        path = audit_path(root, run_id)
        record = read_record(path)
        if record.get("status") != "running":
            continue
        for target in record.get("backups", {}):
            if sha256(business_file(root, target, replace=True)) != record["target_state"][target]:
                raise TaskError("recovery_required", "上次替换中断，请先预览 --custom-restore " + run_id)
        record.update(status="interrupted", finished_at=time.time(), error="运行进程已退出，未确认成功")
        save_json(path, record)
