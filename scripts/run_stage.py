"""Start, inspect, wait for or stop modeling stages in the current sandbox."""
import argparse
import copy
import importlib.util
import json
import math
import shutil
import threading
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid

from common import (STAGE_IDS, MODELING_DIR, config_path, emit,
                    load_json, resolve_workdir, save_json, sha256)
from execution_state import (ACTIVE, TRIALS_CSV, TaskError, acquire, acquire_task, artifact_stamp, input_stamp,
                             lock_busy, mutation_lock, read_record, receipt_path, required_artifacts,
                             result_path, stage_statuses, tail, upstream_stamp,
                             validate_config_paths, validate_plan, validate_raw_inputs, validate_result,
                             within, work_root)
from platform_process import IS_WINDOWS, spawn_tree, cleanup_windows, runtime_env, enable_windows_dlls
from custom_sandbox import readiness
import project_custom as custom
from project_state import read_project

enable_windows_dlls()


def task_path(root):
    return within(root, "logs/task.json")


def write_task(root, task):
    task["heartbeat"] = time.time()
    save_json(str(task_path(root)), task)


def update_liveness(task, busy):
    """Both status views distinguish a dead owner from a stalled worker."""
    if task.get("status") in ACTIVE:
        if not busy:
            task.update(status="interrupted", error="执行进程已退出，请查看日志后重跑")
        elif time.time() - task.get("heartbeat", 0) > 15:
            task.update(status="unresponsive", error="执行器超过 15 秒没有更新，仍有进程持锁；不启动重复任务")


def inspect(root):
    task = read_record(task_path(root))
    busy = lock_busy(root)
    update_liveness(task, busy)
    if "custom_runs" in task:
        records = []
        for run_id in task["custom_runs"]:
            path = custom.audit_path(root, run_id)
            entry = read_record(path)
            state = entry.get("status")
            if state == "running" and not busy:
                state = "interrupted"
            records.append({"run_id": run_id, "status": state, "audit": str(path),
                            "script": entry.get("script"),
                            "output_dir": entry.get("output_dir"), "backups": entry.get("backups", {})})
        task["custom_results"] = records
        task.pop("steps", None)
    stage = task.get("stage")
    stages = stage_statuses(root)
    if stage and stage in stages and task.get("status") == "unresponsive":
        stages[stage]["state"] = "unresponsive"
    try:
        project, project_error = read_project(root), None
    except (OSError, ValueError) as exc:
        # Broken optional context must not prevent inspecting/stopping a task.
        project, project_error = {}, str(exc)
    log = task.get("log")
    try:
        log_tail = tail(within(root, log), 4000) if isinstance(log, str) and log else ""
    except (TaskError, ValueError, OSError):
        log_tail = ""  # A migrated log path must not read another project.
    return {"ok": True, "workdir": str(root), "busy": busy, "task": task,
            "project": project, "project_error": project_error,
            "stages": stages, "log_tail": log_tail,
            "elapsed_seconds": round((task.get("finished_at") or time.time()) - task.get("started_at", time.time()), 1)}


def preflight(root, stages, projected=None, statuses=None):
    if statuses is None:
        statuses = stage_statuses(root)
    validate_plan(stages, statuses)
    read_project(root)  # Validate optional project metadata, never machine settings.
    validate_raw_inputs(root, stages)
    configs = {s: validate_config_paths(root, s) for s in stages}
    configs.update(projected or {})
    # Reuse exactly the parameter validation used by make_config, without writing.
    from make_config import apply_changes, cross_check, user_values
    from common import template_path
    errors, warnings = [], []
    for s, cfg in configs.items():
        if projected and s in projected:
            continue  # prepare() already checked the explicit inputs and their linkages.
        normalized, bad = apply_changes(cfg, s, user_values(s, cfg))
        errors.extend(bad)
        if not bad:
            # These are stored values, not a new request to change every parameter.
            checks = {}
            if s == "feature_select":
                checks["user_feature_list"] = normalized["settings"]["upload_fea_list"]
            if s == "model_train":
                checks["optimization_targets"] = normalized["settings"]["optimization_targets"]
            bad, warns, _ = cross_check(s, cfg, normalized, checks, load_json(template_path(s)), str(root),
                                        defer_data_range="data_analysis" in stages)
            errors.extend(bad)
            warnings.extend(warns)
    if errors:
        raise TaskError("invalid_config", str(errors))
    if "model_eval" in stages:
        train = configs.get("model_train") or load_json(config_path(str(root), "model_train"))
        eval_cfg = configs["model_eval"]
        algorithm = train["settings"]["model_select"].lower()
        requested = eval_cfg["settings"].get("eval_model_type")
        if requested and requested.lower() != algorithm:
            raise TaskError("model_mismatch", "评估模型必须与本次有效训练结果一致，请先训练所选模型或将 eval_model_type 设为 null")
        if algorithm == "autogluon" and not train["settings"]["save_autogluon_predictor"]:
            raise TaskError("model_not_saved", "AutoGluon 未保存模型，不能继续评估；请先确认开启保存并重新训练")
    return warnings


def training_notes(root, cfg, explicit):
    """Check the selected algorithm's real input, not the previous run's mode."""
    settings = cfg["settings"]
    algorithm = settings["model_select"].lower()
    if algorithm not in ("lightgbm", "lrscorecard"):
        return []
    name = "model_train_spec_" + algorithm + ".json"
    path = within(root, "data/" + name)
    if not path.is_file():
        return []
    spec = load_json(path)
    if not isinstance(spec, dict):
        raise TaskError("invalid_config", name + " 顶层必须为对象")
    features = spec.get("use_features")
    overrides = spec.get("model_params")
    if ((features is not None and not isinstance(features, list)) or
            (overrides is not None and not isinstance(overrides, dict))):
        raise TaskError("invalid_config", name + " 的 use_features 或 model_params 类型不正确")
    notes = []
    if features:
        notes.append(name + " 指定了入模特征，优先于筛选名单")
    if overrides:
        group = "lightgbm_params" if algorithm == "lightgbm" else "lr_scorecard_params"
        keys = sorted(overrides)
        conflict = []
        for key, value in explicit.get(group, {}).items():
            if key not in overrides:
                continue
            # The scorecard merges scale fields separately but replaces adj_rules.
            if key == "score_scale" and isinstance(overrides[key], dict):
                conflict.extend("score_scale." + part for part in value
                                if part in overrides[key] and value[part] != overrides[key][part])
            elif overrides[key] != value:
                conflict.append(key)
        if algorithm == "lightgbm" and settings["RUN_HPO"]:
            conflict.append("run_hpo")
        if conflict:
            raise TaskError("parameter_override", name + " 会覆盖本次要求的 " + "、".join(conflict)
                            + "。请先明确使用复现参数还是调整复现文件")
        notes.append(name + " 覆盖参数 " + "、".join(keys)
                     + ("，跳过寻优" if algorithm == "lightgbm" else ""))
    return notes


def reuse_parameters(root, stage, proposed):
    """Only inherit public inputs from a verified result. Never copy paths or read a failed config."""
    from common import template_path
    from make_config import diff, user_values
    record = read_record(receipt_path(root, stage))
    path = result_path(root, stage)
    if (record.get("status") != "succeeded" or record.get("stage") != stage
            or record.get("workdir") != str(root) or not record.get("launch_token")
            or not path.is_file() or sha256(path) != record.get("result_sha256")):
        raise TaskError("reuse_unavailable", stage + " 无法核实本项目上次成功结果，请明确本次参数或使用默认模板")
    result = validate_result(path, stage)
    user_values(stage, result)  # Require a complete settings section for this version.
    inherited = set()
    changes = proposed[stage]
    if not isinstance(changes, dict):
        raise ValueError(stage + " 参数应为 JSON 对象")
    # Switching away from a branch must not carry its inactive controls forward.
    skip = set()
    if stage == "model_train":
        algorithm = changes.get("model_select", result["settings"]["model_select"])
        if algorithm != "LightGBM" or changes.get("run_hpo") is False:
            skip.update(("run_hpo", "optimization_mode", "optimization_targets", "n_trials", "ks_gap_threshold", "hpo_params"))
        for model, group in (("LightGBM", "lightgbm_params"), ("LrScorecard", "lr_scorecard_params"),
                             ("AutoGluon", "autogluon_params")):
            if model != algorithm:
                skip.add(group)
    for row in diff(stage, load_json(template_path(stage)), result):
        name, value = row["param"], row["to"]
        group, _, sub = name.partition(".")
        if group in skip:
            continue
        if sub:
            fields = changes.setdefault(group, {})
            if not isinstance(fields, dict):
                raise ValueError(group + " 参数应为 JSON 对象")
            if sub in fields:
                if sub == "score_scale" and isinstance(fields[sub], dict):
                    fields[sub] = {**value, **fields[sub]}
                continue
            fields[sub] = value
        elif name in changes:
            continue
        else:
            changes[name] = value
        inherited.add(name)
    # Date range defaults may themselves have been explicitly confirmed in the last run.
    if stage == "data_clean_split" and result["settings"]["method"] == "date_range":
        for key in ("train_split_range", "oot_split_range", "psi_split_range"):
            if changes.get("split_method") == "date_range" and key not in changes:
                changes[key] = result["settings"][key]
                inherited.add(key)
            elif changes.get("split_method") != "date_range" and key in inherited:
                del changes[key]
    return record["launch_token"], inherited


def review_task(root, stages, request=None, changes=None, targets=None, probe=True, reuse=()):
    """Prepare and bind one visible request, shared by preview and locked launch."""
    from make_config import prepare
    if targets is None:
        targets = {}
    confirmation, warnings = [], []
    if stages:
        changes = {} if changes is None else changes
        if not isinstance(changes, dict) or not set(changes).issubset(stages):
            raise TaskError("invalid_config", "变更必须是本次执行范围内的环节参数对象")
        # Include unmentioned stages too, even if every target value is the default.
        if not set(reuse).issubset(stages) or len(set(reuse)) != len(reuse):
            raise TaskError("invalid_config", "沿用范围只能包含本次执行的环节，不能重复")
        proposed = {s: copy.deepcopy(changes.get(s, {})) for s in stages}
        try:
            previous = {s: reuse_parameters(root, s, proposed) for s in reuse}
            items, errors, warnings = prepare(str(root), proposed)
        except (ValueError, OSError) as exc:
            raise TaskError("invalid_config", str(exc)) from exc
        if errors:
            raise TaskError("invalid_config", "；".join(err["error"] for err in errors))
        for item in items:
            stage = item["stage"]
            targets[stage] = item["_config"]
            if stage in previous:
                source, inherited = previous[stage]
                item["reused_task_id"] = source
                item["notes"].insert(0, "按要求沿用本项目本环节上次成功参数，本次明确指定值优先")
                for row in item["parameters"]:
                    if row["param"] in inherited:
                        row["source"] = "上次成功"
            confirmation.append({k: item[k] for k in ("stage", "name", "parameters", "notes", "reused_task_id") if k in item})
        warnings.extend(preflight(root, stages, targets))
        for item in confirmation:
            if item["stage"] == "model_train":
                item["notes"].extend(training_notes(root, targets["model_train"], proposed["model_train"]))
                if within(root, TRIALS_CSV).is_file():
                    item["notes"].append("开始重训会清除上次的完整寻优记录。需要保留时，请先下载 optuna_trials.csv，再确认执行。")
            if item["stage"] == "model_eval" and targets["model_eval"]["settings"]["eval_model_type"] is None:
                train = targets.get("model_train") or validate_config_paths(root, "model_train")
                item["notes"].append("跟随有效训练模型 " + train["settings"]["model_select"])
    else:
        read_project(root)
    steps = custom.sequence(root, stages, request)
    inputs = {s: input_stamp(root, s, targets[s]) for s in stages}
    current = {s: sha256(config_path(str(root), s)) for s in stages}
    upstream = upstream_stamp(root, stages[0]) if stages else {}
    token = custom.approval(root, [steps, sys.executable, inputs, current, upstream,
                                   targets, confirmation, warnings])
    plan = {"workdir": str(root), "stages": stages, "steps": steps, "python": sys.executable,
            "confirmation": confirmation, "warnings": warnings, "approval": token, "executable": True,
            "stage_inputs": inputs}
    extensions = [step for step in steps if isinstance(step, dict)]
    if extensions and probe:
        plan["isolation"] = custom.provider()
        modules = {m for step in extensions for m in step["spec"]["requires"]}
        sources = [step["source"] for step in extensions]
        problem = readiness(sys.executable, root, sorted(modules), sources)
        if problem:
            plan["executable"] = False
            warnings.append(problem)
    return plan


def start(root, stages, request=None, approved=None, changes=None, reuse=()):
    if not approved:
        raise TaskError("confirmation_required", "请先 --check 展示本次需求并取得用户确认")
    # A custom script lacking isolation must fail before creating project files.
    checked_custom = request is not None or custom.has_hooks(root, stages)
    if checked_custom:
        preview = review_task(root, stages, request, changes, reuse=reuse)
        custom.require_approval(preview["approval"], approved)
        if not preview["executable"]:
            raise TaskError("custom_unavailable", preview["warnings"][-1])
    lock = acquire(root)
    try:
        targets = {}
        plan = review_task(root, stages, request, changes, targets, probe=not checked_custom, reuse=reuse)
        custom.require_approval(plan["approval"], approved)
        if not plan["executable"]:
            raise TaskError("custom_unavailable", plan["warnings"][-1])
        if stages:
            from make_config import write_verified
            write_verified(root, targets)
        warnings = plan["warnings"]
        old = read_record(task_path(root))
        if old.get("status") in ACTIVE:
            custom.close_interrupted(root, old)
            old.update(status="interrupted", finished_at=time.time())
            save_json(str(within(root, "logs/previous_task.json")), old)
        task = {"status": "starting", "stages": stages, "stage": None,
                "launch_token": uuid.uuid4().hex,
                "started_at": time.time(), "finished_at": None,
                "warnings": warnings,
                "configs": {s: sha256(config_path(str(root), s)) for s in stages},
                "inputs": plan["stage_inputs"], "ready": []}
        if any(isinstance(step, dict) for step in plan["steps"]):
            steps = []
            for step in plan["steps"]:
                if isinstance(step, dict):
                    custom.save_version(root, step)
                    step = {k: v for k, v in step.items() if k != "source"}
                steps.append(step)
            task.update(steps=steps, approval=approved, custom_runs=[])
        write_task(root, task)
        within(root, "logs/stop.json").unlink(missing_ok=True)
        with within(root, "logs/runner.log").open("w", encoding="utf-8") as log:
            if IS_WINDOWS:
                worker = start_windows_worker(root, task, lock, log)
            else:
                worker = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()),
                                           "-w", str(root), "--worker", str(lock.fileno())],
                                          stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True, pass_fds=(lock.fileno(),), cwd=str(root.parent))
        # Worker owns the inherited lock; closing this duplicate does not unlock it.
        return {"ok": True, "status": "starting", "pid": worker.pid, "stages": stages,
                "workdir": str(root), "task_id": task["launch_token"], "warnings": warnings, "state_file": str(task_path(root))}
    finally:
        lock.close()


def start_windows_worker(root, task, lock, log):
    """Hand over the task lock under a separate launch gate; require readiness."""
    process = None
    try:
        process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()),
                                    "-w", str(root), "--windows-worker", task["launch_token"]],
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=0x00000008 | 0x00000200, cwd=str(root.parent))
        lock.release_task()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and process.poll() is None:
            ready = read_record(within(root, "logs/worker_ready.json"))
            if ready.get("token") == task["launch_token"] and ready.get("pid") == process.pid:
                save_json(str(within(root, "logs/worker_go.json")), {"token": task["launch_token"]})
                return process
            time.sleep(0.05)
        raise TaskError("worker_start_failed", "Windows 执行器未完成启动交接；请查看 runner.log")
    except BaseException:
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=3)
        task.update(status="failed", error_kind="worker_start_failed", finished_at=time.time())
        write_task(root, task)
        raise


def windows_worker_lock(root, token):
    deadline = time.monotonic() + 15
    lock = None
    try:
        while lock is None:
            try:
                lock = acquire_task(root)
            except TaskError as exc:
                if exc.kind != "workspace_busy" or time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        if read_record(task_path(root)).get("launch_token") != token:
            raise TaskError("worker_start_failed", "任务已被替换，拒绝运行旧启动请求")
        save_json(str(within(root, "logs/worker_ready.json")), {"token": token, "pid": os.getpid()})
        while read_record(within(root, "logs/worker_go.json")).get("token") != token:
            if time.monotonic() >= deadline:
                raise TaskError("worker_start_failed", "启动进程未完成交接，没有启动建模")
            time.sleep(0.05)
        return lock
    except BaseException:
        if lock:
            lock.close()
        raise


def clean_stage(root, stage, previous):
    # Only standardized generated directories are owned by the runner. Data is untouched.
    out = within(root, "outputs/" + stage)
    keep = set()
    if stage == "feature_select":
        # Backend validates input hashes and required columns before using these caches.
        keep = {out / "outputs" / n for n in
                ("single_var.csv", "mono_var.csv", "feature_select_cache.json")}
    if out.exists():
        for p in sorted(out.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            within(root, str(p.relative_to(root)))
            if p in keep:
                continue
            if p.is_file():
                p.unlink()
            elif p.is_dir() and not any(p.iterdir()):
                p.rmdir()
    for suffix in ("json", "md", "html"):
        within(root, "results/" + stage + "." + suffix).unlink(missing_ok=True)
    within(root, "logs/" + stage + "_startup.txt").unlink(missing_ok=True)

    # This run replaces only the same stage's last delivery. Never sweep the project
    # or remove unknown files from a delivery folder.
    token = previous.get("launch_token")
    if not (isinstance(token, str) and len(token) == 32 and token.isascii() and token.isalnum()):
        return
    folder = within(root, "results/.delivery/" + token + "/" + stage)
    saved = read_record(within(root, folder / "analysis.json"))
    if (saved.get("stage") != stage or saved.get("workdir") != str(root)
            or saved.get("launch_token") != token or saved.get("result_sha256") != previous.get("result_sha256")):
        return
    names = [stage + ".html", "analysis.json"]
    if saved.get("overview_sha256"):
        names.append("overview.svg")
    for name in names:
        within(root, folder / name).unlink(missing_ok=True)
    for directory in (folder, folder.parent):
        if not any(directory.iterdir()):
            directory.rmdir()


def stop_requested(root, task):
    return read_record(within(root, "logs/stop.json")).get("started_at") == task["started_at"]


def terminate_child(child):
    """Signal this worker's group; refuse a PID that now identifies another process."""
    if IS_WINDOWS:
        try:
            cleanup_windows(child)
        except (OSError, TimeoutError, subprocess.TimeoutExpired) as exc:
            raise TaskError("cleanup_incomplete", "Windows 任务进程树未确认停止：" + str(exc)) from exc
        return
    def verify_identity():
        # An unreaped child PID cannot be reused. Its command can legitimately
        # change during interpreter startup, so comparing ps command text races.
        if child.poll() is None:
            return
        try:
            os.kill(child.pid, 0)
        except ProcessLookupError:
            return
        raise TaskError("process_identity_changed", "已回收的子进程 PID 再次出现，拒绝向可能复用的进程组发送信号")
    try:
        verify_identity()
        os.killpg(child.pid, signal.SIGTERM)
        time.sleep(0.2)
        # macOS may report EPERM, not ESRCH, for an already vanished process group.
        members = subprocess.run(["ps", "-axo", "pid=,pgid=,stat="], capture_output=True, text=True, timeout=5)
        live = [line.split()[0] for line in members.stdout.splitlines()
                if len(line.split()) >= 3 and line.split()[1] == str(child.pid)
                and not line.split()[2].startswith("Z")]
        if members.returncode or live:
            verify_identity()
            os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError as exc:
        members = subprocess.run(["ps", "-axo", "pid=,pgid=,stat="], capture_output=True, text=True, timeout=5)
        live = [line for line in members.stdout.splitlines() if len(line.split()) >= 3
                and line.split()[1] == str(child.pid) and not line.split()[2].startswith("Z")]
        if members.returncode == 0 and not live and child.poll() is not None:
            return
        if child.poll() is None:
            child.kill()
        raise TaskError("cleanup_permission", "系统拒绝清理任务子进程组：" + str(exc))
    finally:
        # A rejected signal must never turn the cleanup path into an endless wait.
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired as exc:
            raise TaskError("cleanup_incomplete", "子进程尚未结束，不能报告停止成功；请查看 runner.log") from exc


def worker(root, fd=None, token=None):
    lock = windows_worker_lock(root, token) if token is not None else os.fdopen(fd, "a+")
    task = read_record(task_path(root))
    task.update(status="running", pid=os.getpid())
    record, stage = None, None
    interrupted = [False]
    def on_signal(signum, frame):
        interrupted[0] = True
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    def check_stop():
        if interrupted[0] or stop_requested(root, task):
            raise TaskError("stopped", "用户停止了任务；当前环节结果不能用于后续环节")

    def run_child(command, cwd, env, custom_step=True):
        check_stop()
        with Path(task["log"]).open("wb") as log:
            kwargs = {} if IS_WINDOWS or custom_step else {"pass_fds": (fd,)}
            proc = spawn_tree(command, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE if custom_step else log, stderr=subprocess.STDOUT, **kwargs)
            # Project code receives a pipe, never a writable file handle to logs or locks.
            reader = None
            try:
                if custom_step:
                    reader = threading.Thread(target=shutil.copyfileobj, args=(proc.stdout, log), daemon=True)
                    reader.start()
                while proc.poll() is None:
                    write_task(root, task)
                    check_stop()
                    time.sleep(0.25)
                code = proc.returncode
            finally:
                terminate_child(proc)
                if reader:
                    reader.join(timeout=5)
                    proc.stdout.close()
        check_stop()
        if code:
            detail = tail(task["log"], 1200)
            raise TaskError("custom_failed" if custom_step else "backend_failed",
                            "执行失败（退出码 %s），请查看日志：%s" % (code, detail))

    def begin_custom(run_id):
        task["custom_runs"].append(run_id)
        task["log"] = str(within(root, "logs/custom/" + run_id + ".log"))
        write_task(root, task)

    try:
        published = {}
        for index, step in enumerate(task.get("steps", task["stages"])):
            if isinstance(step, dict):
                record, stage = None, None
                task["stage"] = "custom/" + step["name"] + "/" + step["version"]
                outcome = custom.execute(root, step, task, run_child, begin_custom, check_stop, published)
                published[index] = outcome.get("published", {})
                # Only explicitly published raw inputs can advance the approved snapshot.
                for s in task["stages"]:
                    for rel, value in outcome.get("published", {}).items():
                        path = within(root, rel)
                        previous = task["inputs"][s].get(str(path))
                        if previous is not None and sha256(path) == value:
                            updated = dict(previous, bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
                            if "sha256" in updated:
                                updated["sha256"] = value
                            task["inputs"][s][str(path)] = updated
                write_task(root, task)
                continue
            stage = step
            record = None
            task.update(stage=stage, log=str(within(root, "logs/" + stage + ".log")))
            write_task(root, task)
            if interrupted[0] or stop_requested(root, task):
                raise TaskError("stopped", "用户停止了任务")
            statuses = stage_statuses(root)
            preflight(root, [stage], statuses=statuses)
            cfg = validate_config_paths(root, stage)
            if sha256(config_path(str(root), stage)) != task["configs"][stage] or input_stamp(root, stage) != task["inputs"][stage]:
                raise TaskError("inputs_changed", "等待执行期间数据或配置发生变化，请重新确认")
            previous = read_record(receipt_path(root, stage))
            record = {"status": "running", "stage": stage, "started_at": time.time(),
                      "workdir": str(root), "launch_token": task["launch_token"],
                      "config_sha256": task["configs"][stage], "inputs": input_stamp(root, stage),
                      "upstream": upstream_stamp(root, stage),
                      "log": str(within(root, "logs/" + stage + ".log"))}
            save_json(str(receipt_path(root, stage)), record)
            # From this point previous downstream results are invalid even if the
            # backend fails. Reuse preflight state during long waits without rescans.
            task["stale_stages"] = [s for s in STAGE_IDS[STAGE_IDS.index(stage) + 1:]
                                    if statuses[s]["state"] in ("succeeded", "stale")]
            task.update(stage=stage, log=record["log"])
            write_task(root, task)
            clean_stage(root, stage, previous)
            env = runtime_env(within(root, "logs/matplotlib"))
            # Keep the same project parent for all CLI entry points. backend()
            # switches to the selected project before loading the modeling code.
            run_child([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                       "-w", str(root), "--backend", stage], root.parent, env, custom_step=False)
            try:
                result = validate_result(result_path(root, stage), stage)
            except (OSError, ValueError) as exc:
                lines = tail(record["log"]).splitlines()
                errors = [line for line in lines if "Error:" in line or "Exception:" in line or "出错:" in line]
                detail = errors[-1] if errors else str(exc)
                raise TaskError("invalid_result", "后台未生成有效结果：" + detail) from exc
            required_artifacts(root, stage, cfg)
            if (sha256(config_path(str(root), stage)) != record["config_sha256"] or
                    input_stamp(root, stage) != record["inputs"] or upstream_stamp(root, stage) != record["upstream"]):
                raise TaskError("inputs_changed", "执行期间数据、配置或上游结果变化，本次结果不可用于后续环节")
            # Persist settings once, before hashing, so regenerating a report never
            # needs to guess the configuration from a later run.
            result.pop("settings", None)
            saved = {"报告标题": result.pop("报告标题"), "settings": cfg["settings"], **result}
            save_json(result_path(root, stage), saved)
            record.update(status="succeeded", completed_at=time.time(), completed_ns=time.time_ns(),
                          result_sha256=sha256(result_path(root, stage)), artifacts=artifact_stamp(root, stage))
            save_json(str(receipt_path(root, stage)), record)
            try:
                from make_report import generate
                reports = generate(root, stage)
                record.update(reports=reports, report_error=None)
                save_json(str(receipt_path(root, stage)), record)
                task["ready"].append(stage)
                write_task(root, task)
            except Exception as exc:
                record["report_error"] = str(exc)
                save_json(str(receipt_path(root, stage)), record)
                task.update(status="report_failed", error=str(exc))
                break
        else:
            task["status"] = "succeeded"
    except BaseException as exc:
        kind = getattr(exc, "kind", "execution_error")
        task.update(status="stopped" if kind == "stopped" else "failed", error_kind=kind, error=str(exc))
        if record and record.get("stage") == stage and record.get("status") == "running":
            record.update(status=task["status"], error_kind=kind, error=str(exc), completed_at=time.time())
            save_json(str(receipt_path(root, stage)), record)
        traceback.print_exc()
    finally:
        task["finished_at"] = time.time()
        write_task(root, task)
        lock.close()


def backend(root, stage):
    os.chdir(root)
    sys.path.insert(0, MODELING_DIR)
    spec = importlib.util.spec_from_file_location("modeling_entry", str(Path(MODELING_DIR) / (stage + ".py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Original CLI discards this return value. The adapter makes it observable.
    return 0 if module.run(config_path(str(root), stage)) is True else 1


def wait_reports(root, task_id, after, deadline):
    """Progress is scoped to a launch, not to existing files in results/."""
    while True:
        busy = lock_busy(root)
        task = read_record(task_path(root))
        if task_id != task.get("launch_token"):
            raise TaskError("task_changed", "当前项目任务已变化，请重新获取状态")
        update_liveness(task, busy)
        completed = task.get("ready", [])
        if after > len(completed):
            raise TaskError("invalid_cursor", "报告序号超过本次任务已生成数量")
        if len(completed) > after or not busy or task.get("status") == "unresponsive" or time.monotonic() >= deadline:
            break
        time.sleep(0.25)
    ready = []
    stale = task.get("stale_stages", [])
    if len(completed) > after or not busy:
        states = stage_statuses(root)
        stale = [s for s, state in states.items() if state["state"] == "stale"]
    if len(completed) > after:
        for stage in completed[after:]:
            record = read_record(receipt_path(root, stage))
            if (record.get("launch_token") != task_id or record.get("workdir") != str(root)
                    or record.get("stage") != stage or states[stage]["state"] != "succeeded"
                    or states[stage].get("report_error")):
                raise TaskError("result_not_current", "报告已变更或无法读取，请核对当前任务")
            start, end = record.get("started_at"), record.get("completed_at")
            elapsed = None
            if all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start, end)) and end >= start:
                elapsed = round(end - start, 3)
            ready.append({"stage": stage, "result_sha256": record["result_sha256"],
                          "completed_at": end, "elapsed_seconds": elapsed,
                          "completed_ns": str(record["completed_ns"]), "json": str(result_path(root, stage)),
                          "markdown": record["reports"]["md"], "html": record["reports"]["html"]})
    return dict(ok=True, task_id=task_id, status=task.get("status"), busy=busy, stage=task.get("stage"),
                stale_stages=stale,
                ready=ready, next_after=len(completed), error=task.get("error"),
                error_kind=task.get("error_kind"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-w", "--workdir")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--start", nargs="+", choices=STAGE_IDS)
    action.add_argument("--custom", metavar="JSON", help="预览或执行项目脚本；用 - 从标准输入读取 JSON")
    action.add_argument("--custom-list", action="store_true", help="查看本项目的脚本版本和流程")
    action.add_argument("--custom-workflow", metavar="JSON", help="预览或保存项目挂接列表；支持 -")
    action.add_argument("--custom-restore", metavar="RUN_ID", help="预览或恢复本次替换的备份")
    action.add_argument("--status", action="store_true")
    action.add_argument("--wait", action="store_true")
    action.add_argument("--stop", action="store_true")
    action.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    action.add_argument("--windows-worker", help=argparse.SUPPRESS)
    action.add_argument("--backend", choices=STAGE_IDS, help=argparse.SUPPRESS)
    p.add_argument("--seconds", type=float, default=30, help="单次等待 0–60 秒，默认 30")
    p.add_argument("--after", type=int, help="等待本轮第 N 份报告之后的新报告，首轮用 0")
    p.add_argument("--task-id", help="--start 返回的 task_id，与 --after 一起使用")
    p.add_argument("--check", action="store_true", help="只读预览，不保存、不启动")
    p.add_argument("--approve", metavar="DIGEST", help="用户确认后传回同一预览的摘要")
    p.add_argument("--reuse", nargs="+", choices=STAGE_IDS, default=(), help="用户明确要求沿用上次成功参数的环节")
    p.add_argument("--config-changes", metavar="JSON", help="从默认模板生成本次执行配置的参数，预检与启动传入相同内容，支持 -")
    args = p.parse_args()
    custom_action = any(v is not None for v in (args.custom, args.custom_workflow, args.custom_restore))
    if (args.check or args.approve is not None) and not (args.start or custom_action):
        p.error("预检或确认需指定本次任务")
    if args.check and args.approve is not None:
        p.error("请分别预检和确认")
    if args.config_changes is not None and not args.start:
        p.error("--config-changes 需和 --start 一起使用")
    if args.reuse and not args.start:
        p.error("--reuse 需和 --start 一起使用")
    if args.after is not None or args.task_id is not None:
        if not (args.wait and args.task_id and args.after is not None and args.after >= 0):
            p.error("增量等待请指定 --wait --task-id ID --after N，N 从 0 开始")
    def payload(text):
        if text is None:
            return None
        value = json.load(sys.stdin) if text == "-" else json.loads(text)
        if value is None:
            raise ValueError("请求不能为空")
        return value
    try:
        root = work_root(resolve_workdir(args.workdir))
        if args.backend:
            sys.exit(backend(root, args.backend))
        if args.worker is not None:
            worker(root, args.worker)
            return
        if args.windows_worker is not None:
            worker(root, token=args.windows_worker)
            return
        if args.custom_list:
            emit(dict(custom.inventory(root), ok=True))
        if custom_action and not args.check and not args.approve:
            raise TaskError("confirmation_required", "请先 --check 预览并确认")
        if args.custom_workflow is not None or args.custom_restore is not None:
            operation = custom.workflow_change if args.custom_workflow is not None else custom.restore
            value = payload(args.custom_workflow) if args.custom_workflow is not None else args.custom_restore
            preview = operation(root, value)
            if args.check:
                emit(dict(preview, ok=True, mode="check"))
            custom.require_approval(preview["approval"], args.approve)
            with mutation_lock(root):
                result = operation(root, value, args.approve)
            emit(dict(result, ok=True))
        if args.start or args.custom is not None:
            stages = args.start or []
            request = payload(args.custom)
            if args.check:
                plan = review_task(root, stages, request, payload(args.config_changes), reuse=args.reuse)
                plan.pop("stage_inputs", None)
                emit(dict(plan, ok=True, mode="check"))
            emit(start(root, stages, request, args.approve, payload(args.config_changes), reuse=args.reuse))
        if args.stop:
            current = inspect(root)
            if current["task"].get("status") in ACTIVE | {"unresponsive"} and current["busy"]:
                save_json(str(within(root, "logs/stop.json")), {"started_at": current["task"]["started_at"]})
            elif current["busy"]:
                raise TaskError("stop_unconfirmed", "执行器未响应或其他操作持锁，未向未知进程发送信号；请检查 runner.log")
        if args.wait or args.stop:
            deadline = time.monotonic() + min(60, max(0, args.seconds if args.wait else 5))
            if args.after is not None:
                emit(wait_reports(root, args.task_id, args.after, deadline))
            while lock_busy(root) and time.monotonic() < deadline:
                time.sleep(0.25)
        emit(inspect(root))
    except (TaskError, OSError, ValueError, KeyError) as exc:
        emit({"ok": False, "error_kind": getattr(exc, "kind", "execution_error"), "error": str(exc)})


if __name__ == "__main__":
    main()
