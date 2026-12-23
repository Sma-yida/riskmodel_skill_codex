"""Start, inspect, wait for or stop modeling stages in the current sandbox."""
import argparse
import importlib.util
import json
import hashlib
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
from execution_state import (ACTIVE, TaskError, acquire, acquire_task, artifact_stamp, input_stamp,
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


def inspect(root):
    task = read_record(task_path(root))
    busy = lock_busy(root)
    if task.get("status") in ACTIVE:
        if not busy:
            task.update(status="interrupted", error="执行进程已退出，请查看日志后重跑")
        elif time.time() - task.get("heartbeat", 0) > 15:
            task.update(status="unresponsive", error="执行器超过 15 秒没有更新，仍有进程持锁；不启动重复任务")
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


def preflight(root, stages, projected=None):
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


def review_task(root, stages, request=None, changes=None, probe=True):
    projected = {}
    if changes is not None:
        from make_config import prepare
        items, errors, _ = prepare(str(root), changes)
        if errors or not set(changes).issubset(stages):
            raise TaskError("invalid_config", "待写配置不属于本次范围或无效：" + str(errors))
        projected = {item["stage"]: item["_config"] for item in items}
    if stages:
        warnings = preflight(root, stages, projected)
    else:
        read_project(root)
        warnings = []
    steps = custom.sequence(root, stages, request)
    plan = {"workdir": str(root), "stages": stages, "steps": steps, "python": sys.executable, "warnings": warnings}
    # Standard stages use the preinstalled interpreter without a sandbox probe.
    extensions = [step for step in steps if isinstance(step, dict)]
    if extensions:
        raw = {s: Path(config_path(str(root), s)).read_bytes() for s in stages}
        configs = {s: projected.get(s) or json.loads(data) for s, data in raw.items()}
        plan["config_stamps"] = {s: hashlib.sha256(data).hexdigest() for s, data in raw.items()}
        plan["stage_inputs"] = {s: input_stamp(root, s) for s in stages}
        plan["isolation"] = custom.provider()
        plan["approval"] = custom.approval(root, [steps, sys.executable, configs, plan["stage_inputs"]])
        modules = {m for step in extensions for m in step["spec"]["requires"]}
        sources = [step["source"] for step in extensions]
        problem = readiness(sys.executable, root, sorted(modules), sources) if probe else None
        plan["executable"] = problem is None
        if problem:
            warnings.append(problem)
    return plan


def start(root, stages, request=None, approved=None):
    # Reject missing consent before a lock file or project version can be created.
    if approved is None and (request is not None or custom.has_hooks(root, stages)):
        raise TaskError("confirmation_required", "请先 --check 展示完整步骤并取得确认")
    if approved is not None:
        preview = review_task(root, stages, request)
        custom.require_approval(preview.get("approval"), approved)
        if not preview["executable"]:
            raise TaskError("custom_unavailable", preview["warnings"][-1])
    lock = acquire(root)
    try:
        plan = review_task(root, stages, request, probe=False)
        if approved is not None or "approval" in plan:
            custom.require_approval(plan.get("approval"), approved)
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
                "configs": plan.get("config_stamps") or {s: sha256(config_path(str(root), s)) for s in stages},
                "inputs": plan.get("stage_inputs") or {s: input_stamp(root, s) for s in stages}}
        if "approval" in plan:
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
                "workdir": str(root), "warnings": warnings, "state_file": str(task_path(root))}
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


def clean_stage(root, stage):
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
            preflight(root, [stage])
            cfg = validate_config_paths(root, stage)
            if sha256(config_path(str(root), stage)) != task["configs"][stage] or input_stamp(root, stage) != task["inputs"][stage]:
                raise TaskError("inputs_changed", "等待执行期间数据或配置发生变化，请重新确认")
            record = {"status": "running", "stage": stage, "started_at": time.time(),
                      "config_sha256": task["configs"][stage], "inputs": input_stamp(root, stage),
                      "upstream": upstream_stamp(root, stage),
                      "log": str(within(root, "logs/" + stage + ".log"))}
            save_json(str(receipt_path(root, stage)), record)
            task.update(stage=stage, log=record["log"])
            write_task(root, task)
            clean_stage(root, stage)
            env = runtime_env(within(root, "logs/matplotlib"))
            # Keep the same project parent for all CLI entry points. backend()
            # switches to the selected project before loading the modeling code.
            run_child([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                       "-w", str(root), "--backend", stage], root.parent, env, custom_step=False)
            try:
                validate_result(result_path(root, stage), stage)
            except (OSError, ValueError) as exc:
                lines = tail(record["log"]).splitlines()
                errors = [line for line in lines if "Error:" in line or "Exception:" in line or "出错:" in line]
                detail = errors[-1] if errors else str(exc)
                raise TaskError("invalid_result", "后台未生成有效结果：" + detail) from exc
            required_artifacts(root, stage, cfg)
            if (sha256(config_path(str(root), stage)) != record["config_sha256"] or
                    input_stamp(root, stage) != record["inputs"] or upstream_stamp(root, stage) != record["upstream"]):
                raise TaskError("inputs_changed", "执行期间数据、配置或上游结果变化，本次结果不可用于后续环节")
            record.update(status="succeeded", completed_at=time.time(), completed_ns=time.time_ns(),
                          result_sha256=sha256(result_path(root, stage)), artifacts=artifact_stamp(root, stage))
            save_json(str(receipt_path(root, stage)), record)
            try:
                from make_report import generate
                reports = generate(root, stage)
                record.update(reports=reports, report_error=None)
                save_json(str(receipt_path(root, stage)), record)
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
    p.add_argument("--check", action="store_true", help="只读预览，不保存、不启动")
    p.add_argument("--approve", metavar="DIGEST", help="用户确认后传回同一预览的摘要")
    p.add_argument("--config-changes", metavar="JSON", help="组合预览时预计由 make_config 写入的变更；支持 -")
    args = p.parse_args()
    custom_action = any(v is not None for v in (args.custom, args.custom_workflow, args.custom_restore))
    if (args.check or args.approve is not None) and not (args.start or custom_action):
        p.error("预检或确认需指定本次任务")
    if args.check and args.approve is not None:
        p.error("请分别预检和确认")
    if args.config_changes is not None and not (args.start and args.check):
        p.error("--config-changes 用于标准环节的组合预览")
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
                plan = review_task(root, stages, request, payload(args.config_changes))
                emit(dict(plan, ok=True, mode="check"))
            emit(start(root, stages, request, args.approve))
        if args.stop:
            current = inspect(root)
            if current["task"].get("status") in ACTIVE | {"unresponsive"} and current["busy"]:
                save_json(str(within(root, "logs/stop.json")), {"started_at": current["task"]["started_at"]})
            elif current["busy"]:
                raise TaskError("stop_unconfirmed", "执行器未响应或其他操作持锁，未向未知进程发送信号；请检查 runner.log")
        if args.wait or args.stop:
            deadline = time.monotonic() + min(60, max(0, args.seconds if args.wait else 5))
            while lock_busy(root) and time.monotonic() < deadline:
                time.sleep(0.25)
        emit(inspect(root))
    except (TaskError, OSError, ValueError, KeyError) as exc:
        emit({"ok": False, "error_kind": getattr(exc, "kind", "execution_error"), "error": str(exc)})


if __name__ == "__main__":
    main()
