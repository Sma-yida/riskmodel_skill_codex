"""仅限制项目自定义代码的文件访问，不创建远程沙箱，也不参与标准五环节。"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from common import SKILL_DIR
from execution_state import TaskError


def provider():
    if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file():
        return "macOS Seatbelt"
    if sys.platform.startswith("linux") and shutil.which("bwrap", path=os.defpath):
        return "Linux bubblewrap"
    return None


def environment(scratch):
    # No inherited tokens, proxy settings, Python paths, user caches or sockets.
    return {"PATH": os.defpath, "HOME": str(scratch), "TMPDIR": str(scratch),
            "XDG_CACHE_HOME": str(scratch), "MPLCONFIGDIR": str(scratch),
            "MPLBACKEND": "Agg", "LC_ALL": "C", "OPENBLAS_NUM_THREADS": "1"}


def command(python, root, scratch, readable, arguments):
    backend = provider()
    if not backend:
        raise TaskError("isolation_unavailable", "当前沙箱无法提供项目文件隔离，自定义脚本仅可预览。")
    python = Path(python).absolute()
    # Grant interpreter/library assets, never an entire environment's parent or home.
    runtime = {python, python.resolve()}
    for prefix in {python.parent.parent, python.resolve().parent.parent}:
        runtime.update(prefix / name for name in ("lib", "lib64", "pyvenv.cfg", "Python", "Resources"))
    runtime.update(Path(p) for p in ("/usr/lib", "/lib", "/lib64"))
    if sys.platform == "darwin":
        runtime.update(Path(p) for p in ("/System/Library", "/usr/share/zoneinfo",
                                        "/private/var/db/timezone", "/dev/urandom", "/dev/null"))
    else:
        runtime.add(Path("/etc/ld.so.cache"))
    runtime = {p for p in runtime if p.exists()}
    for path in runtime:
        resolved = path.resolve()
        for protected in (root, Path(SKILL_DIR).resolve(), Path.home().resolve()):
            if resolved == protected or resolved in protected.parents:
                raise TaskError("isolation_unavailable", "Python 运行库与受保护目录重叠：" + str(path))
    invocation = [str(python), "-I", "-B", "-u"] + arguments
    if sys.platform == "darwin":
        def rule(path):
            kind = "subpath" if path.is_dir() else "literal"
            return "(%s %s)" % (kind, json.dumps(str(path.resolve()), ensure_ascii=False))

        read_rules = " ".join(rule(p) for p in sorted(runtime | set(readable)))
        writable = rule(scratch) if scratch else ""
        ancestors = {parent for p in runtime | set(readable) for parent in (*p.parents, *p.resolve().parents)}
        ancestors.update(runtime)  # lstat/readlink on interpreter aliases before exec
        if scratch:
            ancestors.update(scratch.parents)
        metadata = " ".join("(literal %s)" % json.dumps(str(p), ensure_ascii=False) for p in sorted(ancestors))
        profile = "\n".join([
            "(version 1)", "(deny default)", '(import "dyld-support.sb")',
            "(allow syscall*)", "(allow mach-bootstrap)", "(allow sysctl-read)",
            "(allow file-read-metadata " + metadata + ")", "(allow signal (target self))",
            "(allow file-read* file-map-executable " + read_rules + " " + writable + ")",
            "(allow file-write* " + writable + " (literal \"/dev/null\"))",
            "(allow process-exec " + " ".join(rule(p) for p in sorted(runtime)) + ")",
        ])
        return ["/usr/bin/sandbox-exec", "-p", profile] + invocation
    cmd = [shutil.which("bwrap", path=os.defpath), "--unshare-all", "--die-with-parent",
           "--new-session", "--proc", "/proc", "--dev", "/dev"]
    for path in sorted(runtime | set(readable), key=lambda p: (len(p.parts), str(p))):
        cmd.extend(["--ro-bind", str(path), str(path)])
    if scratch:
        cmd.extend(["--bind", str(scratch), str(scratch), "--chdir", str(scratch)])
    return cmd + ["--"] + invocation


def readiness(python, root, requires, sources):
    """Read-only probe of the actual interpreter, isolation and declared imports."""
    code = """import importlib.util, json, sys
try:
    stream = open(sys.argv[1], "rb")
except (PermissionError, FileNotFoundError):
    pass
else:
    stream.close()
    sys.exit("文件隔离自检失败")
missing = [m for m in json.loads(sys.argv[2]) if importlib.util.find_spec(m) is None]
if missing: sys.exit("缺少依赖：" + ", ".join(missing))
for source in json.load(sys.stdin):
    compile(source, "<项目脚本预览>", "exec", dont_inherit=True)
print("ready")
"""
    try:
        cmd = command(python, root, None, [], ["-c", code, str(Path(__file__).resolve()), json.dumps(requires)])
        result = subprocess.run(cmd, cwd=os.path.sep, env=environment("/nonexistent"), input=json.dumps(sources),
                                capture_output=True, text=True, timeout=15)
        if result.returncode == 0 and result.stdout.strip() == "ready":
            return None
        return "当前 Python 的文件隔离或依赖检查失败：" + (result.stderr.strip() or str(result.returncode))
    except (TaskError, OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)


# Runs inside the SAME sandbox as the user program, before importing its code.
# Guard is a real, controller-owned file omitted from the read and write grants.
BOOTSTRAP = """
import csv, importlib, json, os, runpy, sys
from pathlib import Path
request_path, script, guard = sys.argv[1:]
for mode in ("rb", "r+b"):
    try:
        probe = open(guard, mode)
    except (PermissionError, FileNotFoundError):
        pass
    else:
        probe.close()
        raise RuntimeError("文件隔离自检失败")
request = json.loads(Path(request_path).read_text(encoding="utf-8"))
for module in request["requires"]:
    importlib.import_module(module)
for role, required in request["columns"].items():
    if not required:
        continue
    path = Path(request["inputs"][role])
    ext = path.suffix.lower()
    if ext == ".csv":
        for encoding in ("utf-8-sig", "gbk"):
            try:
                with path.open(encoding=encoding, newline="") as stream:
                    columns = next(csv.reader(stream), [])
                break
            except UnicodeDecodeError:
                if encoding == "gbk":
                    raise
    elif ext == ".parquet":
        import pyarrow.parquet as pq
        columns = pq.read_schema(path).names
    elif ext == ".feather":
        import pyarrow.feather as feather
        columns = feather.read_table(path).column_names
    else:
        raise ValueError("该格式无法验证字段：" + str(path))
    missing = set(required) - set(columns)
    if missing:
        raise ValueError(role + " 缺少字段：" + ", ".join(sorted(missing)))
sys.argv = [script, request_path]
runpy.run_path(script, run_name="__main__")
"""
