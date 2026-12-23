"""各脚本共用的小工具：环节列表、目录位置、读写 JSON、输出结果、读取数据列名。

命令由沙箱技能在个人建模根目录中发起。
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from platform_process import IS_WINDOWS

# 控制脚本统一用 UTF-8 返回中文路径和 JSON。
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure") and not stream.closed:
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELING_DIR = os.path.join(SKILL_DIR, "scripts", "modeling")
TEMPLATE_DIR = os.path.join(SKILL_DIR, "assets", "config_templates")

# 五个环节，按执行顺序排列：(环节 id, 中文名)
STAGES = [
    ("data_analysis", "数据质量分析"),
    ("data_clean_split", "数据清洗与切分"),
    ("feature_select", "特征筛选"),
    ("model_train", "模型训练"),
    ("model_eval", "模型评估"),
]
STAGE_IDS = [s for s, _ in STAGES]
STAGE_NAMES = dict(STAGES)

# 配置文件里结果 JSON 和启动标记的键名（后台代码按这些键读写）
RESULT_KEYS = {
    "data_analysis": "dq_json_path",
    "data_clean_split": "clean_json_path",
    "feature_select": "feature_json_path",
    "model_train": "model_json_path",
    "model_eval": "eval_json_path",
}
STARTUP_KEYS = {
    "data_analysis": "dq_startup_path",
    "data_clean_split": "clean_startup_path",
    "feature_select": "feature_startup_path",
    "model_train": "model_startup_path",
    "model_eval": "eval_startup_path",
}

DEFAULT_WORKDIR = "riskmodel_work"
WORKDIR_SUBDIRS = ["data", "config", "outputs", "results", "logs"]
BASE_COLUMNS = ["id", "date", "label", "channel"]
DATA_EXTS = [".parquet", ".feather", ".csv"]  # 与后台代码 data_utils.SUPPORTED_FORMATS 的查找顺序一致


def emit(obj, code=None):
    """以 JSON 输出结果并退出；ok 为 False 时退出码为 1。"""
    print(json.dumps(obj, ensure_ascii=False, indent=2))
    if code is None:
        code = 0 if obj.get("ok", True) else 1
    sys.exit(code)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, obj):
    """在同一目录完整写入后替换，避免读到半份配置或任务状态。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
        replace_file(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def replace_file(source, destination):
    """Windows readers/AV can briefly hold a file without delete sharing."""
    for attempt in range(10):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if not IS_WINDOWS or attempt == 9:
                raise
            time.sleep(0.03)


def sandbox_root():
    """The manager sets the remote command cwd to the user's project parent."""
    root = Path.cwd().resolve()
    skill = Path(SKILL_DIR).resolve()
    if root == root.parent or root == skill or skill in root.parents:
        raise ValueError("请在沙箱提供的个人建模根目录中执行")
    return root


def resolve_workdir(arg):
    """Require an explicit, direct child even for read-only calls and previews."""
    if not arg:
        raise ValueError("请用 --workdir 指定已选择的项目绝对路径")
    root = sandbox_root()
    path = Path(arg)
    if (not path.is_absolute() or ".." in path.parts or path.is_symlink()
            or path.parent.resolve() != root or path.resolve().parent != root):
        raise ValueError("项目必须是个人建模根目录下的一级子目录，不能使用链接或上级路径")
    return str(root / path.name)


def config_path(workdir, stage):
    path = os.path.join(workdir, "config", "%s_config.json" % stage)
    if os.path.islink(path):
        raise ValueError("环节配置不能是符号链接：" + path)
    return path


def template_path(stage):
    return os.path.join(TEMPLATE_DIR, "%s_config.json" % stage)


def find_data_file(directory, base):
    """按 parquet > feather > csv 的顺序查找 <directory>/<base>.<ext>，找不到返回 None。"""
    for ext in DATA_EXTS:
        p = os.path.join(directory, base + ext)
        if os.path.exists(p):
            return p
    return None


def list_oot_names(workdir):
    """data/ 下原始 OOT 文件名（不含扩展名），如 oot_main、oot_1。"""
    names = set()
    data_dir = os.path.join(workdir, "data")
    if os.path.isdir(data_dir):
        for fn in os.listdir(data_dir):
            base, ext = os.path.splitext(fn)
            if base.startswith("oot_") and ext in DATA_EXTS:
                names.add(base)
    return sorted(names)


def read_columns(path, workdir=None):
    """CSV 直接读表头，Parquet/Feather 用当前解释器的 pyarrow。"""
    if workdir:
        from execution_state import within
        path = str(within(workdir, path))
    if path.endswith(".csv"):
        for enc in ("utf-8-sig", "gbk"):
            try:
                with open(path, "r", encoding=enc, newline="") as f:
                    return next(csv.reader(f))
            except (UnicodeDecodeError, StopIteration):
                continue
        return None
    python = sys.executable
    code = (
        "import json,sys\n"
        "p=sys.argv[1]\n"
        "if p.endswith('.parquet'):\n"
        "    import pyarrow.parquet as pq; names=pq.read_schema(p).names\n"
        "else:\n"
        "    import pyarrow as pa\n"
        "    try:\n"
        "        names=pa.ipc.open_file(p).schema.names\n"
        "    except Exception:\n"
        "        import pyarrow.feather as pf; names=pf.read_table(p).schema.names\n"
        "print(json.dumps(names))\n"
    )
    try:
        out = subprocess.run([python, "-B", "-c", code, path], capture_output=True, text=True, timeout=120)
        if out.returncode == 0:
            return json.loads(out.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return None
