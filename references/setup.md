# 项目目录与任务接续

命令与路径遵循 [SKILL.md](../SKILL.md) 的统一约定。用户选择、准备清单和确认范围见[交互指南](first-use.md)。

## 沙箱程序部署与复用

只在首次查询或操作项目、切换沙箱或更换 Skill 版本时执行。由 `opensandbox-sandbox-manager` 负责服务可用性、创建或复用、就绪、上传和续期。所有远端 `exec` 的 `--cwd` 均为平台实际分配的个人根目录。根目录不明时停止，不套用公共挂载点或推算用户名。无需检查解释器、Java、依赖，也不安装软件。

1. 就绪后，原样将下面整个命令交给管理技能的 `exec`。本版程序目录固定为个人根目录下的 `.risk-modeling-r4`。这是专用目录，不得当作项目。命令使用安装包内置的 SHA-256 校验程序和模板。校验过的同版目录可直接复用。
2. 仅当返回 `upload_required` 时，核对安装在 AIWork 的本技能资源 `assets/runtime.zip` 和返回的远端绝对路径 `remote`。由管理技能按其上传规则调用 `upload --sandbox-id "$ID" --local "$LOCAL_SKILL/assets/runtime.zip" --remote "$REMOTE" --mode 600`。确认上传成功后，在同一沙箱和个人根目录再次执行下方原命令。无需上传技能外层 ZIP、重新打包或逐文件检索。宿主只读取技能、传输文件、展示产物和整理本技能交付的 HTML，不在本地运行命令。
3. 仅在最终退出码为 0 且返回 `ready` 时，以 `skill` 的绝对路径作为后续 `SKILL`。本次会话不再逐环节部署。若资源不可读、上传未获准、校验失败或路径冲突，说明缺项并停止。保留原目录和旧版本，由平台提供该版程序或修复权限后再试。不要覆盖、删除或改用其他版本。

下方两个摘要由构建工具写入。开发源码中若仍有双下划线占位符，应使用构建后的安装包。

```bash
python3 -I -B - <<'PY'
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from io import BytesIO
import json

archive = "3286d74c7944caa4ed450d8dd95177544cfa4b6e2d959c1f262b4dc1776d8ce1"
content = "41e740b76bbd4ba4c11c8fdab3e3864c57f087d0cf874d1225ca4ac792953754"
root = Path.cwd()
dest = root / ".risk-modeling-r4"
upload = root / (dest.name + ".zip")
if root == root.parent or len(archive) != 64 or dest.is_symlink() or upload.is_symlink():
    raise SystemExit("请核对个人根目录、程序路径与安装包")
if not dest.exists():
    if not upload.exists():
        print(json.dumps({"ok": True, "state": "upload_required", "remote": str(upload)}, ensure_ascii=False))
        raise SystemExit(0)
    if not upload.is_file() or sha256(raw := upload.read_bytes()).hexdigest() != archive:
        raise SystemExit("运行包校验失败")
    with TemporaryDirectory(dir=root) as tmp, ZipFile(BytesIO(raw)) as z:
        payload = Path(tmp) / "payload"
        z.extractall(payload)
        if not dest.exists():
            payload.rename(dest)
if dest.is_symlink() or not dest.is_dir() or {p.name for p in dest.iterdir()} != {"scripts", "assets"}:
    raise SystemExit("程序路径已被占用或内容不完整")
h = sha256()
for p in sorted(dest.rglob("*"), key=lambda x: x.relative_to(dest).as_posix()):
    if p.is_symlink() or not (p.is_dir() or p.is_file()):
        raise SystemExit("程序目录中存在异常路径")
    if p.is_file():
        h.update(p.relative_to(dest).as_posix().encode() + b"\0" + sha256(p.read_bytes()).digest())
if h.hexdigest() != content:
    raise SystemExit("程序或模板与本版不符")
print(json.dumps({"ok": True, "state": "ready", "skill": str(dest)}, ensure_ascii=False))
PY
```

## 查找项目

```bash
python3 -B "$SKILL/scripts/init_workspace.py" --list
```

仅引用或建模目标不清时查此清单即可，按[首次指引](first-use.md#首次指引)结束。只检查平台确认的个人根目录下的一级子目录。判定项目时使用标准目录和五份环节配置的文件名，不遍历业务数据，不另建项目登记表。项目名称就是文件夹名称，不要求用户填写沙箱、会话或任务编号。查询失败时说明原因，不按空目录处理。

- `projects` 列出结构完整的项目，选定后再查实际进度。空列表只说明暂无完整项目。已要求新建时再补问缺少的名称或数据。用户未选定时提供新建和继续选项，不代选。
- `incomplete` 中的目录只作为待核实项单列。用户点名的项目缺失或结构不全时先说明，不自动新建、修复或切换项目。
- `suggested_name` 是未占用的新项目建议名，例如 `riskmodel_work`、`riskmodel_work_2`。普通文件或目录同名也视为占用。新建遇到冲突时更新建议并请用户明确选择。

## 新建或补齐

每个项目独占一个子目录，不能使用根目录本身、链接、程序目录或与程序目录互相包含的路径。项目名只作为一个目录名传入。名称与路径带有空格或特殊字符时，作为独立参数安全传递。

```bash
# 新建前只读预览
python3 -B "$SKILL/scripts/init_workspace.py" --new --workdir "$WORK" --check

# 仅在确认新建后执行。若目录被另一会话占用，停止并重新核对
python3 -B "$SKILL/scripts/init_workspace.py" --new --workdir "$WORK"
```

用户明确要补齐已有目录（包括只放了 `data/` 的目录）时，先用 `init_workspace.py --workdir "$WORK" --check` 预览缺项，确认后去掉 `--check`。该操作补建缺失的目录与模板，不覆盖已有数据、配置或结果。发现记录或配置损坏时报告具体问题，不恢复成默认值。初始化本身不启动建模。明确要新建并上传时可在一份准备清单中核对两项。

| 项目内路径 | 用途 |
|---|---|
| `data/` | 主数据 `data.csv` / `data.parquet` / `data.feather`，外部数据 `oot_*`，可选映射表 `mapping/` |
| `config/` | 五份环节配置。旧 `project.json` 可保留，不从中选择解释器或读取原机器的目录 |
| `outputs/` | 模型、中间数据和原始报告 |
| `results/` | 各环节的 JSON、Markdown 和 HTML，按本轮任务与环节隔离的交付成品 |
| `logs/` | 任务状态 `task.json`、环节执行记录 `stages/`、日志及运行锁 |
| `custom/` | 按需保存项目自定义脚本和挂接规则，见[项目自定义功能](project-custom.md) |

主数据同名只保留一种格式，清洗时同名外部数据也只保留一种。基础列为 `id/date/label/channel`，标签方向见[数据约定](first-use.md)。已有数据不重复上传。用户要求传输文件时按管理技能规则核对来源和目标，项目端路径限定在本项目内。

## 接续、等待与停止

接续已初始化的项目时，先查询原目录并检查实际文件。目录迁移后，日志可能仍指向旧路径，不直接使用。项目记录损坏时查看 `project_error`，仍可查询状态或按要求停止任务。

```bash
python3 -B "$SKILL/scripts/run_stage.py" -w "$WORK" --status
```

同一项目一次只运行一个任务。进行中不重复启动、不写配置或删除锁。按实际需求选择操作。

| 场景 | 操作 |
|---|---|
| 等待正在运行的任务 | `run_stage.py -w "$WORK" --wait --task-id "$TASK_ID" --after "$AFTER" --seconds 30`，每次最多等待 60 秒，不限定训练总时长 |
| 用户要求停止 | `run_stage.py -w "$WORK" --stop`，随后确认实际状态和锁是否已释放 |
| 计算完成但报告生成失败 | `make_report.py -w "$WORK" --stage 环节名`，核对原任务后按下方规则交付，再按剩余范围预检 |
| 已有报告，解读、传输或产物卡失败 | 按[逐步交付与补发](first-use.md#逐步交付与补发)核对送达情况，只补缺项，禁止重跑 |

用启动返回的 `task_id` 或接续时 `--status` 返回的 `task.launch_token` 作为 `TASK_ID`，与沙箱 ID 区分。首轮从 `AFTER=0` 开始，按顺序处理每条 `ready`，即时生成并交付该环节带解读的 HTML。以 `next_after` 续等至 `busy=false`，处理完最后一批再归档。续期不等报告完成，不把序号当作送达证明。任务不匹配先停下核对。

结合 `task.status` 和 `stages.<环节>.state` 判断当前进度。

| 状态 | 含义与处理 |
|---|---|
| starting / running | 已启动或执行中，继续查询，不要再次启动 |
| succeeded | 计算完成，还需留意 report_error 和具体输出警告 |
| failed / stopped | 执行失败或已停止，当前环节不能作为前置结果 |
| stale | 配置、输入、上游或产物变化，重跑受影响环节 |
| untracked / invalid_result | 历史结果未验证或结果损坏，可查原文件，不跳过验证 |
| interrupted | 执行记录未正常结束且锁已释放，查日志后重跑 |
| unresponsive | 超过 15 秒无执行器心跳但仍持锁，不启动重复任务，不宣称已停止 |
| report_failed | 计算成功，报告生成失败。补报后按原任务标识与上次序号读取新增报告 |
| ready | 报告已修复，`remaining_stages` 列出尚未执行的环节。只处理剩余范围，启动新任务时重新预检并确认 |

## 重跑与结果有效性

标准环节使用固定文件名。重跑会清理该环节的旧 JSON、Markdown、HTML 和标准生成目录的旧产物，保留用户输入及经后台校验的特征统计缓存。要保留旧模型时先选独立项目。

执行器核对配置摘要、相关输入、上游记录和实际产物。训练参数变化影响训练与评估，主数据变化从分析开始失效，外部 OOT 变化从清洗开始失效。输入在执行中变化会判失败，不自动重跑所有下游环节。

核对报告时以当次结果 JSON 中的 `settings` 为准。数据、参数或产物有变化时先查询当前状态，再引用报告。历史或过期结果不能作为当前结果发布。重连后依照[工作区报告管理](first-use.md#工作区报告管理)处理已确认失效的 HTML。
