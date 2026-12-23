# 项目目录与任务接续

命令与路径遵循 [SKILL.md](../SKILL.md) 的统一约定。用户选择、准备清单和确认范围见[交互指南](first-use.md)。

## 查找项目

```bash
python3 -B "$SKILL/scripts/init_workspace.py" --list
```

只检查用户根目录下的一级子目录。判定项目时使用标准目录和五份环节配置的文件名，不遍历业务数据，不另建项目登记表。项目名称就是文件夹名称，不要求用户填写沙箱、会话或任务编号。查询失败时说明原因，不按空目录处理。

- `projects` 列出结构完整的项目，选定后再查实际进度。结果为空时直接询问新项目名。有结果时主动提供新建和继续选项，除非用户已明确意图。
- `incomplete` 中的目录只作为待核实项单列。用户点名的项目缺失或结构不全时先说明，不自动新建、修复或切换项目。
- `suggested_name` 是未占用的新项目建议名，例如 `riskmodel_work`、`riskmodel_work_2`。普通文件或目录同名也视为占用。新建遇到冲突时更新建议并请用户明确选择。

## 新建或补齐

每个项目独占一个子目录，不能使用根目录本身、链接、程序目录或与程序目录互相包含的路径。项目名只作为一个目录名传入。名称与路径带有空格或特殊字符时，作为独立参数安全传递。

```bash
# 新建前只读预览，按需查看拟建项目的默认参数
python3 -B "$SKILL/scripts/init_workspace.py" --new --workdir "$WORK" --check
python3 -B "$SKILL/scripts/make_config.py" -w "$WORK" --show data_analysis

# 仅在确认新建后执行。若目录被另一会话占用，停止并重新核对
python3 -B "$SKILL/scripts/init_workspace.py" --new --workdir "$WORK"
```

用户明确要补齐已有目录（包括只放了 `data/` 的目录）时，先用 `init_workspace.py --workdir "$WORK" --check` 预览缺项，确认后去掉 `--check`。该操作补建缺失的目录与模板，不覆盖已有数据、配置或结果。发现记录或配置损坏时报告具体问题，不恢复成默认值。初始化本身不启动建模。

| 项目内路径 | 用途 |
|---|---|
| `data/` | 主数据 `data.csv` / `data.parquet` / `data.feather`，外部数据 `oot_*`，可选映射表 `mapping/` |
| `config/` | 五份环节配置。旧 `project.json` 可保留，不从中选择解释器或读取原机器的目录 |
| `outputs/` | 模型、中间数据和原始报告 |
| `results/` | 各环节的 JSON、Markdown 和 HTML 报告 |
| `logs/` | 任务状态 `task.json`、环节执行记录 `stages/`、日志及运行锁 |
| `custom/` | 按需保存项目自定义脚本和挂接规则，见[项目自定义功能](project-custom.md) |

主数据同名只保留一种格式，清洗时同名外部数据也只保留一种。基础列为 `id/date/label/channel`，标签方向见[数据约定](first-use.md)。已有数据不重复上传。用户要求传输文件时按管理技能规则核对来源和目标，项目端路径限定在本项目内。

## 接续、等待与停止

接续已初始化的项目时，先查询原目录并检查实际文件。目录迁移后，日志可能仍指向旧路径，不直接使用。项目记录损坏时查看 `project_error`，仍可查询状态或按要求停止任务。

```bash
python3 -B "$SKILL/scripts/run_stage.py" -w "$WORK" --status
```

同一项目一次只运行一个任务。进行中不重复启动、不写配置或删除锁。每次按实际需求选择一条操作：

| 场景 | 操作 |
|---|---|
| 等待正在运行的任务 | `run_stage.py -w "$WORK" --wait --seconds 30`，每次最多等待 60 秒，不限定训练总时长 |
| 用户要求停止 | `run_stage.py -w "$WORK" --stop`，随后确认实际状态和锁是否已释放 |
| 计算完成但报告生成失败 | `make_report.py -w "$WORK" --stage 环节名`，核对报告后接续剩余环节 |

按 `task.status` 和 `stages.<环节>.state` 判断当前进度：

| 状态 | 含义与处理 |
|---|---|
| starting / running | 已启动或执行中，继续查询，不要再次启动 |
| succeeded | 计算完成，还需留意 report_error 和具体输出警告 |
| failed / stopped | 执行失败或已停止，当前环节不能作为前置结果 |
| stale | 配置、输入、上游或产物变化，重跑受影响环节 |
| untracked / invalid_result | 历史结果未验证或结果损坏，可查原文件，不跳过验证 |
| interrupted | 执行记录未正常结束且锁已释放，查日志后重跑 |
| unresponsive | 超过 15 秒无执行器心跳但仍持锁，不启动重复任务，不宣称已停止 |
| report_failed | 计算成功，报告生成失败，补生成报告后接续剩余环节 |
| ready | 报告已修复，remaining_stages 列出原任务尚未执行的环节，按原确认范围接续 |

## 重跑与结果有效性

标准环节使用固定文件名。重跑会清理该环节的旧 JSON、Markdown、HTML 和标准生成目录的旧产物，保留用户输入及经后台校验的特征统计缓存。要保留旧模型时先选独立项目。

执行器核对配置摘要、相关输入、上游记录和实际产物。训练参数变化影响训练与评估，主数据变化从分析开始失效，外部 OOT 变化从清洗开始失效。输入在执行中变化会判失败，不自动重跑所有下游环节。

报告是计算完成时的快照。数据、参数或产物有变化时先查询当前状态，再引用报告。历史或过期结果不能作为当前结果发布。
