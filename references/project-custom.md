# 当前项目的自定义功能

用户问“这个月为什么坏率高”时，先看当前有效报告。说明观察到的渠道、样本量或时间变化，以及哪些解释需要进一步验证。已有报告能回答就直接回答。现有筛选参数能表达的需求走标准步骤。缺列、上游过期或标准步骤报错时，先处理实际阻塞。

## 找到或设计功能

按 [SKILL.md](../SKILL.md) 的命令与路径约定，先用 `python3 -B "$SKILL/scripts/run_stage.py" -w "$WORK" --custom-list` 查看当前项目的功能说明、参数默认值、验证状态和挂接顺序。下文列出的选项均附在该命令的 `-w "$WORK"` 之后，替换 `--custom-list`。

遇到相似需求时，按计算口径、输入输出和验证规则匹配。优先改本次参数。需要升级或合并时，展示旧版与新版的差异和完整新版，确认后用双方代表样例核对。已执行版本保留；挂接升级有独立的确认和记录。只把用户明确要求长期使用的设置保存在本项目。

## 从需求到确认

例如“按渠道画每周坏样本率，少于 50 个样本的周标灰，另给明细表”。先确定日期字段、周的起点、有效标签、分母和缺失记录的处理。方案写清读取哪个文件、输出哪些文件、怎样核对样本总数、坏样本数及图表颜色。完整源码在聊天中展示。确认前在远端命令内用带引号的 here-document 将请求 JSON 原样送入标准输入，避免 shell 展开代码，无需创建项目草稿。

请求包含功能名、版本、不可变的功能定义和本次绑定。下面是可运行接口示例，演示提取样本数；周坏率任务应换成实际审核的逻辑和产物。

```json
{
  "name": "sample-count",
  "version": "v1",
  "spec": {
    "description": "统计 CSV 表头后的记录数",
    "inputs": {"samples": ["label"]},
    "outputs": {"count.json": []},
    "defaults": {},
    "requires": [],
    "validation": "结果为非负整数，与输入记录数相等"
  },
  "source": "import csv, json, sys\nfrom pathlib import Path\njob = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\nwith Path(job['inputs']['samples']).open(encoding='utf-8-sig', newline='') as f:\n    count = sum(1 for row in csv.DictReader(f))\nassert count >= 0\n(Path(job['output_dir']) / 'count.json').write_text(json.dumps({'rows': count}), encoding='utf-8')\n",
  "inputs": {"samples": "data/data.csv"},
  "params": {}
}
```

- `spec.defaults` 声明参数及类型，`params` 填本次覆盖值。`requires` 列第三方库的 Python 导入名。输入按角色绑定项目相对路径。可声明 CSV、Parquet、Feather 必需字段；后两种在隔离环境中用 pyarrow 核对，需声明该依赖。
- `spec.outputs` 列本次生成的文件名。CSV 可声明字段，其他格式使用空列表。脚本从第一个命令行参数读取任务 JSON，按其中的 inputs、params 和 output_dir 工作；业务校验写进源码并让失败产生非零退出码。执行器另核对文件清单、非空普通文件、CSV 字段和 JSON 可读性。
- `--custom - --check` 从标准输入读取请求，返回本次方案、完整源码、输入内容摘要及 executable。将业务逻辑、生效参数、实际路径、专属输出目录及完整源码展示给用户。若 executable 为 false，说明具体缺项，仍可讨论方案。
- 用户明确同意后，把**同一请求**再次送入 `--custom - --approve 本次摘要`。摘要来自预检的 approval，用于对照方案。聊天中的用户确认是授权来源；不得自行把摘要当成用户同意。查询、等待和停止沿用 `--status`、`--wait --seconds 30`、`--stop`。
- 已保存版本复用时只需 name、version、inputs 和本次 params，以及明确授权的 replace。预检仍显示该版本的完整源码。执行时使用与标准环节相同的预置 Python。缺少脚本声明的依赖或无法落实隔离时说明原因。
- 确认后在当前项目保存 `custom/功能名/版本/run.py` 和 `spec.json`，再执行。每次运行有独立编号。核对 `task.custom_results` 的 `script`、`output_dir`、`audit`，返回脚本位置、成功生成的文件及审计记录。结果在 `outputs/custom/运行编号/`，审计在 `logs/custom/运行编号.json`。结合 validation 检查实际结果。失败的版本可作为修订依据，只有成功过的版本能挂接。

## 替换和恢复

默认生成新文件。用户明确授权替换时，用请求中的 `replace` 将一个输出文件名映射到**已存在**的项目业务文件，例如 `{"clean.csv":"data/data.csv"}`。确认时列出旧文件和备份安排。项目配置、脚本版本、日志和历史自定义产物由执行器维护。执行器在临时目录中校验输出，复核目标内容，备份后才替换。处理后查看标准步骤状态，列出因输入变化而过期的结果。

`--custom-restore 运行编号 --check` 显示将恢复的文件。用户确认后使用同一编号和 `--approve 本次摘要`。目标已有第三种内容时应保留现场供用户核对。进程异常退出时，可以从任务状态、备份及逐文件记录判断替换进度，恢复同样需要确认。

## 固定到本项目流程

仅当用户明确要求此项目以后都这样做时，读取现有挂接，再预览修改后的**完整有序列表**。保留其他挂接。用 `--custom-workflow - --check` 预览，用户确认后使用同一列表及 `--approve 本次摘要` 保存到 `custom/workflow.json`。示例：

```json
[{"stage":"data_analysis","when":"after","enabled":true,"request":{"name":"sample-count","version":"v1","inputs":{"samples":"data/data.csv"}}}]
```

when 可选 before 或 after。同一位置按列表顺序执行。enabled 设为 false 可停用，从列表移除可解除挂接。修改功能版本需要再次预览并确认流程变更。保存流程只登记规则。

以后运行标准环节时，`--start data_analysis --check` 展开本次所有步骤。若同时要修改标准参数，给预览加 `--config-changes` 并传入与 make_config 相同的变更 JSON。把完整队列、挂接代码、绑定和替换范围纳入一次确认。按标准流程写入已确认的参数并读回，再以 `--start data_analysis --approve 本次摘要` 启动。本队列里尚待生成的标准产物在预览中标明生产环节，运行时核对其成功记录、内容和字段。任一步失败时在失败处停止，已经生成的报告可单独查看。

## 运行条件

执行器在运行自定义脚本前核对代码语法、声明的依赖和文件隔离能力。隔离不可用时只允许预览，不运行脚本或包含该脚本的队列，不绕过执行器、临时安装软件或放宽权限。

脚本只读取经过校验的指定输入快照、自己的启动文件和必要运行库，仅在本次临时目录写文件。须留足容纳输入快照和输出的临时空间。执行器负责审计、发布和备份。
