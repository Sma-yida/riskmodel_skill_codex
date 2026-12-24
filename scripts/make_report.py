"""按环节生成离线报告。已完成任务可用 --analysis - 从标准输入批量补写 AI 解读。"""
import argparse
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from urllib.parse import quote

from common import STAGE_IDS, STAGE_NAMES, emit, resolve_workdir, save_json
from execution_state import (TaskError, file_stamp, mutation_lock, read_record, receipt_path,
                             result_path, stage_statuses, validate_result, within, work_root)
from make_config import iter_params

# Only order fields. Omit absent model branches and retain new backend fields.
SECTIONS = {
    "data_analysis": ("样本整体概述", "特征分析", "违约率分析", "基线模型兼容性检查"),
    "data_clean_split": ("数据清洗概览", "数据切分方式", "数据集分布", "基线模型评估"),
    "feature_select": ("特征筛选概览", "特征详情", "统计分析"),
    "model_train": ("训练状态", "算法信息", "入模特征信息", "特征流转", "模型参数信息", "超参数寻优信息",
                    "模型性能指标", "对比模型列表", "leaderboard", "等频十分箱结果分析", "特征重要性分析",
                    "基线模型指标", "用户指引"),
    "model_eval": ("评估数据集", "模型信息", "模型效果评估", "模型稳定性评估", "分渠道模型效果",
                   "Lift分析结果", "分数分箱统计", "分数转换结果"),
}
CHARTS = {
    ("违约率分析", "按月份"): ("月份", "违约率"),
    ("违约率分析", "按渠道"): ("渠道", "违约率"),
    ("数据集分布", "整体分布"): ("数据集", "样本量"),
    ("特征详情", "IV值TOP10特征"): ("特征名称", "IV值"),
    ("模型性能指标", "数据集指标对比"): ("数据集", "KS值", "KS"),
    ("leaderboard",): ("model", "score_val"),
    ("模型效果评估",): ("数据集", "KS"),
}
AI_TITLE = "AI 分析（仅供参考）"


def scalar(value):
    if value is None:
        return "未提供（null）"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, allow_nan=True)
    return str(value)


def md_text(value):
    text = html.escape(scalar(value), quote=False).replace("\\", "\\\\")
    for char in ("|", "*", "`", "_", "[", "]", "#"):
        text = text.replace(char, "\\" + char)
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br>")


def table_rows(value):
    if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
        keys = list(dict.fromkeys(k for row in value for k in row))
        if keys:
            return keys, [[row[k] if k in row else "未提供" for k in keys] for row in value]
    return None


def markdown(value, depth=2):
    table = table_rows(value)
    if table:
        keys, rows = table
        return "\n".join(["| " + " | ".join(map(md_text, keys)) + " |",
                          "| " + " | ".join("---" for _ in keys) + " |"] +
                         ["| " + " | ".join(map(md_text, row)) + " |" for row in rows]) + "\n"
    if isinstance(value, dict) and value:
        return "\n\n".join(("#" * min(depth, 6) + " " + md_text(k) + "\n\n" + markdown(v, depth + 1))
                            if isinstance(v, (dict, list)) else ("**" + md_text(k) + "：** " + md_text(v))
                            for k, v in value.items())
    if isinstance(value, list) and value:
        return "\n\n".join("- " + md_text(v) if not isinstance(v, (dict, list)) else markdown(v, depth + 1) for v in value)
    return md_text(value) + "\n"


def chart(path, rows):
    """Scale bars only. Print values in their original units and precision."""
    if path not in CHARTS or not 2 <= len(rows) <= 24:
        return ""
    category, *metrics = CHARTS[path]
    key = next((field for field in metrics if all(field in row for row in rows)), None)
    if not key or any(row.get(category) in ("", None) for row in rows):
        return ""
    raw = [scalar(row[key]) for row in rows]
    if len({x.endswith("%") for x in raw}) != 1:
        return ""
    try:
        values = [float(x[:-1] if x.endswith("%") else x) for x in raw]
    except ValueError:
        return ""
    if any(v < 0 or not math.isfinite(v) for v in values) or not max(values):
        return ""
    bars = "".join(
        '<div class="bar"><span>%s</span><i><b style="width:%.4f%%"></b></i><strong>%s</strong></div>'
        % (html.escape(scalar(row[category])), val / max(values) * 100, html.escape(label))
        for row, val, label in zip(rows, values, raw))
    return '<figure><figcaption>各%s的%s</figcaption>%s</figure>' % (category, key, bars)


def html_body(value, depth=2, path=()):
    table = table_rows(value)
    if table:
        keys, rows = table
        return (chart(path, value) + '<div class="table"><table><thead><tr>' +
                ''.join('<th scope="col">' + html.escape(str(k)) + '</th>' for k in keys) +
                '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + html.escape(scalar(v)) + '</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table></div>')
    if isinstance(value, dict) and value:
        level = min(depth, 6)
        return ''.join(('<section><h{n}>{k}</h{n}>{v}</section>'.format(n=level, k=html.escape(str(k)), v=html_body(v, depth + 1, path + (k,))))
                       if isinstance(v, (dict, list)) else ('<p><strong>' + html.escape(str(k)) + '：</strong> ' + html.escape(scalar(v)) + '</p>')
                       for k, v in value.items())
    if isinstance(value, list) and value:
        return '<ul>' + ''.join('<li>' + html_body(v, depth + 1) + '</li>' for v in value) + '</ul>'
    return '<p>' + html.escape(scalar(value)) + '</p>'


def atomic_text(path, content):
    # Keep existing report intact if rendering or writing fails.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent), delete=False) as stream:
        tmp = stream.name
        try:
            stream.write(content)
        except BaseException:
            os.unlink(tmp)
            raise
    try:
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f0f5f6;color:#1c333f;font:15px/1.65 system-ui,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1136px;margin:32px auto;padding:0 24px}header{background:#113c4e;color:white;padding:26px 30px;border-radius:16px}
small{color:#bbebe2;font-size:14px}h1{font-size:clamp(23px,4vw,31px);margin:5px 0 2px}h2{font-size:21px;margin:0 0 15px}
h3{font-size:17px;color:#08645e;margin:20px 0 12px}h4,h5,h6{font-size:15px;margin:16px 0 6px}p{margin:6px 0}
main>section{margin:18px 0;background:white;border:1px solid #dbe6e8;padding:22px 28px;border-radius:14px}
header,h2,h3,p,li,td,summary,span{overflow-wrap:anywhere;white-space:pre-wrap}li p{margin:0}
.note{font-size:14px;color:#486470;margin:12px 0}details{margin:12px 0}summary{color:#075d67;cursor:pointer;font-weight:600}
.table{overflow-x:auto;margin:10px 0;border:1px solid #dbe6e8;border-radius:9px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px 13px;text-align:left;vertical-align:top}
th{background:#e5f1f1;color:#164e55;white-space:nowrap}td{border-top:1px solid #e1e9ed;min-width:6em}
tr:nth-child(even){background:#f7fafb}tr:hover{background:#eff8f7}a{color:#11617c;text-underline-offset:3px}
figure{margin:16px 0;padding:16px;background:#f6fafb;border-radius:10px}figcaption{font-weight:650;margin-bottom:9px}
.bar{display:grid;grid-template-columns:minmax(90px,25%) 1fr minmax(76px,auto);align-items:center;gap:12px;font-size:14px;padding:4px 0}
.bar strong{text-align:right}.bar i,.bar b{display:block;height:10px;background:#e0ecec;border-radius:3px}.bar b{background:#0c837a}
.ai{background:#fffaf0;border:1px solid #ebd8af;color:#644719}.ai h2{font-size:18px}
@media(max-width:660px){main{margin:10px auto;padding:0 10px}header,main>section{padding:16px}figure{padding:10px}.bar{gap:6px}}
@media print{body{background:white;font-size:10pt}main{max-width:none;margin:0;padding:0}header,small{color:#123845}
main>section{padding:10px 0;border:0}.table{overflow:visible}table{table-layout:fixed;font-size:8pt}td,th{padding:3px;min-width:0;white-space:normal;overflow-wrap:anywhere}
thead{display:table-header-group}tr,figure{break-inside:avoid}h2,h3{break-after:avoid}details>*{display:block}}
"""


def settings_tables(stage, settings):
    if not isinstance(settings, dict):
        return "本次结果未记录配置，无法还原执行参数。", "<p>本次结果未记录配置，无法还原执行参数。</p>"
    labels = {spec["path"][1:]: spec["label"] for _, spec in iter_params(stage)}
    fixed = {"id_col": "样本标识列", "date_col": "日期列", "label": "标签列", "channel_col": "渠道列",
             "base_fea": "基础字段", "run_data_quality": "数据质量分析", "run_eval": "模型评估"}
    groups = {"基本设置": []}
    for key, value in settings.items():
        if isinstance(value, dict) and value and (key,) not in labels:
            group = {"model_param": "LightGBM 基础参数", "model_selection_params": "寻优范围",
                     "lr_scorecard_params": "评分卡参数"}.get(key, key)
            groups[group] = [((key, k), v) for k, v in value.items()]
        else:
            groups["基本设置"].append(((key,), value))
    md, body = [], []
    if stage == "model_train":
        hint = "配置包含各算法的预设值。实际算法、复现参数和寻优结果请核对下方训练结果。"
        md.append(hint)
        body.append('<p class="note">' + hint + '</p>')
    for group, fields in groups.items():
        if not fields:
            continue
        rows = [{"参数": labels.get(path, fixed.get(path[-1], "其他设置")), "配置字段": ".".join(path),
                 "执行配置值": scalar(value)} for path, value in fields]
        md.append("### " + md_text(group) + "\n\n" + markdown(rows))
        body.append('<details%s><summary>%s · %d 项</summary>%s</details>' %
                    (" open" if group == "基本设置" else "", html.escape(group), len(rows), html_body(rows)))
    return "\n\n".join(md), "".join(body)


def files(root, stage, record):
    links = [(stage + "." + ext, label) for ext, label in
             (("html", "HTML 报告"), ("md", "Markdown 报告"), ("json", "原始结果 JSON"))]
    artifacts = dict(record.get("artifacts", {}))
    if stage == "model_eval":
        artifacts.update(read_record(receipt_path(root, "model_train")).get("artifacts", {}))
    for name, stamp in artifacts.items():
        p = within(root, name)
        if p.is_file() and file_stamp(p) == stamp:
            links.append(("../" + name, name))
    return [(quote(url, safe="/."), label) for url, label in links]


def render(root, stage, data, record):
    title = data["报告标题"]
    meta = [Path(root).name, "%02d / 05  %s" % (STAGE_IDS.index(stage) + 1, STAGE_NAMES[stage])]
    if record.get("completed_at") is not None:
        dt = datetime.fromtimestamp(record["completed_at"], timezone.utc).astimezone()
        meta.append(dt.isoformat(timespec="seconds"))
    subtitle = "　·　".join(meta)
    config_md, config_html = settings_tables(stage, data.get("settings"))
    md = ["# " + md_text(title), md_text(subtitle), "## 本次执行参数", config_md]
    body = ['<header><small>风控建模</small><h1>%s</h1><small>%s</small></header>'
            % (html.escape(title), html.escape(subtitle)),
            '<section><h2>本次执行参数</h2>' + config_html + '</section>']
    note = "指标沿用本次结果的单位、精度和明细范围。Top N 仅展示后台返回的条目。"
    md.append(note)
    body.append('<p class="note">' + note + '</p>')
    order = ("报告说明",) + SECTIONS[stage] + tuple(data)
    for key in dict.fromkeys(order):
        if key in ("报告标题", "settings") or key not in data:
            continue
        label = "验证集模型排名（leaderboard）" if key == "leaderboard" else key
        md.extend(["## " + md_text(label), markdown(data[key], 3)])
        body.append('<section><h2>%s</h2>%s</section>' %
                    (html.escape(label), html_body(data[key], 3, (key,))))
    analysis = record.get("ai_analysis")
    if analysis:
        md.extend(["## " + AI_TITLE, md_text(analysis)])
        body.append('<section class="ai"><h2>%s</h2><p>%s</p></section>' % (AI_TITLE, html.escape(analysis)))
    links = files(root, stage, record)
    md.extend(["## 结果与明细文件", "\n".join("- [%s](%s)" % (md_text(label), url) for url, label in links)])
    body.append('<section><h2>结果与明细文件</h2><ul>' +
                ''.join('<li><a href="%s">%s</a></li>' % (url, html.escape(label)) for url, label in links) +
                '</ul></section>')
    page = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1"><title>' + html.escape(title) +
            '</title><style>' + STYLE + '</style></head><body><main>' + "".join(body) + '</main></body></html>')
    return {"md": "\n\n".join(md) + "\n", "html": page}


def generate(root, stage, analysis=None, status=None):
    status = status or stage_statuses(root)[stage]
    if status["state"] != "succeeded":
        raise TaskError("result_not_current", "仅可使用有效结果，当前状态为 " + status["state"])
    if analysis is not None and status.get("report_error"):
        raise TaskError("report_not_ready", "先用 --stage 补生成报告，再写入 AI 分析")
    data = validate_result(result_path(root, stage), stage)
    receipt = receipt_path(root, stage)
    record = read_record(receipt)
    if analysis is not None:
        record["ai_analysis"] = analysis
    documents = render(root, stage, data, record)
    paths = {ext: str(within(root, "results/" + stage + "." + ext)) for ext in documents}
    # Preserve the previous edition when enriching an existing report fails.
    backups = {Path(path): Path(path).read_text(encoding="utf-8") for path in paths.values()} if analysis is not None else {}
    written = []
    try:
        for ext, path in paths.items():
            target = Path(path)
            atomic_text(target, documents[ext])
            written.append(target)
        if analysis is not None:
            record.update(reports=paths, report_error=None)
            save_json(receipt, record)
    except (OSError, ValueError):
        for target in written:
            if target in backups:
                atomic_text(target, backups[target])
        raise
    return paths


def supplement(root, items):
    """Run under the same project lock as execution, after the queue releases it."""
    if not isinstance(items, list) or not items or not all(isinstance(i, dict) for i in items):
        raise ValueError("请提供非空的环节分析对象数组")
    stages = [item.get("stage") for item in items]
    if any(s not in STAGE_IDS for s in stages) or len(set(stages)) != len(stages):
        raise ValueError("请指定有效且不重复的环节")
    written, errors = [], []
    statuses = stage_statuses(root)
    for stage, item in zip(stages, items):
        try:
            record = read_record(receipt_path(root, stage))
            if (record.get("workdir") != str(root) or item.get("workdir", str(root)) != str(root)
                    or record.get("stage") != stage or not record.get("result_sha256")
                    or record["result_sha256"] != item.get("result_sha256")
                    or not record.get("completed_ns") or str(record["completed_ns"]) != str(item.get("completed_ns"))
                    or ("launch_token" in item and record.get("launch_token") != item["launch_token"])):
                raise TaskError("analysis_mismatch", "项目、环节或执行记录与当前结果不符，未写入分析")
            analysis = item.get("analysis")
            if not isinstance(analysis, str) or not analysis.strip():
                raise ValueError("分析须为非空纯文本")
            generate(root, stage, analysis, statuses[stage])
            written.append(stage)
        except (TaskError, OSError, ValueError, KeyError) as exc:
            errors.append({"stage": stage, "error_kind": getattr(exc, "kind", "report_failed"), "error": str(exc)})
    return {"ok": not errors, "written": written, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-w", "--workdir")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--stage", choices=STAGE_IDS)
    action.add_argument("--analysis", choices=["-"], help="从标准输入读取已完成环节的 JSON 解读数组")
    args = parser.parse_args()
    try:
        root = work_root(resolve_workdir(args.workdir))
        if args.analysis:
            items = json.load(sys.stdin)
            with mutation_lock(root):
                result = supplement(root, items)
            emit(result)
        with mutation_lock(root):
            reports = generate(root, args.stage)
            record = read_record(receipt_path(root, args.stage))
            record.update(reports=reports, report_error=None)
            save_json(str(receipt_path(root, args.stage)), record)
            task = read_record(within(root, "logs/task.json"))
            if (task.get("status") == "report_failed" and task.get("stage") == args.stage
                    and task.get("launch_token") == record.get("launch_token")):
                remaining = task["stages"][task["stages"].index(args.stage) + 1:]
                if args.stage not in task.setdefault("ready", []):
                    task["ready"].append(args.stage)
                task.update(status="ready" if remaining else "succeeded", remaining_stages=remaining, error=None)
                save_json(str(within(root, "logs/task.json")), task)
        emit({"ok": True, "stage": args.stage, "reports": reports})
    except (TaskError, OSError, ValueError, KeyError) as exc:
        error = {"error_kind": getattr(exc, "kind", "report_failed"), "error": str(exc)}
        emit({"ok": False, **error, "written": [], "errors": [{"stage": args.stage, **error}]})


if __name__ == "__main__":
    main()
