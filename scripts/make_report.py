"""按环节生成离线报告。已完成任务可用 --analysis - 从标准输入批量补写 AI 解读。"""
import argparse
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.parse import quote

from common import STAGE_IDS, STAGE_NAMES, emit, resolve_workdir, save_json
from execution_state import (TaskError, file_stamp, mutation_lock, read_record, receipt_path,
                             result_path, stage_statuses, validate_result, within, work_root)
from make_config import iter_params
from report_charts import chart, importance_panel, numeric

# Only order fields. Omit absent model branches and retain new backend fields.
SECTIONS = {
    "data_analysis": ("样本整体概述", "特征分析", "违约率分析", "基线模型兼容性检查"),
    "data_clean_split": ("数据清洗概览", "数据切分方式", "数据集分布", "基线模型评估"),
    "feature_select": ("特征筛选概览", "特征详情", "统计分析"),
    "model_train": ("训练状态", "算法信息", "入模特征信息", "特征流转", "模型参数信息", "超参数寻优信息",
                    "模型性能指标", "对比模型列表", "leaderboard", "等频十分箱结果分析", "特征重要性分析",
                    "基线模型指标", "用户指引"),
    "model_eval": ("评估数据集", "模型信息", "模型效果评估", "模型稳定性评估", "分渠道模型效果",
                   "分数转换结果", "分数分箱统计", "分箱排序", "分箱说明"),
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


def cell(value):
    return html.escape(scalar(value))


def html_table(keys, rows, ranking=False, links=None):
    out = ['<div class="table"><table><thead><tr>']
    out.extend('<th scope="col">' + cell(k) + '</th>' for k in keys)
    out.append('</tr></thead><tbody>')
    previous = None
    for i, row in enumerate(rows):
        out.append('<tr>')
        for j, (key, value) in enumerate(zip(keys, row)):
            attr, text = "", cell(value)
            if links and j == 0:
                text = '<a href="%s">%s</a>' % (links[i], text)
            if ranking:
                number = numeric(value)
                if value is None:
                    text = "—"
                if key == "累计 Lift" and number is not None:
                    alpha = min(abs(number - 1) * .13, .29)
                    color = "194,73,42" if number > 1 else "7,130,116"
                    attr = f' style="background:rgba({color},{alpha:.3f});font-weight:650"'
                if key == "坏率":
                    if previous is not None and number is not None and number > previous:
                        text = '<strong class="rise" title="高于上一箱">' + text + ' ↑</strong>'
                    previous = number
            out.append('<td' + attr + '>' + text + '</td>')
        out.append('</tr>')
    out.append('</tbody></table></div>')
    return "".join(out)


def html_body(value, depth=2, path=()):
    table = table_rows(value)
    if table:
        figure = chart(path, value)
        return figure + html_table(*table)
    if isinstance(value, dict) and value:
        parts = []
        level = min(depth, 6)
        for k, v in value.items():
            if k == "特征重要性TOP15":
                parts.append(importance_panel(value))
                if not v:
                    continue
            if k == "单变量分箱" and not v:
                continue
            if k in ("筛选后特征列表", "入模特征列表", "类别特征列表", "单变量分箱", "模型参数", "寻优参数", "模型关键参数"):
                parts.append('<details><summary>%s</summary>%s</details>' %
                             (cell(k), html_body(v, depth + 1, path + (k,))))
            elif isinstance(v, dict) or (isinstance(v, list) and any(isinstance(x, (list, dict)) for x in v)):
                parts.append('<section><h{n}>{k}</h{n}>{v}</section>'.format(
                    n=level, k=cell(k), v=html_body(v, depth + 1, path + (k,))))
            else:
                parts.append('<div class="fact"><span>' + cell(k) + '</span><b>' +
                             ("、".join(map(cell, v)) if isinstance(v, list) and v else cell(v)) + '</b></div>')
        return "".join(parts)
    if isinstance(value, list) and value:
        return '<p>' + "、".join(map(cell, value)) + '</p>'
    return '<p>' + cell(value) + '</p>'


RANK_NOTE = ("各集独立按风险从高到低分箱。同一行比较风险排名，分数边界可能不同。"
             "累计 Lift = 截至本箱的累计坏率 ÷ 本集整体坏率。")


def ranking_views(datasets):
    """只按一致的实际箱号横向对照。独立数据集分组，避免宽对话表格。"""
    md = [RANK_NOTE]
    parts = ['<p class="note">' + RANK_NOTE + ' ↑ 表示坏率高于上一箱。破折号表示无法计算。</p><div class="ranks">']
    groups = {}
    for dataset, rows in datasets.items():
        if not rows:
            md.append(md_text(dataset) + " 无可用分箱。")
            parts.append('<p>' + cell(dataset) + ' 无可用分箱。</p>')
            continue
        groups.setdefault(tuple(row["分箱"] for row in rows), []).append(dataset)
        cols = ("分箱", "样本数", "好样本数", "坏样本数", "坏率", "累计Lift")
        table = html_table(("箱", "样本数", "好样本", "坏样本", "坏率", "累计 Lift"),
                           [[row.get(key) for key in cols] for row in rows], ranking=True)
        parts.append('<div><h3>' + cell(dataset) + '</h3>' + table + '</div>')
    if len(groups) > 1:
        md.append("实际分箱不同，按箱号分别对照。")
    for bins, names in groups.items():
        for offset in range(0, len(names), 3):
            merged = []
            for i, rank in enumerate(bins):
                item = {"分箱": rank}
                for name in names[offset:offset + 3]:
                    row = datasets[name][i]
                    for key, label in (("坏率", "坏率"), ("累计Lift", "累计 Lift")):
                        item[name + " " + label] = row[key] if row.get(key) is not None else "—"
                merged.append(item)
            md.append(markdown(merged))
    parts.append('</div>')
    return "\n\n".join(md), "".join(parts)


def display_data(data):
    # The historical lift uses a different denominator. Keep it in the original JSON only.
    filtered = {}
    for k, v in data.items():
        if k == "渠道分箱排序":
            continue
        if k == "Lift分析结果":
            if "分箱排序" not in data and isinstance(v, dict) and v.get("分箱明细"):
                filtered["主评估集历史分箱明细"] = [
                    {a: b for a, b in row.items() if "lift" not in a.lower()} for row in v["分箱明细"]]
            continue
        if k == "等频十分箱结果分析" and isinstance(v, dict):
            v = {key: val for key, val in v.items() if "lift" not in key.lower()}
            if isinstance(v.get("十分箱明细"), list):
                v["十分箱明细"] = [{a: b for a, b in row.items() if "lift" not in a.lower() or a == "累计Lift"}
                               for row in v["十分箱明细"]]
        if k == "分数分箱统计" and isinstance(v, list):
            v = [{a: b for a, b in row.items() if "lift" not in a.lower() or a == "累计Lift"} for row in v]
        filtered[k] = v
    return filtered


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
*{box-sizing:border-box}
body{margin:0;background:#f1f5fa;color:#192f46;font:15px/1.65 system-ui,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1220px;margin:30px auto;padding:0 24px 30px}
header{background:linear-gradient(117deg,#102b50,#124772 75%,#08666b);color:white;padding:25px 32px 28px;border-radius:16px}
.eyebrow{display:flex;justify-content:space-between;align-items:center;color:#9bf3df;letter-spacing:.09em;font-size:13px}
.eyebrow b{border:1px solid #ffffff50;border-radius:22px;padding:2px 13px;color:#fff;font-weight:500}
small{color:#526881;font-size:13px}header small{color:#d4e5fa}
h1{font-size:clamp(23px,4vw,31px);margin:5px 0 2px;letter-spacing:.025em}
h2{font-size:20px;margin:0 0 16px;line-height:1.25;padding-left:12px;border-left:4px solid #168477}
h3{font-size:16px;color:#115c73;margin:21px 0 9px}h4,h5,h6{font-size:15px;margin:16px 0 6px}p{margin:6px 0}
main>section,main>details{margin:16px 0;background:white;border:1px solid #dfe7f0;padding:24px 28px;border-radius:14px}
h1,h2,h3,p,li,td,summary,span,b{overflow-wrap:anywhere;white-space:pre-wrap}
.note{font-size:13px;color:#516579;margin:10px 0}
main>.note{margin:10px 4px}
.fact{display:inline-flex;flex-direction:column;gap:2px;vertical-align:top;min-width:17%;max-width:100%;padding:6px 28px 8px 0}
.fact span{color:#576c82;font-size:13px}.fact b{font-weight:600;font-size:16px}
details{margin:12px 0}summary{color:#145271;cursor:pointer;font-weight:600;font-size:14px}
.trace{padding:11px 24px;background:#f9fbfe}.trace>summary{font-weight:500;color:#48637b;font-size:13px}
.table,.plot{overflow-x:auto;margin:10px 0}.table{border:1px solid #e0e8f1;border-radius:9px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px 13px;text-align:left;vertical-align:top}
th{background:#edf3fb;color:#234467;white-space:nowrap}td{border-top:1px solid #e8edf5;min-width:6em}
tr:nth-child(even){background:#f9fbfd}tr:hover{background:#f0f8ff}a{color:#105da9;text-underline-offset:3px}
figure{margin:12px 0;padding:17px 20px;background:#f6f9fd;border-radius:11px;min-width:0}
figcaption{font-weight:650;margin-bottom:9px;color:#1b405e}.legend{display:flex;gap:18px;color:#53677c;font-size:13px}
.legend span:before{content:"";display:inline-block;width:14px;height:8px;background:#377fd8;margin-right:6px;border-radius:2px}
.legend .s1:before{background:#cc5134;height:3px;vertical-align:middle}
.plot svg{display:block;width:100%;max-height:410px}.plot text{font:12px system-ui,sans-serif;fill:#4c647c}
.plot text.label{fill:#973920;font-weight:600;font-size:11px;paint-order:stroke;stroke:#f6f9fd;stroke-width:3px}
.bar{display:grid;grid-template-columns:minmax(90px,28%) 1fr minmax(60px,auto);align-items:center;gap:12px;font-size:14px;padding:5px 0}
.bar strong{text-align:right;font-weight:600}.bar i,.bar b{display:block;height:11px;background:#e4ecf6;border-radius:2px}
.bar b{background:#2a70ca}.importance,.insights{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.importance>figure{display:flex;flex-direction:column;justify-content:space-evenly}
.importance .bar{grid-template-columns:minmax(90px,42%) 1fr 56px;font-size:13px;line-height:1.5}
.ranks{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,350px),1fr));gap:0 14px}
.ranks>div{min-width:0}.ranks td,.ranks th{min-width:0;padding:7px 5px;text-align:right;white-space:nowrap;font-size:13px}
.rise{color:#b74725}
.ai{border:1px solid #c3e2de;background:#f4fbfa}.ai h2{font-size:18px;color:#135b59}
.insights div{padding:14px 18px;background:white;border-radius:10px}.insights h3{margin:0;color:#13756a;font-size:14px}.insights p{margin-bottom:0}
@media(max-width:980px){.importance{grid-template-columns:minmax(0,1fr)}.fact{min-width:25%}}
@media(max-width:660px){main{margin:10px auto;padding:0 10px}header,main>section{padding:16px}.trace{padding:10px 14px}
figure{padding:10px}.bar{gap:6px;font-size:13px}.fact{min-width:50%;padding-right:10px}.fact b{font-size:14px}
.insights{grid-template-columns:minmax(0,1fr);gap:8px}.legend{gap:10px;font-size:12px}}
@media print{body{background:white;font-size:10pt}main{max-width:none;margin:0;padding:0}header,header small,.eyebrow,.eyebrow b{color:#123845}
main>section{padding:10px 0;border:0}.plot svg{min-width:0!important}.table{overflow:visible}
table{table-layout:fixed;font-size:8pt}td,th{padding:3px;min-width:0;white-space:normal;overflow-wrap:anywhere}
thead{display:table-header-group}tr,figure{break-inside:avoid}h2,h3{break-after:avoid}}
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


PURPOSES = {
    "data_quality_report.xls": "数据质量明细", "qa_missing_sta.csv": "字段缺失统计",
    "qa_default_sta.csv": "违约率明细", "target_stats_report.csv": "切分后标签分布",
    "train.parquet": "训练样本", "test.parquet": "测试样本", "psi.parquet": "稳定性对照样本",
    "use_fea.json": "入选特征名单", "single_var.csv": "单变量统计", "mono_var.csv": "单变量分箱明细",
    "feature_imp.csv": "全部特征重要性", "optuna_trials.csv": "超参数寻优记录",
    "model_params.json": "模型参数", "final_model_fea.json": "最终入模特征",
    "score_distribution.png": "转分后样本分布", "model_evaluation_report.xlsx": "模型评估明细",
    "autogluon_leaderboard.csv": "候选模型排名", "binning_detail.csv": "评分卡分箱明细",
    "binning_review.csv": "评分卡分箱审阅", "scorecard_points.csv": "评分卡分值明细",
}


def purpose(name):
    if name in PURPOSES:
        return PURPOSES[name]
    if name.startswith("oot_") and name.endswith(".parquet"):
        return "跨期验证样本"
    if name.endswith("_lift_res.csv"):
        return "分箱提升明细"
    return {".csv": "统计明细", ".xlsx": "工作簿", ".xls": "工作簿", ".json": "结构化结果",
            ".pmml": "模型交换文件", ".pkl": "序列化文件", ".png": "分析图",
            ".parquet": "数据文件"}.get(Path(name).suffix.lower(), "环节输出文件")


def file_views(root, stage, record, sample):
    rows, links = [], []

    def add(path, description):
        rows.append({"文件名称": Path(path).name, "中文用途": description, "存放路径": path})
        links.append(quote("../" + path, safe="/."))

    for ext, label in (("html", "离线图文报告"), ("md", "结构化文字报告"), ("json", "原始统计结果")):
        add("results/" + stage + "." + ext, label)
    artifacts = dict(record.get("artifacts", {}))
    if stage == "model_eval":
        artifacts.update(read_record(receipt_path(root, "model_train")).get("artifacts", {}))
    for name, stamp in sorted(artifacts.items()):
        path = within(root, name)
        if path.is_file() and file_stamp(path) == stamp:
            prefix = "训练环节 · " if stage == "model_eval" and name.startswith("outputs/model_train/") else ""
            add(name, prefix + purpose(path.name))
    hint = "模拟路径，仅示意文件用途。" if sample else "路径相对于项目根目录。单独下载报告后，其他文件需在原项目中查看。"
    return len(rows), markdown(rows), '<p class="note">' + hint + '</p>' + html_table(
        *table_rows(rows), links=None if sample else links)


def analysis_views(text):
    labels = ("关键发现", "异常识别", "风险提示", "后续建议")
    lines = text.strip().splitlines()
    if len(lines) == len(labels) and all(line.startswith(label + "：") for line, label in zip(lines, labels)):
        entries = [(label, line[len(label)+1:].strip()) for label, line in zip(labels, lines)]
        return ("\n\n".join("**" + label + "**　" + md_text(value) for label, value in entries),
                '<div class="insights">' + ''.join('<div><h3>' + label + '</h3><p>' + cell(value) +
                                                 '</p></div>' for label, value in entries) + '</div>')
    return md_text(text), '<p>' + cell(text) + '</p>'


def render(root, stage, data, record, sample=False):
    title = data["报告标题"]
    meta = [Path(root).name, STAGE_NAMES[stage]]
    if record.get("completed_at") is not None:
        dt = datetime.fromtimestamp(record["completed_at"], timezone.utc).astimezone()
        meta.append(dt.isoformat(timespec="seconds"))
    subtitle = "　·　".join(meta)
    config_md, config_html = settings_tables(stage, data.get("settings"))
    md = ["# " + md_text(title), md_text(subtitle), "<details><summary>本次执行参数</summary>",
          config_md, "</details>"]
    number = STAGE_IDS.index(stage) + 1
    banner = "模拟数据 · 仅供演示" if sample else "风控建模"
    body = ['<header><div class="eyebrow"><strong>%s</strong><b>%02d / 05</b></div>'
            '<h1>%s</h1><small>%s</small></header>' % (banner, number, cell(title), cell(subtitle)),
            '<details class="trace"><summary>本次执行参数</summary>' + config_html + '</details>']
    data = display_data(data)
    order = ("报告说明",) + SECTIONS[stage] + tuple(data)
    if stage == "model_eval" and not data.get("分箱排序") and not data.get("分箱说明"):
        data["分箱说明"] = "本次结果未提供可用的各集分箱计数，无法展示累计 Lift。"
    for key in dict.fromkeys(order):
        if key in ("报告标题", "settings") or key not in data:
            continue
        value = data[key]
        if key == "报告说明":
            md.append(md_text(value))
            body.append('<p class="note">' + cell(value) + '</p>')
            continue
        label = "验证集模型排名（leaderboard）" if key == "leaderboard" else key
        if key == "分箱排序" and isinstance(value, dict):
            text, content = ranking_views(value)
        else:
            text, content = markdown(value, 3), html_body(value, 3, (key,))
        md.extend(["## " + md_text(label), text])
        if key == "评估数据集":
            body.append('<p class="note">主评估集 · ' + cell(value) + '</p>')
        else:
            body.append('<section><h2>%s</h2>%s</section>' % (cell(label), content))
    if record.get("ai_analysis"):
        text, content = analysis_views(record["ai_analysis"])
        md.extend(["## " + AI_TITLE, text])
        body.append('<section class="ai"><h2>%s</h2>%s</section>' % (AI_TITLE, content))
    count, text, content = file_views(root, stage, record, sample)
    summary = '<summary>结果与明细文件 · %d 份</summary>' % count
    md.extend(["<details>" + summary, text, "</details>"])
    body.append('<details class="trace">' + summary + content + '</details>')
    page = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1"><title>' + cell(title) +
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
