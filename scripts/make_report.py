"""按环节生成离线报告。已完成任务可用 --analysis - 从标准输入批量补写 AI 解读。"""
import argparse
import hashlib
import math
import re
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import sys
import tempfile

from common import STAGE_IDS, STAGE_NAMES, emit, resolve_workdir, save_json, load_json, template_path
from execution_state import (TRIALS_CSV, TaskError, file_stamp, mutation_lock, read_record, receipt_path,
                             result_path, stage_statuses, validate_result, within, work_root)
from make_config import Bad, SPEC, check_value, iter_params
from report_chat import chat_markdown, elapsed_hms, objective_label, overview
from report_charts import chart, display_number, feature_figures, importance_panel, numeric, plot, quality_svg, trial_series

# Only order fields. Omit absent model branches and retain new backend fields.
SECTIONS = {
    "data_analysis": ("样本整体概述", "特征分析", "违约率分析", "基线模型兼容性检查"),
    "data_clean_split": ("数据清洗概览", "数据切分方式", "数据集分布", "基线模型评估"),
    "feature_select": ("特征筛选概览", "筛选统计与复核", "特征详情"),
    "model_train": ("训练状态", "算法信息", "模型训练设置", "特征流转",
                    "模型性能指标", "对比模型列表", "leaderboard", "等频十分箱结果分析", "特征重要性分析",
                    "基线模型指标", "用户指引", "超参数寻优信息"),
    "model_eval": ("评估数据集", "模型信息", "模型效果评估", "模型稳定性评估", "分渠道模型效果",
                   "分箱排序", "分箱说明", "分数转换结果", "分数分箱统计"),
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


def format_metric(key, value):
    """Never round names, raw settings, identifiers or interval endpoints."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    if any(part in key for part in ("最终取值", "名称", "分箱", "区间", "渠道", "数据集", "切点", "配置", "字段", "时间", "参数", "月份", "model")):
        return scalar(value)
    if isinstance(value, (int, float, str)) and not isinstance(value, bool):
        if key in ("坏率", "坏样本率", "违约率", "缺失率", "样本占比", "单一值占比", "基准坏率", "重要性占比"):
            rate = numeric(value)
            if rate is not None and rate <= 1 and not str(value).endswith("%"):
                value = f"{rate * 100}%"
        return display_number(value)
    return scalar(value)


def rate_percent(value):
    rate = numeric(value)
    if rate is None:
        return None
    return rate * 100 if rate <= 1 and not str(value).strip().endswith("%") else rate


def monthly_range(groups):
    rates = [rate_percent(row.get("违约率"))
             for rows in groups for row in (rows or []) if isinstance(row, dict)]
    valid = [rate for rate in rates if rate is not None]
    return (min(valid), max(valid)) if valid else None


def html_table(keys, rows, ranking=False, iv=False, selectable=False, score_bins=False, month_range=None):
    out = ['<div class="table"><table><thead><tr>']
    out.extend('<th scope="col">' + cell(k) + '</th>' for k in keys)
    out.append('</tr></thead><tbody>')
    previous = None
    peak = max((numeric(row[keys.index("IV值")]) or 0 for row in rows), default=0) if iv and "IV值" in keys else 0
    shades = {}
    if score_bins:
        for key in ("坏率", "坏样本率", "样本占比"):
            if key in keys:
                shades[key] = max((rate_percent(row[keys.index(key)]) or 0 for row in rows), default=0)
    for i, row in enumerate(rows):
        out.append('<tr>')
        for key, value in zip(keys, row):
            printed = format_metric(key, value)
            attr = ' class="metric"' if re.fullmatch(r"(?:[<>])?[−+\-]?[0-9.]+%?", printed) else ""
            text = cell(printed)
            if selectable and key == "特征名称":
                text = f'<button type="button" class="feature" data-pick="{i}">{text}</button>'
            if iv and key == "IV值" and peak and numeric(value) is not None:
                attr += f' style="background:rgba(4,150,133,{.05 + .28 * numeric(value) / peak:.3f});font-weight:650"'
            if month_range and key == "违约率" and rate_percent(value) is not None:
                low, high = month_range
                level = (rate_percent(value) - low) / (high - low) if high > low else 0
                attr += f' data-tone="bad" style="--strength:{level:.4f}"'
            if key in shades and numeric(value) is not None:
                tone = "share" if key == "样本占比" else "bad"
                amount = rate_percent(value)
                intensity = amount / shades[key] if amount and shades[key] else 0
                attr += f' data-tone="{tone}" style="--strength:{intensity:.4f}"'
            if ranking:
                number = numeric(value)
                if key == "累计 Lift" and number is not None:
                    alpha = min(abs(number - 1) * .13, .29)
                    color = "194,73,42" if number > 1 else "7,130,116"
                    attr += f' style="background:rgba({color},{alpha:.3f});font-weight:650"'
                if key == "坏率":
                    if previous is not None and number is not None and number > previous:
                        text = '<strong class="rise" title="高于上一箱">' + text + ' ↑</strong>'
                    previous = number
            out.append('<td' + attr + '>' + text + '</td>')
        out.append('</tr>')
    out.append('</tbody></table></div>')
    return "".join(out)


def monthly_table(table, bounds, shared=False):
    if not table:
        return '<p>该数据集无月度统计。</p>'
    legend = ""
    if bounds and bounds[1] > bounds[0] and "违约率" in table[0]:
        low, high = (cell(display_number(f"{r}%")) for r in bounds)
        label = "月度违约率 · 各数据集共用色阶" if shared else "月度违约率"
        legend = f'<div class="rate-scale">{label}<span>{low}</span><i></i>{high}</div>'
    return '<div class="monthly">' + legend + html_table(*table, month_range=bounds) + '</div>'


def monthly_views(groups):
    buttons, panels = [], []
    bounds = monthly_range(groups.values())
    for i, (name, rows) in enumerate(groups.items()):
        buttons.append(f'<button type="button" data-pick="{i}">{cell(name)}</button>')
        table = table_rows(rows)
        plot_html = plot(rows, "月份", str(name) + " · 月度样本量与违约率", "样本量", "违约率") if table else ""
        content = monthly_table(table, bounds, shared=len(groups) > 1)
        panels.append(f'<div data-panel="{i}">{plot_html}{content}</div>')
    return ('<div class="switcher">'
            '<div class="tabs interactive">' + "".join(buttons) + '</div>' + "".join(panels) + '</div>')


def selection_summary(stats, review, has_top_iv):
    """将同一次筛选的极值和实际阈值合并。历史统计和人工名单不补推阈值。"""
    bounds = {r["复核项"]: r for r in review.get("入选边界", [])}
    rows, result = [], {}
    for label, metric, pair, single in (
        ("最低 IV", "IV值", "IV值最低的两个特征", "最高IV值特征"),
        ("最高 PSI", "PSI值", "PSI值最高的两个特征", "最高PSI值特征"),
        ("最高缺失率", "缺失率", "缺失率最高的两个特征", "最高缺失率特征"),
    ):
        group = stats.get(metric + "统计", {})
        ranked = group.get(pair) or ([group[single]] if single in group else [])
        edge = bounds.get(label)
        if not edge and not ranked:
            continue
        name = edge["特征名称"] if edge else ranked[0]["特征名称"]
        value = edge["实际值"] if edge else ranked[0][metric]
        entry = {"指标": label, "特征名称": name, "实际值": format_metric(metric, value)}
        if bounds:
            entry["通过条件"] = edge["通过条件"] if edge else "—"
        # 并列极值的排序可能不同，按名称去重。
        second = next((r for r in ranked if r["特征名称"] != name), None)
        if second:
            entry["第二位（特征与取值）"] = f'{second["特征名称"]} · {format_metric(metric, second[metric])}'
        rows.append(entry)
    if rows:
        result["入选特征的指标边界"] = rows
    high = stats.get("IV值统计", {}).get("IV值最高的两个特征")
    if high and not has_top_iv:
        result["入选特征中 IV 最高的两项"] = high
    share = stats.get("单一值占比统计", {})
    if share:
        details = []
        for rank in ("最高", "最低"):
            item = share.get("单一值占比" + rank + "特征")
            if item:
                details.append(f'{rank} {item["特征名称"]}（{format_metric("单一值占比", item["单一值占比"])}）')
        bands = {"单一值占比>80%的特征数量": "大于 80%", "50%<单一值占比<=80%的特征数量": "大于 50% 至 80%",
                 "单一值占比<=50%的特征数量": "不超过 50%"}
        for key, count in share.get("单一值占比情况分布", {}).items():
            details.append(f'{bands.get(key, key)} 共 {count} 项')
        if details:
            result["单一值占比"] = "　·　".join(details)
    rejected = review.get("未入选特征")
    if rejected:
        result[f"未入选特征 · 按 IV 降序展示前 {len(rejected)} 项"] = rejected
    for key, value in stats.items():
        if key not in ("IV值统计", "PSI值统计", "缺失率统计", "单一值占比统计"):
            result[key] = value
    return result


def selection_panel(data):
    rows = data["IV值TOP10特征"][:10]
    table = table_rows(rows)
    if not table:
        return "<p>本次没有可用的入选变量 IV 明细。</p>"
    # Keep exact original names for bin lookup, even when two Chinese labels coincide.
    bins = data.get("单变量分箱") or {}
    content = html_table(*table, iv=True, selectable=bool(bins))
    if not bins:
        return content + '<p class="note">未取得筛选期分箱，保留已有 IV 指标。</p>'
    return ('<div class="switcher iv"><p class="note">按 IV 排序，颜色越深表示 IV 越高。'
            '<span class="interactive">选择特征名称查看下方单变量分箱。</span></p>' +
            content + feature_figures(rows, bins) + '</div>')


def trial_parameters(settings, trial, defaults=None):
    """Mirror the optimiser's fixed settings + trial overlay, using the same public keys as preflight."""
    base = settings.get("model_param")
    rules = SPEC["model_train"]
    if (not isinstance(base, dict) or not isinstance(trial, dict)
            or trial.keys() != rules["hpo_params"]["params"].keys()):
        return None
    effective = {**base, **trial}
    try:
        params = {k: check_value(spec, effective[k]) for k, spec in rules["lightgbm_params"]["params"].items()}
    except (Bad, KeyError, TypeError, ValueError, OverflowError):
        return None
    if params["max_depth"] > 0 and (params["num_leaves"] - 1).bit_length() > params["max_depth"]:
        return None
    if defaults is None:
        defaults = load_json(template_path("model_train"))["settings"]["model_param"]
    # A changed non-public parameter cannot be reconstructed by the public training entry.
    if {k: v for k, v in effective.items() if k not in params} != {k: v for k, v in defaults.items() if k not in params}:
        return None
    return {k: v for k, v in params.items() if k == "n_estimators" or v != defaults.get(k)}


def failed_checks(row, dataset, limit):
    """解释后台给出的未达标标记，只对比记录中可核实的数值。"""
    values = (row.get("指标") or {}).get(dataset) or {}
    gap = values.get("KS差值", row["选解KS差值"])
    mono, psi = values.get("单调性违背幅度"), values.get("PSI")
    issues = []
    if row["选解KS差值"] <= 0:
        issues.append(f'训练集 KS（{row["训练集KS"]:.6g}）未高于选解集 KS（{row["选解KS"]:.6g}）')
    if limit is not None and gap is not None and gap > limit:
        issues.append(f"KS 差值 {gap:.6g} 超过上限 {limit:g}")
    if mono is not None and mono > 0:
        issues.append(f"分箱坏率回升，单调性违背幅度为 {mono:.6g}")
    if psi is not None and psi > 0.2:
        issues.append(f"PSI 为 {psi:.6g}，超过 0.2")
    return "，".join(issues) or "原因未记录"


def selection_name(dataset):
    return {"test": "测试集（test）", "oot_main": "跨期验证集（oot_main）"}.get(dataset, dataset)


def group_training_settings(data):
    """只整理展示副本。前置输入和目标，轮次结果留在报告末尾。"""
    features = data.pop("入模特征信息", None)
    setup = dict(features) if isinstance(features, dict) else {}
    tuning = data.get("超参数寻优信息")
    if isinstance(tuning, dict):
        results = dict(tuning)
        if "优化模式" in results:
            mode = results.pop("优化模式")
            setup["寻优方式"] = {"single": "单目标", "multi": "多目标"}.get(mode, mode)
        if "寻优次数" in results:
            n = results.pop("寻优次数")
            setup["计划寻优次数"] = f"{n:,} 轮" if type(n) is int else n
        targets = results.pop("优化目标", None)
        if targets:
            setup["寻优目标"] = [objective_label(t, show_code=True) for t in targets]
        if results.get("最终选解数据集"):
            setup["最终选解数据集"] = selection_name(results.pop("最终选解数据集"))
        data["超参数寻优信息"] = results
    if setup:
        data["模型训练设置"] = setup


def tuning_view(rows, settings, recommended, tuning=None, csv_hint="", has_spec=False):
    """只将两组入选记录交给浏览器。统计沿用本次训练结果，不根据图上点数反推。"""
    tuning = tuning or {}
    points, stats = trial_series(rows, tuning, recommended)
    dataset = stats["dataset"]
    name = selection_name(dataset)
    limit = numeric(settings.get("ks_gap_threshold"))
    gap_rule = f"差值不超过 {limit:g}" if limit is not None else "差值上限未记录"
    completed, feasible = tuning.get("完成试验数"), tuning.get("可行解数")
    counts = (f"完成 <b>{completed:,}</b> 轮" if type(completed) is int else "完成数未记录")
    counts += (f"　<b>{feasible:,}</b> 轮达标" if type(feasible) is int else "　达标总数未记录")
    criteria = f"""<div class="trial-stats"><span>{counts}</span>
<details class="criteria"><summary aria-label="查看达标标准" title="查看达标标准">i</summary>
<div><strong>达标标准 · {cell(name)}</strong>
<ol><li>训练集 KS 高于选解集 KS，{gap_rule}。</li><li>从高风险到低风险分箱，坏率不回升。</li><li>PSI 不超过 0.2。</li></ol>
以本次训练的选解标记为准。达标不等于通过上线审批。</div></details></div>"""
    omitted = stats["passed"] + stats["failed"] - len(points)
    details = (f'可比较的试验中，{stats["passed"]:,} 个达标，{stats["failed"]:,} 个未达标。'
               f'按{cell(name)} KS 从高到低分别取前 30 个，不足 30 个全部展示。'
               '同分时先选训练集与选解集 KS 更接近的试验，再按试验编号从小到大排列。')
    excluded = [f'{stats[key]:,} {label}' for key, label in (
        ("invalid", "轮缺少有效记录或必要 KS 不大于零"),
        ("duplicate", "轮参数、指标和状态完全相同，已合并"),
        ("unknown", "轮达标状态未知，未参与排名")) if stats[key]]
    if omitted:
        excluded.append(f'{omitted:,} 轮超出展示名额')
    if excluded:
        details += "<p>" + "。".join(excluded) + "。选模与统计仍使用全量记录。</p>"
    if stats["notes"]:
        details += "<ul>" + "".join("<li>" + cell(n) + "</li>" for n in stats["notes"]) + "</ul>"
    if recommended is not None and not any(r["试验编号"] == recommended for r in points):
        details += f'<p>选中试验 {recommended} 缺少可比较的有效记录，最终表现见上方模型性能指标。</p>'
    info = ('<details class="trial-info"><summary>查看筛选说明</summary>' + details
            + (csv_hint if excluded else "") + '</details>')
    if not points:
        return criteria + '<p class="note">本次没有可比较的试验，最终指标见上方模型性能。</p>' + info

    defaults = load_json(template_path("model_train"))["settings"]["model_param"]
    for row in points:
        params = trial_parameters(settings, row.get("参数"), defaults)
        if params is not None:
            row["可重训参数"] = params
        if not row["满足选解条件"]:
            row["未达标原因"] = failed_checks(row, dataset, limit)
    payload = json.dumps(points, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    selected = "" if recommended is None else str(recommended)
    warning = ""
    if not stats["passed"]:
        warning = ("本轮无达标试验，以下仅供复核。" if feasible == 0 or
                   (feasible is None and not stats["unknown"] and not stats["invalid"]) else
                   "没有可展示的达标记录，以下仅供复核。")
    if has_spec:
        warning += "项目中有模型复现文件，重训前请核实指定特征和参数是否被覆盖。"
    return f"""<div class="tuning" data-recommended="{cell(selected)}" data-dataset="{cell(name)}">
<div class="trial-head">{criteria}<div class="trial-tabs tabs interactive" role="group" aria-label="切换试验分组">
<button type="button" data-status="pass" data-total="{stats['passed']}">达标模型</button>
<button type="button" data-status="fail" data-total="{stats['failed']}">未达标复核</button></div></div>
{('<p class="trial-warning">' + warning + '</p>') if warning else ''}
<figure class="scatter interactive"><figcaption><span></span><small></small></figcaption>
<div class="axes" role="group" aria-label="选解集 KS 与训练集 KS 差值散点图"></div>
<div class="axis-x">KS 差值（训练集 − 选解集）</div>
<div class="chart-foot"><span></span><span class="point-count" aria-live="polite"></span></div>
<p class="reading"></p></figure>
<noscript>请用支持 JavaScript 的浏览器打开此文件，查看试验散点和明细。</noscript>
{info}<div role="tooltip" hidden></div>
<div class="trial-detail" hidden aria-live="polite"></div>
<script type="application/json" id="trial-data">{payload}</script></div>"""


def model_parameters(data):
    performance = data.get("模型性能指标")
    params = performance.get("模型关键参数") if isinstance(performance, dict) else None
    return {k: v for k, v in params.items() if v is not None} if isinstance(params, dict) else {}


def parameter_view(params, notes):
    # The interpretation is optional for drafts and historical results. Values always come from the fit.
    rows = [{"参数": k, "最终取值": scalar(v), **({"AI 解读（仅供参考）": notes[k]} if notes.get(k) else {})}
            for k, v in params.items()]
    return ('<details open class="model-params"><summary>模型关键参数</summary>' +
            html_table(*table_rows(rows)) + '</details>')


def checked_notes(stage, data, notes, required=False):
    params = model_parameters(data) if stage == "model_train" else {}
    if notes is None and (not required or not params):
        return {}
    if (not isinstance(notes, dict) or set(notes) != set(params)
            or not all(isinstance(text, str) and text.strip() for text in notes.values())):
        raise TaskError("parameter_notes_mismatch",
                        "请按本次最终模型的实际参数逐项提供 parameter_notes 解读。需要的参数为 " + "、".join(params))
    return notes


def analysis_digest(analysis, notes):
    # Preserve the signature of earlier deliveries that had only one text field.
    value = json.dumps([analysis, notes], sort_keys=True, ensure_ascii=False) if notes else analysis
    return hashlib.sha256(value.encode("utf-8")).hexdigest()



def html_body(value, depth=2, path=()):
    table = table_rows(value)
    if table:
        if path == ("违约率分析", "按月份"):
            return chart(path, value) + monthly_table(table, monthly_range([value]))
        if path == ("特征筛选概览", "筛选过程") and all("步骤" in r and "剩余特征数" in r for r in value):
            return '<ol class="process">' + ''.join(
                '<li><span>%s</span><b>%s</b> 个特征</li>' % (cell(r["步骤"]), cell(r["剩余特征数"]))
                for r in value) + '</ol>'
        return chart(path, value) + html_table(*table, score_bins=bool(path and path[-1] == "分数分箱统计"))
    if isinstance(value, dict) and value:
        parts = []
        level = min(depth, 6)
        for k, v in value.items():
            if k == "单变量分箱":
                continue
            if k == "特征重要性TOP15":
                parts.append(importance_panel(value))
                if v:
                    parts.append('<details><summary>查看重要性数值明细</summary>' + html_body(v) + '</details>')
                continue
            if k == "IV值TOP10特征":
                parts.append('<h3>入选特征 · IV 前 10 名</h3>' + selection_panel(value))
                continue
            if k == "按月份分布" and isinstance(v, dict):
                parts.append('<h3>分数据集查看月度表现</h3>' + monthly_views(v))
                continue
            if k in ("筛选后特征列表", "入模特征列表", "类别特征列表", "模型参数", "寻优参数", "模型关键参数") or "特征明细（前10个" in k:
                if v and v != "[]":
                    parts.append('<details><summary>%s</summary>%s</details>' %
                                 (cell(k), html_body(v, depth + 1, path + (k,))))
            elif isinstance(v, dict) or (isinstance(v, list) and any(isinstance(x, (list, dict)) for x in v)):
                heading = "" if k in ("按月份", "按渠道", "分数分箱统计", "寻优KS") and isinstance(v, list) and v else f'<h{level}>{cell(k)}</h{level}>'
                parts.append('<section>' + heading + html_body(v, depth + 1, path + (k,)) + '</section>')
            else:
                # Keep the formal parameters visible in print and when scripting is disabled.
                fact_class = "fact original-setting" if path == ("分数转换结果",) and k in ("转换参数", "分数切点") else "fact"
                if path == ("模型训练设置",) and k in ("寻优目标", "最终选解数据集"):
                    lines = v if isinstance(v, list) else [v]
                    parts.append('<div class="fact goal"><span>' + cell(k) + '</span>' +
                                 ''.join('<b>' + cell(line) + '</b>' for line in lines) + '</div>')
                    continue
                parts.append(f'<div class="{fact_class}"><span>' + cell(k) + '</span><b>' +
                             ("、".join(map(cell, v)) if isinstance(v, list) and v else cell(format_metric(k, v))) + '</b></div>')
        return "".join(parts)
    if isinstance(value, list) and value:
        return '<p>' + "、".join(map(cell, value)) + '</p>'
    return '<p>' + cell(value) + '</p>'


def stability_view(data):
    """One row for the PSI figures. Preserve the distinct scorecard branch."""
    if not isinstance(data, dict) or not isinstance(data.get("PSI明细"), dict):
        return html_body(data)
    fields = {k: v for k, v in data.items() if k != "PSI明细"}
    return '<div class="stability">' + html_body(fields) + html_body(data["PSI明细"]) + '</div>'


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
        if k == "特征分析" and isinstance(v, dict):
            v = {name: rows for name, rows in v.items() if name != "缺失率TOP10特征"}
        if k == "分渠道模型效果" and isinstance(v, list):
            def channel_order(row):
                ks = numeric(row.get("KS"))
                return -ks if ks is not None else math.inf
            v = sorted(v, key=channel_order)
        if k == "模型性能指标" and isinstance(v, dict):
            method = str(v.get("模型寻优方式", ""))
            v = {a: b for a, b in v.items() if a != "模型寻优方式"}
            if "无满足条件" in method or "兜底" in method:
                v["选解提示"] = "本轮没有满足全部条件的候选方案，使用了备选结果。请核对约束。"
        if k in ("渠道分箱排序", "转分试算", "模型参数信息"):
            continue
        if k == "Lift分析结果":
            if "分箱排序" not in data and isinstance(v, dict) and v.get("分箱明细"):
                filtered["主评估集历史分箱明细"] = [
                    {a: b for a, b in row.items() if "lift" not in a.lower()} for row in v["分箱明细"]]
            continue
        if k == "等频十分箱结果分析" and isinstance(v, dict):
            v = {key: val for key, val in v.items() if "lift" not in key.lower()}
            if isinstance(v.get("十分箱明细"), list):
                v["十分箱明细"] = [
                    {("预测概率区间" if a == "分数区间" else a): b for a, b in row.items()
                     if "lift" not in a.lower() or a == "累计Lift"} for row in v["十分箱明细"]]
        if k == "分数分箱统计" and isinstance(v, list):
            v = [{a: b for a, b in row.items() if "lift" not in a.lower() or a == "累计Lift"} for row in v]
        filtered[k] = v
    return filtered


def atomic_text(path, content):
    # Keep existing report intact if rendering or writing fails.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=str(path.parent), delete=False) as stream:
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
.overview{border-color:#cbdee9;background:linear-gradient(108deg,#fff,#f8fcff)}
.overview h2{font-size:17px;margin-bottom:10px}.overview p{color:#30485f;line-height:1.9;margin:0}
.overview strong{color:#113d62}.overview .judgment{border-top:1px solid #e0eaef;padding-top:10px;margin-top:11px;font-size:14px}
.judgment b{display:inline-block;font-size:13px;color:#08685e;margin-right:12px}
h1,h2,h3,p,li,td,summary,span,b{overflow-wrap:anywhere;white-space:pre-wrap}
.note{font-size:13px;color:#516579;margin:10px 0}
main>.note{margin:10px 4px}
.fact{display:inline-flex;flex-direction:column;gap:2px;vertical-align:top;min-width:16%;max-width:100%;padding:7px 26px 8px 0}
.fact span{color:#576c82;font-size:13px}.fact b{font-weight:600;font-size:16px}
.train-setup{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px 18px}
.train-setup>.fact{padding:0;min-width:0}.train-setup>details,.train-setup>section{grid-column:1/-1}
.train-setup>.goal{grid-column:span 2;border-top:1px solid #e1ebf1;padding-top:10px}
.train-setup>.goal b{color:#145271;font-size:15px}
@media(max-width:800px){.train-setup{grid-template-columns:repeat(2,minmax(0,1fr))}}
details{margin:12px 0}summary{color:#145271;cursor:pointer;font-weight:600;font-size:14px}
.trace{padding:11px 24px;background:#f9fbfe}.trace>summary{font-weight:500;color:#48637b;font-size:13px}
.table,.plot{overflow-x:auto;margin:10px 0}.table{border:1px solid #e0e8f1;border-radius:9px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px 11px;text-align:left;vertical-align:top}
th{background:#edf3fb;color:#234467;white-space:nowrap}td{border-top:1px solid #e8edf5;min-width:5.2em}
tr:nth-child(even){background:#f9fbfd}tr:hover{background:#f0f8ff}a{color:#105da9;text-underline-offset:3px}
figure{margin:12px 0;padding:17px 20px;background:#f6f9fd;border-radius:11px;min-width:0}
figcaption{font-weight:650;margin-bottom:9px;color:#1b405e}.legend{display:flex;gap:18px;color:#53677c;font-size:13px}
.legend span:before{content:"";display:inline-block;width:14px;height:8px;background:#377fd8;margin-right:6px;border-radius:2px}
.legend .s1:before{background:#cc5134;height:3px;vertical-align:middle}
.plot svg{display:block;width:100%;max-height:350px}.plot text{font:12px system-ui,sans-serif;fill:#4c647c}
.plot text.label{fill:#973920;font-weight:600;font-size:11px;paint-order:stroke;stroke:#f6f9fd;stroke-width:3px}
.bar{display:grid;grid-template-columns:minmax(90px,28%) 1fr minmax(60px,auto);align-items:center;gap:12px;font-size:14px;padding:5px 0}
.bar strong{text-align:right;font-weight:600}.bar i,.bar b{display:block;height:11px;background:#e4ecf6;border-radius:2px}
.bar b{background:#2a70ca}.importance{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.importance>figure{display:flex;flex-direction:column;justify-content:space-evenly}
.importance .bar{grid-template-columns:minmax(90px,42%) 1fr 56px;font-size:13px;line-height:1.5}
.ranks{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,350px),1fr));gap:0 14px}
.ranks>div{min-width:0}.ranks td,.ranks th{min-width:0;padding:7px 5px;text-align:right;white-space:nowrap;font-size:13px}
.rise{color:#b74725}
@media(max-width:980px){.importance{grid-template-columns:minmax(0,1fr)}.fact{min-width:25%}}
@media(max-width:660px){main{margin:10px auto;padding:0 10px}header,main>section{padding:16px}.trace{padding:10px 14px}
figure{padding:10px}.bar{gap:6px;font-size:13px}.fact{min-width:50%;padding-right:10px}.fact b{font-size:14px}
.legend{gap:10px;font-size:12px}}
button,input,select,textarea{font:inherit;color:inherit}
button{cursor:pointer}button,input,select,textarea{border:1px solid #cbdae7;border-radius:7px;padding:7px 12px;background:#fff}
:focus-visible{outline:3px solid #2373c3;outline-offset:2px}
[hidden],.interactive{display:none!important}
.js span.interactive{display:inline!important}.js .interactive:not(span){display:block!important}
.js .interactive.tabs{display:flex!important}
header{position:relative;overflow:hidden}
header:after{content:"";width:235px;height:235px;position:absolute;right:12%;top:-120px;border:1px solid #ffffff1c;border-radius:50%;box-shadow:0 0 0 23px #ffffff06,0 0 0 46px #ffffff06;pointer-events:none}
header small{letter-spacing:.012em}
main>section{box-shadow:0 3px 10px #0d355405}
.note,.fact span,small{line-height:1.6}
.table table{font-variant-numeric:tabular-nums}td.metric{white-space:nowrap;overflow-wrap:normal}
td:first-child{font-weight:550}
.trace .table td{min-width:9em;word-break:break-word}
.trace .table td:last-child{max-width:470px}
figure{border:1px solid #e6edf6}
.stability{display:flex;gap:18px;flex-wrap:wrap}.stability .fact{min-width:0;padding-right:5px}
.process{display:flex;list-style:none;align-items:stretch;gap:24px;margin:12px 0;padding:0;flex-wrap:wrap}
.process li{position:relative;display:flex;flex:1;min-width:135px;align-items:baseline;flex-wrap:wrap;gap:0 5px;padding:13px 18px;background:#eef5fd;border-radius:10px;font-size:13px;color:#365574}
.process li span{width:100%;font-weight:600}.process b{font-size:23px;color:#165da7}
.process li:last-child{background:#e6f6f1}.process li:last-child b{color:#08766a}
.process li+li:before{content:"→";position:absolute;left:-20px;top:35%;color:#7895af;font-size:17px}
.tabs{flex-wrap:wrap;gap:6px;margin:8px 0 13px}.tabs button,.toolhead button{font-weight:600;font-size:14px;color:#214c75}
.tabs button:hover,.toolhead button:hover{background:#eef6fa}
.tabs button[aria-pressed="true"]{background:#134d72;color:#fff;border-color:#134d72}
button.bar{background:none;border:1px solid transparent;padding:5px 7px;width:100%;text-align:left}
button.bar[aria-pressed="true"]{background:white;border-color:#80c4ba;color:#06685e}
button.bar[aria-pressed="true"] b{background:#098578}
button.bar:hover{background:#fff}.bar b{border-radius:3px}
.iv .feature{font-weight:600;background:none;padding:0;text-align:left;border:0;color:#1168a4}
.iv .feature[aria-pressed="true"]{color:#086c5d;text-decoration:underline;text-underline-offset:4px}
.iv tr:has([aria-pressed="true"]){background:#e3f5f1}
.iv .table td{min-width:0}.iv .table td:first-child{min-width:8em}
.iv .table td:nth-child(2){min-width:7em}
.iv .table td,.iv .table th{font-size:13px;padding:9px 10px}
.iv .binplots{margin-top:14px}
.importance{align-items:start}.importance .binplots{position:sticky;top:12px}
.js .binplots [data-panel]{animation:appear .16s ease-out}
@keyframes appear{from{opacity:.7}to{opacity:1}}
.binplots .plot svg{max-height:335px}
.binplots small{display:block;padding:0 5px}
.toolhead{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.toolhead button{margin-left:auto}.toolhead label,.simulator label{color:#244965;font-weight:600;font-size:14px}
.toolhead select{max-width:100%;font-weight:650;color:#075e55}
#score-controls{padding:18px 20px;background:#f2f7fb;border-radius:12px}
.knobs{display:grid;gap:25px;grid-template-columns:repeat(3,minmax(0,1fr));margin:16px 0}
.knobs>div{display:grid;align-items:center;grid-template-columns:1fr 94px;gap:8px}
.knobs input{min-width:0;width:100%;padding:5px 7px;font-variant-numeric:tabular-nums}
.knobs input[type=range]{padding:0;accent-color:#087a72;grid-column:1/-1;margin:4px 0;cursor:pointer}
#cuts{display:block;margin:4px 0 2px;width:100%;font-variant-numeric:tabular-nums}
#score-state{margin:13px 0;color:#106d62;font-size:14px}
#score-state.warning{color:#a34719;font-weight:600}
.request{margin:18px 0 0;padding:16px 20px;background:#edf8f6;border:1px solid #bfe4dd;border-radius:11px}
.request-head{display:flex;align-items:center;gap:10px;flex-wrap:wrap;color:#0c625a}
.request-head button{margin-left:auto;order:2;background:#0c7065;color:white;font-size:14px;padding:5px 13px;border:1px solid transparent}
.request-head button:hover{background:#084e48}.request-head span{font-size:13px}
.request textarea{display:block;field-sizing:content;margin-top:10px;width:100%;min-height:4.9em;padding:10px 14px;
  font:14px/1.7 ui-monospace,"PingFang SC",monospace;color:#163844;overflow-wrap:anywhere;resize:vertical}
@media print{.request{display:none}}
#trial .table td{white-space:nowrap}
@media screen{.js .simulator~#official .original-setting{display:none}}
main .ranks td{min-width:0}
@media(max-width:950px){.knobs{gap:16px;grid-template-columns:1fr}.importance .binplots{position:static}.importance .bar{padding:4px;font-size:12px}}
@media(max-width:680px){.fact{min-width:48%}.process{flex-direction:column;gap:12px}.process li+li:before{content:none}.ranks td,.ranks th{font-size:12px}#score-controls{padding:13px}.toolhead button{margin-left:0}.toolhead select{font-size:14px}.table td,.table th{padding:7px 9px}.ranks td,.ranks th{padding:6px 4px}.js .tabs button{font-size:12px}.plot svg{max-height:none}.stability{gap:10px}
.plot svg.compact{min-width:0!important}.plot svg.compact text{font-size:16px}
.plot svg.compact text.label{display:none}
.iv .table td:first-child{min-width:7em}.iv .table td:nth-child(2){min-width:6em}
.iv .table td,.iv .table th{padding:8px 7px}}
@media print{.js .interactive:not(span),.js span.interactive,.js .interactive.tabs{display:none!important}#official[hidden]{display:block!important}.importance .binplots{position:static}.switcher:not(.importance):not(.iv) [data-panel][hidden]{display:block!important}}
@media print{body{background:white;font-size:10pt}main{max-width:none;margin:0;padding:0}header,header small,.eyebrow,.eyebrow b{color:#123845}
main>section{padding:10px 0;border:0}.plot svg{min-width:0!important}.table{overflow:visible}
table{table-layout:fixed;font-size:8pt}td,th{padding:3px;min-width:0;white-space:normal;overflow-wrap:anywhere}
thead{display:table-header-group}tr,figure{break-inside:avoid}h2,h3{break-after:avoid}}
td[data-tone]{font-weight:650;background:rgba(var(--ink),calc(.045 + .32 * var(--strength)))}
td[data-tone=share]{--ink:59,132,227;color:#194b83}
td[data-tone=bad]{--ink:233,100,51;color:#872e1a}
.rate-scale{display:flex;align-items:center;gap:8px;color:#52657b;font-size:13px;margin-top:16px}
.rate-scale span{margin-left:auto}.rate-scale i{width:120px;height:9px;border-radius:6px;background:linear-gradient(90deg,#fff7dc,#f56232)}
.monthly td[data-tone=bad]{color:#311007;background:rgb(calc(255 - 10 * var(--strength)),calc(247 - 149 * var(--strength)),calc(220 - 170 * var(--strength)))}
.monthly td,.monthly th{white-space:nowrap;min-width:0}
@media(max-width:640px){.rate-scale{font-size:12px;gap:5px}.rate-scale i{width:15%}
.monthly .table td,.monthly .table th{font-size:12px;padding:8px 5px}.monthly th{white-space:normal}}
.tuning{position:relative;min-width:0}
.csv-hint{margin:8px 0;color:#435d77;font-size:13px}.csv-hint code{user-select:all;white-space:normal;color:#075e55;overflow-wrap:anywhere}
.trial-head,.trial-stats,.scatter figcaption,.chart-foot{display:flex;align-items:center;flex-wrap:wrap;justify-content:space-between;gap:8px 16px}
.trial-stats{gap:7px;color:#415d75}.trial-stats b{color:#123b5c;font-size:18px}
.trial-head .tabs,.criteria{margin:0}.trial-tabs button:disabled{color:#748493;background:#f6f8fa;cursor:default}
.criteria summary{list-style:none;font:bold 14px/18px Georgia,serif;color:#1d6080;
  width:20px;height:20px;border:1px solid #88a9bd;background:#f2f8fc;border-radius:50%;text-align:center}
.criteria summary::-webkit-details-marker{display:none}
.criteria[open] summary,.criteria summary:hover{background:#135374;color:#fff}
.criteria>div{position:absolute;z-index:5;left:0;max-width:100%;margin-top:8px;padding:17px 20px;border-radius:10px;
  background:white;border:1px solid #c6d8e7;box-shadow:0 8px 30px #18395526;color:#3c576c;font-size:14px}
.criteria ol{margin:7px 0;padding-left:1.5em}.criteria strong{color:#104b61}
.trial-info{font-size:13px;color:#496279;margin:12px 0 0;line-height:1.85}
.trial-info[open] summary{margin-bottom:6px}.trial-info summary{font-size:13px;font-weight:500}
.trial-info ul{margin:5px 0;padding-left:20px}
.trial-warning{font-size:14px;color:#934322;margin-top:10px}
.scatter{--dot:#117a71;--ring:#a3dbd2;background:linear-gradient(#f8fbfd,#f4f8fb);padding:16px 23px 12px}
.scatter[data-status=fail]{--dot:#b15829;--ring:#f1c29a}
.scatter figcaption{margin-bottom:0}.scatter figcaption small{font-weight:450}
.axes{position:relative;margin:22px 23px 28px 57px;height:234px}
.xtick,.ytick{position:absolute;pointer-events:none}
.xtick{top:0;height:100%;border-left:1px dashed #dbe6ed}
.ytick{left:0;width:100%;border-bottom:1px solid #dbe6ed}
.axes small{position:absolute;font-size:12px;font-variant-numeric:tabular-nums}
.xtick small{top:100%;margin-top:4px;transform:translateX(-50%)}
.ytick small{right:100%;margin-right:10px;bottom:0;transform:translateY(50%)}
.axes .dot{position:absolute;transform:translate(-50%,50%);border:2px solid white;min-width:15px;height:15px;
  border-radius:50%;background:var(--dot);padding:0;box-shadow:0 0 0 1px var(--ring);font-size:12px;color:white;
  line-height:1;font-weight:650;transition:box-shadow .12s}
.axes .dot:not(:empty){width:28px;height:28px}
.axes .dot.recommended{box-shadow:0 0 0 2px #194b87,0 0 0 6px #194b871a;z-index:1}
.axes .dot:hover,.axes .dot[aria-pressed=true],.axes .dot:focus-visible{outline:0;box-shadow:0 0 0 2px #153e67,0 0 0 6px var(--ring);z-index:2}
.axes .dot.recommended{background:#174e91}
.axis-x{text-align:center;color:#3f596f;font-size:13px;margin:0 0 9px 34px}
.chart-foot{border-top:1px solid #dae6ee;padding-top:10px;font-size:13px;color:#53677b}
.point-count{color:#183f5b;font-weight:600}.scatter .reading{font-size:13px;color:#425e75;margin:6px 0 0}
.chart-foot span:first-child:before,.chart-foot b:before{content:"";display:inline-block;margin:0 6px 1px 1px;width:9px;height:9px;border-radius:50%;background:var(--dot)}
.chart-foot b{margin-left:20px;color:#174e91;font-weight:600}
.chart-foot b:before{background:#174e91;outline:1px solid #174e91;outline-offset:2px}
.tuning [role=tooltip]{position:absolute;z-index:3;background:#112f50;border-radius:7px;box-shadow:0 4px 9px #152e4725;pointer-events:none;color:white;font-size:13px;padding:8px 13px;max-width:100%;font-variant-numeric:tabular-nums}
.trial-nav,.overlap{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.trial-nav{margin-left:auto}.trial-nav button,.overlap button{font-size:13px;padding:3px 9px}
.trial-nav button:disabled{opacity:.48;cursor:default}.overlap{margin-top:12px;gap:4px}
.overlap small{margin-right:6px}.overlap button{color:#215477;font-size:12px;padding:2px 7px}
.overlap button[aria-pressed=true]{color:#fff;background:#195075;border-color:#195075}
.trial-nav button:not(:disabled):hover,.overlap button[aria-pressed=false]:hover{border-color:#13786d;color:#07665b}
@media(max-width:680px){.scatter{padding:12px}.axes{margin:18px 13px 26px 41px;height:195px}
.axes small{font-size:10px}.ytick small{margin-right:4px}.chart-foot,.axis-x{font-size:12px}
.xtick:nth-child(even) small{display:none}.axes .dot:not(:empty){width:23px;height:23px;font-size:11px}
.trial-nav{margin-left:0;width:100%}.trial-label{gap:6px}.trial-nav button:last-child{margin-left:auto}}
.trial-detail{background:#f5f9fd;border:1px solid #d7e5f3;border-radius:12px;padding:16px 20px;margin:14px 0 0}
.trial-detail table{background:white}.trial-label{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.trial-label strong{color:#164669}.trial-label span{border-radius:6px;background:#e4effe;color:#244f84;font-size:12px;padding:4px 10px}
.trial-label span.pass{background:#dff3ee;color:#0c695f}.trial-label span.fail{background:#fce7db;color:#8d4112}
.trial-grid{display:grid;grid-template-columns:minmax(0,1.04fr) minmax(0,1fr);gap:22px}
.trial-grid h4{margin:16px 0 8px}.trial-grid>div{min-width:0;display:flex;flex-direction:column}
.trial-grid .table{margin:0;display:flex;flex:1}.trial-grid table{align-self:stretch}
.trial-grid td,.trial-grid th{vertical-align:middle}.trial-detail>.note,.trial-grid .note{margin-bottom:0}
.trial-grid td,.trial-grid th{min-width:0;padding:9px 11px;font-size:13px;text-align:right;white-space:nowrap}
.trial-grid th:first-child{text-align:left}.trial-grid tbody th{font-weight:500;background:transparent;border-top:1px solid #e0e8f1}
.trial-grid td.metric{text-align:right;font-weight:600}.trial-grid dl{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 16px;margin:0;background:#fff;border:1px solid #dbe7ee;border-radius:9px;padding:0 13px}
.trial-grid dl div{display:flex;align-items:baseline;justify-content:space-between;gap:5px 9px;flex-wrap:wrap;border-bottom:1px solid #edf1f5;padding:9px 0;overflow-wrap:anywhere}
.trial-grid dl div:nth-last-child(-n+2){border-bottom:0}
.trial-grid dt{color:#466079;font-size:13px}.trial-grid dd{margin:0;font-size:13px;color:#0a625b;font-weight:650}
.trial-grid .request{margin-top:12px;padding:11px 13px;display:flex;flex:1;flex-direction:column}
.trial-grid textarea{font-size:12px;line-height:1.55;padding:8px;flex:auto;min-height:9em;resize:none}
.trial-grid .request-head{font-size:14px}.trial-grid .request-head button{font-size:13px}
@media(max-width:1080px){.trial-grid{grid-template-columns:minmax(0,1fr);gap:0}}
@media(max-width:560px){.trial-grid dl{grid-template-columns:1fr}.trial-grid td,.trial-grid th{padding:8px 5px;font-size:12px}
.trial-grid td:first-child,.trial-grid th:first-child{white-space:normal;min-width:6em}.trial-grid dl div{padding:6px 0}
.request{padding:12px}.request-head{gap:6px}.request-head button{padding:5px 8px;font-size:13px}}
.model-params{margin-top:18px}.model-params summary{font-size:16px}.model-params td:first-child{color:#1a5771}
.model-params td:nth-child(2){color:#086857;font-weight:650;font-variant-numeric:tabular-nums}
.model-params td:nth-child(3){width:62%;min-width:19em;line-height:1.65}
.model-params td:first-child,.model-params td:nth-child(2){min-width:8em}
.ai{border-color:#cedfdf;background:#fff}.ai h2{color:#123951}
.insights{counter-reset:topic}.insights>div{--accent:#215581}
.insights>div+div{margin-top:22px;padding-top:20px;border-top:1px solid #e2eaf0}
.insights h3{margin:0;color:var(--accent);font-size:17px;line-height:1.5;letter-spacing:.035em;break-after:avoid}
.insights>div:not(.conclusion) h3:before{counter-increment:topic;content:counter(topic,decimal-leading-zero);
  font-size:13px;font-weight:600;margin-right:11px;letter-spacing:.06em;vertical-align:2px}
.insights p,.ai>p{max-width:64em;line-height:1.85;font-size:15px;color:#3b5064;margin:12px 0 0;break-inside:avoid}
.insights p strong{display:block;font-size:16px;color:#152f49;line-height:1.6;margin-bottom:3px}
.insights .conclusion{padding:17px 22px;background:linear-gradient(105deg,#e5f6f2,#f3f8fd);border-radius:10px}
.insights .conclusion h3{color:#09675c;font-size:13px;letter-spacing:.12em}
.insights .conclusion p{margin-top:4px;color:#23485a}.insights .conclusion strong{font-size:19px;color:#104840}
.insights .conclusion+div{border:0;padding-top:0}
.insights .risk{--accent:#9e491e}.insights .next{--accent:#09675c}
@media(max-width:660px){.insights .conclusion{padding:14px}.insights .conclusion strong{font-size:17px}
.insights p,.ai>p{font-size:14px}.insights p strong{font-size:15px}.insights>div+div{margin-top:17px;padding-top:16px}}
@media(max-width:680px){.trial-detail{padding:13px}.tuning [role=tooltip]{font-size:11px}
.model-params tr{display:grid;grid-template-columns:minmax(0,1fr) auto}.model-params thead{display:none}
.model-params td:nth-child(n){width:auto;min-width:0;padding:8px 10px;font-size:13px;white-space:normal}
.model-params td:nth-child(3){grid-column:1/-1;border-top:none;padding-top:0}
.model-params td:nth-child(3):before{content:"AI 解读（仅供参考）　";color:#0e7267;font-size:12px}}
@media print{.tuning [role=tooltip],.trial-label button,.overlap,.criteria,.trial-grid .request{display:none!important}
.js .tuning .scatter.interactive{display:block!important;print-color-adjust:exact}}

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
    "data_quality_report.xls": "样本完整性、重复记录和字段统计汇总表", "qa_missing_sta.csv": "逐字段缺失数量及缺失率",
    "qa_num_sta.csv": "数值特征分布、分位数与离散程度",
    "qa_cat_sta.csv": "类别特征取值数量、主要类别及占比",
    "qa_con_sta.csv": "逐字段不同取值数量与取值集中度",
    "qa_dup_sta.csv": "客户标识去重计数与重复次数",
    "qa_cross_default_sta.csv": "渠道与月份交叉统计的样本量及违约率",
    "score_preview.json": "本轮离线试算所用的对数赔率与样本计数，已内嵌于评估报告",
    "df_dev_retrain.csv": "训练集复现验证样本与预测结果",
    "df_oot_retrain.csv": "主评估集复现验证样本与预测结果",
    "df_psi_retrain.csv": "稳定性对照集复现验证样本与预测结果",
    "test_pred_100.csv": "部署核验用的预测结果样例",
    "test_pred_5.json": "接口核验用的预测请求样例",
    "use_fea_list.csv": "部署核验所需的特征及输入顺序",
    "retrain_code.py": "复现训练和预测结果的验证脚本",
    "retrain_validationRes.xlsx": "原模型与复现模型的预测一致性检查",
    "model.pkl": "训练完成的模型对象，供评估程序加载",
    "model.pmml": "跨平台评分使用的模型交换文件",
    "qa_default_sta.csv": "全量、渠道与月份的样本数和违约率", "target_stats_report.csv": "切分后各数据集的月度样本量和好坏标签分布",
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
    if name.endswith("_auc_ks.csv"):
        return "分数据集及渠道的 AUC、KS 和样本量"
    if name.endswith("_lift_res.csv"):
        return "分箱提升明细"
    return {".csv": "统计明细", ".xlsx": "工作簿", ".xls": "工作簿", ".json": "结构化结果",
            ".pmml": "模型交换文件", ".pkl": "序列化文件", ".png": "分析图",
            ".parquet": "数据文件"}.get(Path(name).suffix.lower(), "环节输出文件")


def file_views(root, stage, record, sample):
    rows = []

    def add(path, description):
        rows.append({"文件名称": Path(path).name, "中文用途": description, "存放路径": path})

    for ext, label in (("html", "离线图文报告"), ("md", "结构化文字报告"), ("json", "原始统计结果")):
        add("results/" + stage + "." + ext, label)
    artifacts = dict(record.get("artifacts", {}))
    for name, stamp in sorted(artifacts.items()):
        if stage == "model_eval" and not name.startswith("outputs/model_eval/"):
            continue
        path = within(root, name)
        if path.is_file() and file_stamp(path) == stamp:
            add(name, purpose(path.name))
    hint = "模拟路径，仅示意文件用途。" if sample else "以下为沙箱项目内的相对路径。可在对话中按文件名获取需要的文件。"
    if stage == "model_eval" and any(r["文件名称"] == "score_preview.json" for r in rows):
        hint += " 评估报告内嵌试算统计，单样本分组可能透露标签，请按项目数据权限保管。"
    return len(rows), markdown(rows), '<p class="note">' + hint + '</p>' + html_table(*table_rows(rows))


def analysis_views(text):
    labels = ("总结", "关键发现", "数据质量评估", "异常识别", "风险提示", "后续建议")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    entries = [line.split("：", 1) for line in lines]
    if all(len(pair) == 2 and pair[0] in labels for pair in entries) and entries:
        blocks, md = [], []
        for label in labels:
            points = [value.strip() for key, value in entries if key == label and value.strip()]
            if not points:
                continue
            md.append("### " + label)
            lines = []
            for value in points:
                title, sep, detail = value.partition("｜")
                if sep and title.strip() and detail.strip():
                    lines.append("<p><strong>" + cell(title.strip()) + "</strong>" + cell(detail.strip()) + "</p>")
                    md.append("- **" + md_text(title.strip()) + "**　" + md_text(detail.strip()))
                else:
                    lines.append("<p>" + cell(value) + "</p>")
                    md.append("- " + md_text(value))
            style = {"总结": "conclusion", "风险提示": "risk", "后续建议": "next"}.get(label, "topic")
            blocks.append(f'<div class="{style}"><h3>{label}</h3>{"".join(lines)}</div>')
        if blocks:
            return "\n\n".join(md), '<div class="insights">' + "".join(blocks) + '</div>'
    return md_text(text), '<p>' + cell(text) + '</p>'


def score_controls(root, record, ref, settings):
    """Embed only signed-off, project-local aggregates. No report links to local files."""
    if not ref:
        return '<p class="note">本次未保存转分试算数据，仅展示正式结果。</p>'
    try:
        rel = ref["path"]
        if not re.fullmatch(r"outputs/model_eval/(?:LightGBM|Autogluon/[^/\\]+)/outputs/score_preview\.json", rel):
            raise ValueError("invalid path")
        src = within(root, rel)
        if record.get("artifacts", {}).get(rel) != file_stamp(src):
            raise ValueError("stale preview")
        raw = src.read_bytes()
        if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
            raise ValueError("preview mismatch")
        payload = json.loads(raw)
        groups, primary = payload["datasets"], payload["primary"]
        if payload["version"] != 1 or primary not in groups:
            raise ValueError("invalid primary")
        options, blocks = [], []
        for i, (name, rows) in enumerate(groups.items()):
            if not rows or not isinstance(rows, list):
                raise ValueError("invalid observations")
            prev = -math.inf
            for z, n, bad in rows:
                if not (type(z) in (int, float) and math.isfinite(z) and z >= prev and
                        type(n) is int and n > 0 and type(bad) is int and 0 <= bad <= n):
                    raise ValueError("invalid counts")
                prev = z
            opt = " selected" if name == primary else ""
            options.append(f'<option value="{i}"{opt}>{cell(name)}{" · 主评估集" if opt else ""}</option>')
            encoded = json.dumps(rows, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            blocks.append(f'<script type="application/json" id="scores-{i}">{encoded}</script>')
        controls = []
        for name, label, low, high, step in (
                ("p0", "基准分 p0", 0, 1000, 1), ("pdo", "赔率翻倍分数 PDO", 1, 200, 1),
                ("theta", "基准好坏赔率 θ", .1, 50, .1)):
            value = settings[name]
            if not math.isfinite(value) or (name != "p0" and value <= 0):
                raise ValueError("invalid settings")
            limit = "" if name == "p0" else (' min="1"' if name == "pdo" else "")
            controls.append(f'<div><label for="{name}">{label}</label>'
                            f'<input type="number" id="{name}" step="{step if step == 1 else "any"}" value="{value}"{limit}>'
                            f'<input type="range" min="{min(low, value)}" max="{max(high, value)}" step="{step}"'
                            f' value="{value}" aria-label="{label}滑块" data-slider="{name}"></div>')
        cuts = ", ".join(str(x) for x in settings.get("cut_points") or [])
    except (TypeError, AttributeError, ValueError, OSError, TaskError, KeyError, OverflowError):
        return '<p class="note">本轮试算数据未通过核对，仅展示正式结果。请在原项目核实文件。</p>'

    return f"""<div class="simulator interactive">
<form id="score-controls" autocomplete="off" novalidate>
<div class="toolhead"><label for="dataset">试算数据集</label><select id="dataset">{''.join(options)}</select>
<button type="reset">恢复正式参数</button></div>
<div class="knobs">{''.join(controls)}</div>
<label for="cuts">分数切分点</label>
<input id="cuts" value="{cell(cuts)}" placeholder="留空按当前数据集自动等距分为十箱">
<small>至少两个边界，用逗号分隔，左开右闭。留空自动分箱。试算保留空箱，正式结果可能省略空箱。滑块范围外可直接输入。</small>
</form>
<p role="status" id="score-state">当前为正式结果。调整参数仅更新下方试算，不会改写配置、模型或其他指标。</p>
<div id="trial" hidden></div>
{''.join(blocks)}</div><noscript><p>当前浏览器未启用脚本，以下为正式评估结果。</p></noscript>"""


def overview_html(stage, data, record):
    intro, result, evidence = overview(stage, data)
    main = f"<strong>{cell(result)}</strong>" if result else ""
    lines = (record.get("ai_analysis") or "").splitlines()
    conclusion = next((line.strip()[3:].strip() for line in lines if line.strip().startswith("总结：")), "")
    opinion = ""
    if conclusion:
        opinion = '<p class="judgment"><b>AI 判断 · 仅供参考</b>' + cell(conclusion.replace("｜", "。", 1)) + '</p>'
    return ('<section class="overview"><h2>报告概览</h2><p>' + cell(intro) + main + cell(evidence)
            + '</p>' + opinion + '</section>')


def render(root, stage, data, record, sample=False):
    title = data["报告标题"]
    meta = [Path(root).name, STAGE_NAMES[stage]]
    if record.get("completed_at") is not None:
        dt = datetime.fromtimestamp(record["completed_at"], timezone.utc).astimezone()
        meta.append(dt.isoformat(sep=" ", timespec="seconds"))
    duration = elapsed_hms(record)
    if duration:
        meta.append("用时 " + duration)
    subtitle = "　·　".join(meta)
    config_md, config_html = settings_tables(stage, data.get("settings"))
    md = ["# " + md_text(title), md_text(subtitle), "<details><summary>本次执行参数</summary>",
          config_md, "</details>"]
    number = STAGE_IDS.index(stage) + 1
    banner = "模拟数据 · 仅供演示" if sample else "风控建模"
    explanation = '<p class="note">' + cell(data["报告说明"]) + '</p>' if data.get("报告说明") else ""
    body = ['<header><div class="eyebrow"><strong>%s</strong><b>%02d / 05</b></div>'
            '<h1>%s</h1><small>%s</small></header>' % (banner, number, cell(title), cell(subtitle)),
            overview_html(stage, data, record),
            '<details class="trace"><summary>本次执行参数</summary>' + explanation + config_html + '</details>']
    preview_ref = data.get("转分试算")
    params = model_parameters(data) if stage == "model_train" else {}
    tuning = data.get("超参数寻优信息") or {}
    recommended = tuning.get("推荐试验编号") if isinstance(tuning, dict) else None
    if type(recommended) is not int or recommended < 0:
        recommended = None
    notes = record.get("parameter_notes") or {}
    data = display_data(data)
    if stage == "model_train":
        group_training_settings(data)
    if stage == "feature_select":
        stats = data.pop("统计分析", {}) or {}
        review = data.pop("筛选复核", {}) or {}
        merged = selection_summary(stats, review, bool((data.get("特征详情") or {}).get("IV值TOP10特征")))
        if merged:
            data["筛选统计与复核"] = merged
    order = ("报告说明",) + SECTIONS[stage] + tuple(data)
    if stage == "model_eval" and not data.get("分箱排序") and not data.get("分箱说明"):
        data["分箱说明"] = "本次结果未提供可用的各集分箱计数，无法展示累计 Lift。"
    for key in dict.fromkeys(order):
        if key in ("报告标题", "settings") or key not in data:
            continue
        value = data[key]
        if key == "报告说明":
            md.append(md_text(value))
            continue
        label = {"leaderboard": "验证集模型排名（leaderboard）", "等频十分箱结果分析": "概率等频十分箱",
                 "模型性能指标": "最终模型性能指标" if params else "模型性能指标"}.get(key, key)
        if key == "模型性能指标" and isinstance(value, dict) and tuning:
            chosen = "本次备选模型" if "选解提示" in value or tuning.get("可行解数") == 0 else "本次推荐模型"
            source = f"试验 {recommended}" if recommended is not None else "未记录试验编号"
            label = f"{chosen} · {source} · 最终模型性能指标"
        if key == "分箱排序" and isinstance(value, dict):
            text, content = ranking_views(value)
        else:
            # Full bin series remain in the result JSON, and in the HTML as linked plots.
            summary = {k: v for k, v in value.items() if k != "单变量分箱"} if isinstance(value, dict) else value
            if key == "超参数寻优信息" and isinstance(summary, dict):
                trials = summary.pop("寻优KS", None)
                if trials:
                    if len(trials) != summary.get("完成试验数"):
                        summary["KS 曲线记录数"] = len(trials)
                    summary["逐轮明细"] = "在 HTML 中点选展示的试验，或按编号查看本次结果 JSON。完整寻优 CSV 需在重训前按需下载。"
            text = markdown(summary, 3)
            if key == "模型训练设置":
                content = '<div class="train-setup">' + html_body(value, 3, (key,)) + '</div>'
            elif key == "超参数寻优信息" and isinstance(value, dict):
                meta = {k: v for k, v in value.items() if k not in ("寻优KS", "推荐试验编号", "完成试验数", "可行解数")}
                path = TRIALS_CSV
                csv_hint = ""
                if (path in (record.get("artifacts") or {}) and within(root, path).is_file()
                        and file_stamp(within(root, path)) == record["artifacts"][path]):
                    token = record.get("launch_token")
                    ref = f'项目「{cell(Path(root).name)}」训练任务 {cell(token)} 的' if token else '本次模型训练的'
                    csv_hint = ('<p class="csv-hint">完整记录仅保留到下次训练开始。需要留存时，请在重训前发送'
                                f' <code>帮我下载{ref}完整寻优记录 optuna_trials.csv</code></p>')
                content = tuning_view(value.get("寻优KS") or [], data.get("settings") or {}, recommended, tuning,
                                      csv_hint, (Path(root) / "data/model_train_spec_lightgbm.json").is_file())
                if meta:
                    content += html_body(meta, 3, (key,))
            elif key == "筛选统计与复核":
                content = html_body(value, 3, (key,))
                if review.get("入选边界"):
                    content += '<p class="note">筛选使用原始值。表中指标最多保留三位小数，接近阈值时请核对原始明细。</p>'
            elif key == "模型性能指标" and params:
                perf = {k: v for k, v in value.items() if k != "模型关键参数"}
                content = html_body(perf, 3, (key,)) + parameter_view(params, notes)
                if notes:
                    text += "\n\n### 关键参数 AI 解读（仅供参考）\n\n" + markdown(notes, 4)
            elif key == "模型稳定性评估":
                content = stability_view(value)
            else:
                content = html_body(value, 3, (key,))
            if key == "等频十分箱结果分析":
                content = ('<p class="note">按最终模型的预测违约概率从高到低分组，首箱风险最高。'
                           '预测概率并列时，实际箱数和各箱占比可能不同。</p>') + content
            if key == "分数转换结果":
                tools = score_controls(root, record, preview_ref, data.get("settings", {}))
                content = tools + '<div id="official">' + content + '</div>'
                if 'id="score-controls"' in tools:
                    content += '<div id="instruction" hidden></div>'
            elif key == "分渠道模型效果":
                content = '<p class="note">按本次主评估集 KS 降序排列，缺失值置于末尾。</p>' + content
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
    content = "".join(body)
    script = ""
    if any(tag in content for tag in ('class="switcher', 'importance switcher', 'id="score-controls"', 'id="trial-data"')):
        js = Path(__file__).with_name("report_interactions.js").read_text(encoding="utf-8")
        base, _, other = js.partition("// Trial details")
        tuning, _, scores = other.partition("// Score preview")
        js = base + (tuning if 'id="trial-data"' in content else "") + (scores if 'id="score-controls"' in content else "")
        script = '<script type="text/javascript">' + js + '</script>'
    page = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1"><title>' + cell(title) +
            '</title><style>' + STYLE + '</style></head><body><main>' + content + '</main>' + script + '</body></html>')
    return {"md": "\n\n".join(md) + "\n", "html": page}


def generate(root, stage, analysis=None, status=None, expected_html_sha256=None, parameter_notes=None):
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
        if parameter_notes is not None:
            record["parameter_notes"] = checked_notes(stage, data, parameter_notes)
    documents = render(root, stage, data, record)
    if (expected_html_sha256 is not None and
            hashlib.sha256(documents["html"].encode("utf-8")).hexdigest() != expected_html_sha256):
        raise ValueError("当前报告与已交付内容不一致，保留原报告")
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


def supplement(root, items, archive_task=None):
    """Run under the same project lock as execution, after the queue releases it."""
    if archive_task is not None:
        items = [{"stage": s} for s in delivery_stages(root, archive_task)]
        if not items:
            raise TaskError("report_not_ready", "本次任务尚无可归档报告")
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
            if archive_task is not None:
                item = delivery_record(root, archive_task, stage, record, statuses[stage])
                # Replays after a partial archive must not rewrite successful stages.
                archived = within(root, "results/" + stage + ".html")
                if (record.get("ai_analysis") == item["analysis"]
                        and hashlib.sha256(archived.read_bytes()).hexdigest() == item["sha256"]):
                    written.append(stage)
                    continue
            if (record.get("workdir") != str(root) or item.get("workdir", str(root)) != str(root)
                    or record.get("stage") != stage or not record.get("result_sha256")
                    or record["result_sha256"] != item.get("result_sha256")
                    or not record.get("completed_ns") or str(record["completed_ns"]) != str(item.get("completed_ns"))
                    or ("launch_token" in item and record.get("launch_token") != item["launch_token"])):
                raise TaskError("analysis_mismatch", "项目、环节或执行记录与当前结果不符，未写入分析")
            analysis = item.get("analysis")
            if not isinstance(analysis, str) or not analysis.strip():
                raise ValueError("分析须为非空纯文本")
            expected = item["sha256"] if archive_task is not None else None
            generate(root, stage, analysis, statuses[stage], expected_html_sha256=expected,
                     parameter_notes=item.get("parameter_notes"))
            written.append(stage)
        except (TaskError, OSError, ValueError, KeyError) as exc:
            errors.append({"stage": stage, "error_kind": getattr(exc, "kind", "report_failed"), "error": str(exc)})
    return {"ok": not errors, "written": written, "errors": errors}


def delivery_stages(root, task_id):
    task = read_record(within(root, "logs/task.json"))
    if (not isinstance(task_id, str) or not task_id.isascii() or not task_id.isalnum()
            or task.get("launch_token") != task_id):
        raise TaskError("task_changed", "当前项目任务已变化，请重新获取状态")
    stages = task.get("ready")
    if (not isinstance(stages, list) or stages != [s for s in STAGE_IDS if s in stages]
            or not isinstance(task.get("stages"), list) or stages != task["stages"][:len(stages)]):
        raise TaskError("invalid_queue", "本次任务报告队列无效")
    return stages


def delivery_record(root, task_id, stage, record, status, request=None):
    """Publish an immutable copy outside the worker's inputs, outputs and receipts."""
    reports = record.get("reports", {})
    if (status["state"] != "succeeded" or status.get("report_error")
            or not isinstance(reports, dict) or not all(reports.get(k) for k in ("md", "html"))
            or record.get("stage") != stage or record.get("workdir") != str(root)
            or record.get("launch_token") != task_id or not record.get("completed_ns")):
        raise TaskError("result_not_current", "仅可交付本次任务已生成的有效报告")
    identity = dict(workdir=str(root), stage=stage, launch_token=task_id,
                    completed_ns=str(record["completed_ns"]), result_sha256=record["result_sha256"])
    if request is not None and any(request.get(k) != v for k, v in identity.items()):
        raise TaskError("analysis_mismatch", "项目、环节或执行记录与当前结果不符")
    folder = within(root, "results/.delivery/" + task_id + "/" + stage)
    page = within(root, folder / (stage + ".html"))
    manifest = within(root, folder / "analysis.json")
    reused = folder.exists()
    if not reused:
        analysis = request.get("analysis") if request else None
        if not isinstance(analysis, str) or not analysis.strip():
            raise TaskError("delivery_missing", "尚无本次成品，首次交付须提供 AI 分析原文")
        raw = result_path(root, stage).read_bytes()
        if hashlib.sha256(raw).hexdigest() != identity["result_sha256"]:
            raise TaskError("result_not_current", "环节结果已变化，未导出报告")
        data = json.loads(raw)
        notes = checked_notes(stage, data, request.get("parameter_notes"), required=True)
        enriched = dict(record, ai_analysis=analysis, parameter_notes=notes)
        content = render(root, stage, data, enriched)["html"].encode("utf-8")
        folder.parent.mkdir(parents=True, exist_ok=True)
        # A same-filesystem rename exposes both files together. A competing
        # exporter can only reuse the winner, never replace its nonempty folder.
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            draft = Path(tmp) / "report"
            draft.mkdir()
            (draft / page.name).write_bytes(content)
            metadata = dict(identity, analysis=analysis, sha256=hashlib.sha256(content).hexdigest(),
                            analysis_sha256=analysis_digest(analysis, notes))
            if notes:
                metadata["parameter_notes"] = notes
            if stage == "data_analysis":
                try:
                    overview = quality_svg(data)
                    if overview:
                        chart_path = draft / "overview.svg"
                        chart_path.write_text(overview, encoding="utf-8")
                        metadata["overview_sha256"] = hashlib.sha256(chart_path.read_bytes()).hexdigest()
                except Exception:
                    # An optional chat preview must never prevent HTML delivery.
                    metadata["overview_error"] = "概览图生成失败"
            save_json(draft / manifest.name, metadata)
            if stage not in delivery_stages(root, task_id):
                raise TaskError("report_not_ready", "本次任务未生成该环节报告")
            try:
                draft.rename(folder)
            except OSError:
                if not folder.is_dir():
                    raise
                reused = True
    saved = read_record(within(root, manifest))
    if (any(saved.get(k) != v for k, v in identity.items())
            or not isinstance(saved.get("analysis"), str) or not saved["analysis"].strip()
            or analysis_digest(saved["analysis"], saved.get("parameter_notes")) != saved.get("analysis_sha256")
            or (request and "parameter_notes" in request and request["parameter_notes"] != saved.get("parameter_notes", {}))
            or (request is not None and request.get("analysis", saved["analysis"]) != saved["analysis"])):
        raise TaskError("analysis_mismatch", "本次交付标识或解读与已保存的成品不符")
    contents = within(root, page).read_bytes()
    if not contents or hashlib.sha256(contents).hexdigest() != saved.get("sha256"):
        raise TaskError("delivery_changed", "已保存的交付文件校验失败")
    return dict(saved, html=str(page), bytes=len(contents), reused=reused)


def deliver(root, request):
    if not isinstance(request, dict) or request.get("stage") not in STAGE_IDS:
        raise ValueError("请提供单个已完成环节的分析对象")
    stage, task_id = request["stage"], request.get("launch_token")
    if stage not in delivery_stages(root, task_id):
        raise TaskError("report_not_ready", "本次任务未生成该环节报告")
    record = read_record(receipt_path(root, stage))
    item = delivery_record(root, task_id, stage, record, stage_statuses(root)[stage], request)
    raw = result_path(root, stage).read_bytes()
    if (stage not in delivery_stages(root, task_id) or record != read_record(receipt_path(root, stage))
            or hashlib.sha256(raw).hexdigest() != item["result_sha256"]):
        raise TaskError("result_not_current", "执行记录已变化，请核对当前任务")
    result = dict(ok=True, task_id=task_id, stage=stage, html=item["html"], bytes=item["bytes"],
                  sha256=item["sha256"], reused=item["reused"],
                  chat_markdown=chat_markdown(root, stage, json.loads(raw), record))
    if record.get("completed_at") is not None:
        stamp = datetime.fromtimestamp(record["completed_at"], timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
        result["local_filename"] = f"{STAGE_IDS.index(stage)+1:02d}_{STAGE_NAMES[stage]}_{stamp}.html"
    if item["reused"] and "analysis" not in request:
        result["analysis"] = item["analysis"]
        if item.get("parameter_notes"):
            result["parameter_notes"] = item["parameter_notes"]
    if stage == "data_analysis" and item.get("overview_sha256"):
        try:
            path = within(root, Path(item["html"]).with_name("overview.svg"))
            svg = path.read_bytes()
            if not svg or hashlib.sha256(svg).hexdigest() != item["overview_sha256"]:
                raise ValueError("概览图内容有变化")
            result.update(overview_svg=str(path), overview_bytes=len(svg), overview_sha256=item["overview_sha256"])
        except (TaskError, OSError, ValueError):
            result["overview_error"] = "概览图校验失败"
    elif item.get("overview_error"):
        result["overview_error"] = item["overview_error"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-w", "--workdir")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--stage", choices=STAGE_IDS)
    action.add_argument("--analysis", choices=["-"], help="从标准输入读取已完成环节的 JSON 解读数组")
    action.add_argument("--deliver", choices=["-"], help="从标准输入读取单环节解读并导出独立 HTML")
    action.add_argument("--archive", metavar="TASK_ID", help="任务释放锁后归档各环节交付报告")
    args = parser.parse_args()
    try:
        root = work_root(resolve_workdir(args.workdir))
        if args.deliver:
            emit(deliver(root, json.load(sys.stdin)))
        if args.analysis or args.archive is not None:
            items = json.load(sys.stdin) if args.analysis else None
            with mutation_lock(root):
                result = supplement(root, items, archive_task=args.archive)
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
