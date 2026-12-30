"""离线报告图形。只消费表格中的统计值，不访问业务样本，不加载外部资源。"""
from html import escape
from math import floor, isfinite, log10
import json
import re


def display_number(value):
    """Format metrics only. Names, settings and bin boundaries stay verbatim."""
    text = str(value)
    if not re.fullmatch(r"[+-]?(?:[0-9]+\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?%?", text):
        return text
    unit = "%" if text.endswith("%") else ""
    raw = text.rstrip("%")
    if "." not in raw and "e" not in raw.lower():
        return text
    number = float(raw)
    if not isfinite(number):
        return "—"
    if 0 < abs(number) < .001:
        return ("<0.001" if number > 0 else ">−0.001") + unit
    return f"{number:.3f}".rstrip("0").rstrip(".") + unit


def numeric(value):
    s = str(value).strip()
    try:
        v = float(s[:-1] if s.endswith("%") else s)
        return v if isfinite(v) and v >= 0 else None
    except ValueError:
        return None


def series(rows, key, gaps=False):
    values = [row.get(key) for row in rows]
    units = {str(v).strip().endswith("%") for v in values if v is not None}
    if len(units) != 1 or any(numeric(v) is None and not (gaps and v is None) for v in values):
        return None
    return list(map(numeric, values)), "%" if True in units else ""


def feature_label(row):
    label = str(row.get("中文名称", "")).strip()
    if label.lower() in {"", "-", "未知", "nan", "null", "none", "无", "未提供"}:
        return str(row.get("特征名称", ""))
    return label


def axis_limit(peak, percent):
    if not peak:
        return 1 if percent else 4
    scale = 10 ** floor(log10(peak / 4))
    tick = next(t for t in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12) if t * scale >= peak / 4)
    return min(tick * scale * 4, 100) if percent and peak <= 100 else tick * scale * 4


def ordered_bin(label):
    """只连接有顺序的区间。特征筛选把缺失值单独放在 (-10000, -9999]。"""
    value = str(label).strip()
    if not (value.startswith(("(", "[")) and value.endswith((")", "]"))):
        return False
    try:
        interval = value[1:-1].replace("负无穷", "-inf").replace("正无穷", "inf")
        left, right = (float(v) for v in interval.split(","))
    except ValueError:
        return False
    return left < right and (left, right) != (-10000, -9999)


def trial_series(rows, tuning, recommended):
    """仅对报告候选分组排序。使用训练返回的达标状态和推荐编号，不重算选解。"""
    dataset = tuning.get("最终选解数据集")
    if not dataset:
        dataset = "oot_main" if any("oot_main" in (row.get("指标") or {}) for row in rows) else "test"
    completed = tuning.get("完成试验数")
    total = max(len(rows), completed if type(completed) is int else 0)
    stats = {"dataset": dataset, "passed": 0, "failed": 0, "invalid": total - len(rows),
             "duplicate": 0, "unknown": 0, "notes": []}

    def note(text):
        if total <= 60:
            stats["notes"].append(text)

    if stats["invalid"]:
        note(f'有 {stats["invalid"]} 轮缺少试验记录，无法核对编号。')

    valid = []
    for row in rows:
        number = row.get("试验编号")
        if type(number) is not int or number < 0:
            stats["invalid"] += 1
            note("试验编号缺失或无效。")
            continue
        metrics = row.get("指标") or {}
        train = row.get("训练集KS", (metrics.get("train") or {}).get("KS"))
        test = row.get("测试集KS", (metrics.get("test") or {}).get("KS"))
        score = test if dataset == "test" else (metrics.get(dataset) or {}).get("KS")
        errors = []
        for name, value in {"train": train, "test": test, dataset: score}.items():
            if type(value) not in (int, float) or not isfinite(value):
                errors.append(f"{name} KS 缺失或无效")
            elif value <= 0:
                errors.append(f"{name} KS 为 {value}")
        if errors:
            stats["invalid"] += 1
            note(f'试验 {number} 的 {"、".join(errors)}，未参与排名。')
            continue
        valid.append({**row, "训练集KS": train, "测试集KS": test, "选解KS": score, "选解KS差值": train - score})

    # 先处理推荐项，其余按编号升序，确保合并说明始终指向保留的编号。
    valid.sort(key=lambda r: (r["试验编号"] != recommended, r["试验编号"]))
    groups = {True: [], False: []}
    seen = {}
    for row in valid:
        number = row["试验编号"]
        # 缺失参数的历史记录无法判重。用未格式化的参数、指标和状态比对，避免同分误并。
        if row.get("参数"):
            key = json.dumps({k: v for k, v in row.items() if k != "试验编号"}, sort_keys=True, ensure_ascii=False)
            if key in seen:
                kept = seen[key]
                kept["出现次数"] = kept.get("出现次数", 1) + 1
                stats["duplicate"] += 1
                note(f'试验 {number} 与试验 {kept["试验编号"]} 参数、指标和状态相同，已合并。')
                continue
            seen[key] = row
        passed = row.get("满足选解条件")
        if type(passed) is not bool:
            stats["unknown"] += 1
            note(f"试验 {number} 的达标状态未知，未参与排名。")
            continue
        groups[passed].append(row)

    result = []
    for passed, name in ((True, "passed"), (False, "failed")):
        group = groups[passed]
        stats[name] = len(group)
        group.sort(key=lambda r: (-r["选解KS"], abs(r["选解KS差值"]), r["试验编号"]))
        selected = group[:30]
        for rank, row in enumerate(group, 1):
            row["组内排名"] = rank
            if rank > 30 and row["试验编号"] == recommended:
                selected[-1] = row
        result.extend(selected)
    return result, stats


def plot(rows, key, title, first, second=None):
    """柱线图使用左右独立刻度。没有坏率的箱不连线。"""
    if not rows or any(row.get(key) in (None, "") for row in rows):
        return ""
    fields = [first, second] if second else [first]
    data = [series(rows, name, gaps=name == second) for name in fields]
    if not all(data):
        return ""
    peaks = [max((v for v in values if v is not None), default=0) for values, _ in data]
    peaks = [axis_limit(p, unit) for p, (_, unit) in zip(peaks, data)]
    count = len(rows)
    labels = [str(r[key]) for r in rows]
    # Long interval names stay in the corresponding table. Indices preserve order.
    numbered = max(map(len, labels)) > 16
    if numbered:
        labels = [str(i + 1) for i in range(count)]
    slant = max(map(len, labels)) > 5 and count > 3
    width = max(520 if key == "分箱" else 690, count * (44 if key == "分箱" else 60) + 136)
    left, right, top, bottom = 68, width - 65, 20, 208
    step = (right - left) / count
    height = bottom + (min(158, 36 + max(map(len, labels)) * 6) if slant else 36)
    parts = ['<figure><figcaption>%s</figcaption><div class="legend">' % escape(title)]
    for i, field in enumerate(fields):
        side = "" if not second else (" · 左轴" if not i else " · 右轴")
        parts.append('<span class="s%d">%s%s</span>' % (i, escape(field), side))
    parts.append('</div><div class="plot"><svg viewBox="0 0 %d %d" role="img" aria-label="%s" style="min-width:%dpx">'
                 % (width, height, escape(title), width * (.75 if key == "分箱" else .78)))
    if width <= 760 and max(map(len, labels)) <= 11:
        parts[-1] = parts[-1].replace('<svg ', '<svg class="compact" ')
    for i in range(5):
        y = bottom - (bottom - top) * i / 4
        parts.append(f'<path d="M{left} {y}H{right}" stroke="#dce5ef"/>')
        for j in range(len(fields)):
            x, anchor = (left - 8, "end") if not j else (right + 8, "start")
            label = f"{peaks[j] * i / 4:g}" + data[j][1]
            parts.append(f'<text x="{x}" y="{y+4}" text-anchor="{anchor}">{label}</text>')
    for i, label in enumerate(labels):
        x = left + (i + .5) * step
        rotate, anchor = ("rotate(-43)", "end") if slant else ("", "middle")
        parts.append(f'<text transform="translate({x:.2f} {bottom+18}) {rotate}" text-anchor="{anchor}">{escape(label)}</text>')
    for j, (values, _) in enumerate(data):
        previous = None
        color = "#2368c9" if not j else "#cc5134"
        for i, val in enumerate(values):
            if val is None:
                previous = None
                continue
            x = left + (i + .5) * step
            y = bottom - (bottom - top) * (val / peaks[j])
            tip = '<title>%s · %s %s</title>' % tuple(escape(str(s)) for s in (rows[i][key], fields[j], rows[i][fields[j]]))
            if j == 0:
                parts.append(f'<rect x="{x-step*.285:.2f}" y="{y:.2f}" width="{step*.57:.2f}" height="{bottom-y:.2f}" rx="3" fill="#538bd8">{tip}</rect>')
            else:
                point = f"{x:.2f} {y:.2f}"
                connect = key != "分箱" or ordered_bin(rows[i][key])
                if previous and connect:
                    parts.append(f'<path d="M{previous}L{point}" stroke="{color}" stroke-width="2.4" fill="none"/>')
                previous = point if connect else None
                if second and not numbered and step >= 49 and count <= 16:
                    label = escape(display_number(rows[i][fields[j]]))
                    parts.append(f'<text class="label" x="{x:.2f}" y="{y-10:.2f}" text-anchor="middle">{label}</text>')
                parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.8" fill="{color}" stroke="white">{tip}</circle>')
    axis = "横轴按原顺序编号，悬停可查看完整名称。" if numbered else ""
    if key == "分箱" and not all(ordered_bin(row[key]) for row in rows):
        axis += "特殊值或类别只比较各箱坏率，不判断变化趋势。"
    parts.append('</svg></div>' + ('<small>' + axis + '</small>' if axis else '') + '</figure>')
    return "".join(parts)


def chart(path, rows):
    if not rows:
        return ""
    if path in (("违约率分析", "按渠道"), ("违约率分析", "按月份")):
        key = path[-1][1:]
        return plot(rows, key, key + "样本量与违约率", "样本总量", "违约率")
    if path == ("分数转换结果", "分数分箱统计"):
        return plot(rows, "分数区间", "转分后各分数段表现", "样本占比", "坏率")
    if path == ("分数分箱统计",):
        return plot(rows, "评分区间", "评分卡分箱表现", "样本数", "坏样本率")
    return ""


def quality_svg(data):
    """Optional one-canvas chat preview, never split the two series into separate calls."""
    stats = data.get("违约率分析") or {}
    blocks = []
    for key in ("按渠道", "按月份"):
        rows = stats.get(key) or []
        if len(rows) > 20:
            return ""
        figure = chart(("违约率分析", key), rows)
        if not figure:
            return ""
        svg = figure[figure.index("<svg "):figure.index("</svg>") + 6]
        svg = re.sub(r' style="min-width:\d+px"', "", svg)
        left = 16 + len(blocks) * 588
        blocks.append(f'<g transform="translate({left},12)">'
                      '<rect width="576" height="312" rx="14" fill="#f6f9fd"/>'
                      f'<text x="22" y="34" font-weight="bold" font-size="17">{key[1:]}分布</text>'
                      '<rect x="303" y="23" rx="2" width="14" height="10" fill="#538bd8"/>'
                      '<text x="324" y="33" font-size="13">样本量 · 左轴</text>'
                      '<path d="M429 28h16" stroke="#cc5134" stroke-width="3"/>'
                      '<text x="451" y="33" font-size="13">违约率 · 右轴</text>'
                      '<svg y="47" width="576" height="255" font-size="14" ' + svg[5:] + '</g>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1196 336" width="1196" height="336" '
            'font-family="system-ui,sans-serif" fill="#193958"><rect width="100%" height="100%" fill="white"/>'
            + "".join(blocks) + '</svg>')


def feature_figures(rows, bins):
    panels = []
    for index, row in enumerate(rows):
        label = feature_label(row)
        name = row.get("特征名称")
        stats = bins.get(name) or []
        figure = plot(stats, "分箱", label + " · 单变量分箱", "样本数", "坏率")
        if not figure:
            figure = '<p class="note">%s 缺少可用分箱，本轮未重新计算。</p>' % escape(label)
        caption = ('<small>字段名　%s</small>' % escape(str(name))) if name != label else ""
        panels.append(f'<div data-panel="{index}">{figure}{caption}</div>')
    return '<div class="binplots">' + "".join(panels) + '</div>'


def importance_panel(data):
    rows = (data.get("特征重要性TOP15") or [])[:15]
    values = series(rows, "重要性占比")
    if not values or not max(values[0]):
        return '<p class="note">本次没有可用的非零重要性，保留原始指标。</p>'
    peak = max(values[0])
    bars = []
    for i, (row, size) in enumerate(zip(rows, values[0])):
        bars.append('<button type="button" class="bar" data-pick="%d" title="%s">'
                    '<span>%s</span><i><b style="width:%.3f%%"></b></i><strong>%s</strong></button>'
                    % (i, escape(str(row.get("特征名称", ""))), escape(feature_label(row)),
                       size / peak * 100, escape(display_number(row["重要性占比"]))))
    metric = escape(str(data.get("重要性口径") or "重要性占比"))
    return ('<div class="importance switcher"><figure><figcaption>重要性前 %d 名 · %s</figcaption>'
            '<small class="interactive">选择特征查看分箱表现</small>%s</figure>%s</div>'
            % (len(rows), metric, "".join(bars), feature_figures(rows, data.get("单变量分箱") or {})))
