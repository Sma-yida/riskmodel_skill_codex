"""离线报告图形。只消费表格中的统计值，不访问业务样本，不加载外部资源。"""
from html import escape
from math import ceil, floor, isfinite, log10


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


def horizontal(rows, key, value, title, feature=False):
    result = series(rows, value)
    if not result or not max(result[0]):
        return ""
    peak = max(result[0])
    bars = []
    for row, number in zip(rows, result[0]):
        label = feature_label(row) if feature else row.get(key)
        if not label:
            return ""
        bars.append('<div class="bar"><span>%s</span><i><b style="width:%.4f%%"></b></i><strong>%s</strong></div>'
                    % (escape(str(label)), number / peak * 100, escape(str(row[value]))))
    return '<figure><figcaption>%s</figcaption>%s</figure>' % (escape(title), "".join(bars))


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


def plot(rows, key, title, first, second=None, lines=False):
    """柱线图使用左右独立刻度。两条 KS 曲线共用刻度。没有坏率的箱不连线。"""
    if not rows or any(row.get(key) in (None, "") for row in rows):
        return ""
    fields = [first, second] if second else [first]
    data = [series(rows, name, gaps=lines or name == second) for name in fields]
    if not all(data) or (lines and second and data[0][1] != data[1][1]):
        return ""
    peaks = [max(v for v in values if v is not None) for values, _ in data]
    if lines:
        peaks = [max(peaks)] * len(data)
    peaks = [axis_limit(p, unit) for p, (_, unit) in zip(peaks, data)]
    count = len(rows)
    labels = [str(r[key]) for r in rows]
    # Long interval names stay in the corresponding table. Indices preserve order.
    numbered = max(map(len, labels)) > 15
    if numbered:
        labels = [str(i + 1) for i in range(count)]
    slant = max(map(len, labels)) > 5 and count > 3
    dense = count > 24 and lines
    width = 820 if dense else max(475, count * (46 if key == "分箱" else 58) + 132)
    left, right, top, bottom = 68, width - 65, 20, 208
    step = (right - left) / count
    height = bottom + (96 if slant else 36)
    parts = ['<figure><figcaption>%s</figcaption><div class="legend">' % escape(title)]
    for i, field in enumerate(fields):
        side = "" if lines or not second else (" · 左轴" if not i else " · 右轴")
        parts.append('<span class="s%d">%s%s</span>' % (i, escape(field), side))
    parts.append('</div><div class="plot"><svg viewBox="0 0 %d %d" role="img" aria-label="%s" style="min-width:%dpx">'
                 % (width, height, escape(title), width * (.72 if key == "分箱" else .83)))
    for i in range(5):
        y = bottom - (bottom - top) * i / 4
        parts.append(f'<path d="M{left} {y}H{right}" stroke="#dce5ef"/>')
        for j in range(1 if lines else len(fields)):
            x, anchor = (left - 8, "end") if not j else (right + 8, "start")
            label = f"{peaks[j] * i / 4:g}" + data[j][1]
            parts.append(f'<text x="{x}" y="{y+4}" text-anchor="{anchor}">{label}</text>')
    for i, label in enumerate(labels):
        if dense and i % ceil(count / 10):
            continue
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
            if not lines and j == 0:
                parts.append(f'<rect x="{x-step*.285:.2f}" y="{y:.2f}" width="{step*.57:.2f}" height="{bottom-y:.2f}" rx="3" fill="#5492df">{tip}</rect>')
            else:
                point = f"{x:.2f} {y:.2f}"
                connect = key != "分箱" or ordered_bin(rows[i][key])
                if previous and connect:
                    parts.append(f'<path d="M{previous}L{point}" stroke="{color}" stroke-width="2.4" fill="none"/>')
                previous = point if connect else None
                if second and not lines and count <= 16 and key != "分箱":
                    label = escape(str(rows[i][fields[j]]))
                    parts.append(f'<text class="label" x="{x:.2f}" y="{y-10:.2f}" text-anchor="middle">{label}</text>')
                parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{2 if dense else 3.8}" fill="{color}" stroke="white">{tip}</circle>')
    axis = "横轴按明细表原始顺序编号。" if numbered else ""
    if key == "分箱" and not all(ordered_bin(row[key]) for row in rows):
        axis += "特殊值或类别只比较各箱坏率，不判断变化趋势。"
    parts.append('</svg></div>' + ('<small>' + axis + '</small>' if axis else '') + '</figure>')
    return "".join(parts)


BARS = {
    ("违约率分析", "按渠道"): ("渠道", "违约率", "各渠道违约率"),
    ("特征分析", "缺失率TOP10特征"): ("特征名称", "缺失率", "缺失率排名 · 前 10"),
    ("数据集分布", "整体分布"): ("数据集", "样本量", "各数据集样本量"),
    ("特征筛选概览", "筛选过程"): ("步骤", "剩余特征数", "各步保留特征数"),
    ("特征详情", "IV值TOP10特征"): ("特征名称", "IV值", "特征 IV 排名 · 前 10"),
    ("模型性能指标", "数据集指标对比"): ("数据集", "KS值", "各数据集 KS"),
    ("leaderboard",): ("model", "score_val", "验证集模型得分"),
    ("模型效果评估",): ("数据集", "KS", "各数据集 KS"),
}


def chart(path, rows):
    if not rows:
        return ""
    if path == ("违约率分析", "按月份"):
        return plot(rows, "月份", "月度违约率趋势", "违约率", lines=True)
    if path == ("超参数寻优信息", "寻优KS"):
        return plot(rows, "试验编号", "寻优过程 · KS", "训练集KS", "测试集KS", lines=True)
    if path == ("分数转换结果", "分数分箱统计"):
        return plot(rows, "分数区间", "转分后各分数段表现", "样本占比", "坏率")
    if path == ("分数分箱统计",):
        return plot(rows, "评分区间", "评分卡分箱表现", "样本数", "坏样本率")
    if path == ("数据集分布", "整体分布") and "违约率" in rows[0]:
        return plot(rows, "数据集", "各数据集样本量与违约率", "样本量", "违约率")
    if path in BARS:
        key, value, title = BARS[path]
        if value == "KS值" and value not in rows[0]:
            value = "KS"
        return horizontal(rows, key, value, title, feature=key == "特征名称")
    return ""


def importance_panel(data):
    rows = data.get("特征重要性TOP15") or []
    if not rows:
        return '<p class="note">本次未取得非零重要性，无法绘制排名和单变量分箱。</p>'
    metric = data.get("重要性口径", "重要性占比")
    left = horizontal(rows[:15], "特征名称", "重要性占比", "重要性前 15 名 · " + metric, feature=True)
    if not left:
        return '<p class="note">缺少可比较的非零重要性，保留下方原始明细。</p>'
    right = []
    for row in rows[:2]:
        name = row.get("特征名称")
        bins = (data.get("单变量分箱") or {}).get(name)
        title = feature_label(row) + " · 单变量分箱"
        figure = plot(bins, "分箱", title, "样本数", "坏率") if bins else ""
        right.append(figure or '<p class="note">%s 缺少可用分箱统计，未绘图。</p>' % escape(str(name)))
    return '<div class="importance">' + left + '<div>' + "".join(right) + '</div></div>'
