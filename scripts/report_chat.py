"""从已核验的本次结果直接生成 AIWork 客观摘要，解读由助手另行撰写。"""
from datetime import datetime
from html import escape
from math import isfinite
from pathlib import Path
import re

from common import STAGE_IDS, STAGE_NAMES


def md_text(value):
    text = escape(str(value if value is not None else "—"), quote=False)
    return re.sub(r"([\\|\x60*_\[\]])", r"\\\1", " ".join(text.splitlines()))


def chat_table(headers, rows):
    return "\n".join("| " + " | ".join(map(md_text, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *(rows or [["—"] * len(headers)])])


def number(value):
    try:
        n = float(value)
        return n if isfinite(n) else None
    except (TypeError, ValueError, OverflowError):
        return None


def count(value):
    n = number(value)
    return f"{n:,.0f}" if n is not None and n.is_integer() else "—"


def rate(value):
    s = str(value).strip()
    n = number(s.rstrip("%"))
    if n is None:
        return "—"
    return f"{n:.2f}%" if s.endswith("%") else f"{n:.2%}"


def metric(value):
    n = number(value)
    return f"{n:.3f}" if n is not None else "—"


def date_range(value):
    """不以设置值或月份首末日补写实际样本日期。"""
    if isinstance(value, dict):
        value = f"{value.get('开始日期')} 至 {value.get('结束日期')}"
    day = r"(\d{4})[-./]?(\d{2})[-./]?(\d{2})"
    match = re.fullmatch(day + r"\s*(?:至|到|[-~–—])\s*" + day, str(value).strip())
    if not match:
        return "—"
    fields = list(map(int, match.groups()))
    try:
        start, end = datetime(*fields[:3]).date(), datetime(*fields[3:]).date()
        return f"{start} 至 {end}" if end >= start else "—"
    except ValueError:
        return "—"


def dataset(value):
    name = str(value or "—")
    label = name.lower()
    if label in ("dev", "train", "训练集(dev)", "训练集(train)"):
        return "训练集"
    if label in ("test", "测试集(test)"):
        return "测试集"
    if label in ("oot_main", "验证集(oot_main)", "主oot"):
        return "跨期验证集"
    return name


def elapsed_hms(record):
    """报告和对话使用同一环节的起止时间。超过一天时累计小时。"""
    start, end = number(record.get("started_at")), number(record.get("completed_at"))
    if start is None or end is None or end < start:
        return None
    hours, rest = divmod(round(end - start), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def chat_markdown(root, stage, data, record):
    end = number(record.get("completed_at"))
    time = datetime.fromtimestamp(end).astimezone().strftime("%Y-%m-%d %H:%M:%S") if end is not None else "完成时间未记录"
    elapsed = elapsed_hms(record)
    duration = "用时 " + elapsed if elapsed else "耗时未记录"
    title = "①②③④⑤"[STAGE_IDS.index(stage)] + " " + STAGE_NAMES[stage] + "报告"
    render = {"data_analysis": quality_chat, "data_clean_split": split_chat, "feature_select": selection_chat,
              "model_train": training_chat, "model_eval": evaluation_chat}[stage]
    return f"## {title}\n\n{md_text(Path(root).name)} · {time} · {duration}\n\n{render(data)}"


def quality_chat(data):
    info = data.get("样本整体概述") or {}
    features = data.get("特征分析") or {}
    totals = (data.get("违约率分析") or {}).get("总体情况") or {}
    n = count(info.get("数据总量", totals.get("样本总量")))
    unique = count(info.get("唯一ID数量"))
    ids = "ID 无重复" if n == unique and n != "—" else f"唯一 ID {unique} 个"
    grey = count(totals.get("灰样本数量"))
    grey_text = {"0": "无灰样本", "—": "灰样本未统计"}.get(grey, f"灰样本 {grey} 个")
    return (f"**{date_range(info.get('样本时间范围'))}**，共 **{n} 条**样本，"
            f"覆盖 {count(info.get('样本渠道数量'))} 个渠道、{count(features.get('特征总数'))} 个特征。{ids}。\n\n"
            f"好样本 {count(totals.get('好样本数量'))} 个，坏样本 {count(totals.get('坏样本数量'))} 个，"
            f"**{grey_text}**。整体坏率 **{rate(totals.get('平均违约率'))}**。")


def split_chat(data):
    info = data.get("数据清洗概览") or {}
    method = data.get("数据切分方式") or {}
    groups = (data.get("数据集分布") or {}).get("整体分布") or []
    lines = [f"主数据清洗前 {count(info.get('原始样本数量'))} 条，清洗后 **{count(info.get('清洗后样本数量'))} 条**。"
             f"{md_text(method.get('切分方法') or '—')}。"]
    headers = ["数据集", "时间范围", "样本量", "好样本", "坏样本", "灰样本", "坏率"]
    rows = [[dataset(r.get("数据集") or "—"), date_range(r.get("时间范围")),
             *(count(r.get(key)) for key in headers[2:6]), rate(r.get("违约率"))]
            for r in groups if isinstance(r, dict)]
    lines.append(chat_table(headers, rows or [["—"] * len(headers)]))
    source = method.get("PSI来源")
    if source in ("复制 TEST", "复制 OOT_MAIN"):
        lines.append(f"PSI 对照复用{dataset(source.split()[-1])}，未重复计入样本量。")
    elif source:
        lines.append(f"PSI 对照样本来源为{md_text(source)}。")
    return "\n\n".join(lines)


def selection_chat(data):
    info = data.get("特征筛选概览") or {}
    kept = count(info.get("筛选后特征数"))
    steps = [s for s in info.get("筛选过程") or [] if isinstance(s, dict)]
    if (data.get("settings") or {}).get("upload_fea_list") or any(s.get("步骤") == "指定特征清单" for s in steps):
        summary = f"本次按指定名单保留 **{kept} 个**特征。"
    else:
        summary = (f"候选特征 {count(info.get('总特征数'))} 个，移除 {count(info.get('移除特征数'))} 个，"
                   f"最终保留 **{kept} 个**。")
        if steps:
            summary += "\n\n" + " → ".join(f"{md_text(s.get('步骤') or '—')} {count(s.get('剩余特征数'))} 个" for s in steps)
    names = info.get("筛选后特征列表")
    listing = str(names) if names is not None else "—"
    # Preserve raw field names in the copyable list even when they contain Markdown syntax.
    fence = "```"
    while fence in listing:
        fence += "`"
    return f"{summary}\n\n**拟入模特征（{kept} 个）**\n\n{fence}text\n{listing}\n{fence}"


def training_chat(data):
    settings = data.get("settings") or {}
    perf = data.get("模型性能指标") or {}
    rows = perf.get("数据集指标对比") or []
    features = (data.get("入模特征信息") or {}).get("入模特征数量")
    if "leaderboard" in data or settings.get("model_select") == "AutoGluon":
        intro = f"AutoGluon 使用 **{count(features)} 个特征**，以下为验证集排名前列的模型。"
        if settings.get("save_autogluon_predictor") is False:
            intro += "本次未保存预测器，无法继续评估。"
        board = data.get("leaderboard") or []
        return intro + "\n\n" + chat_table(["模型", "验证指标", "验证得分"], [
            [r.get("model"), r.get("eval_metric") or "KS", metric(r.get("score_val"))] for r in board[:5]])
    if "特征流转" in data or settings.get("model_select") == "LrScorecard":
        n = (data.get("特征流转") or {}).get("最终入模变量数")
        primary = md_text(dataset(perf.get("主验证集")))
        return f"WOE-LR 评分卡最终使用 **{count(n)} 个特征**，主验证集为{primary}。\n\n" + chat_table(
            ["数据集", "样本量", "坏率", "KS", "AUC", "与训练集的 KS 差"],
            [[dataset(r.get("数据集标识") or r.get("数据集")), count(r.get("样本数")), rate(r.get("坏样本率")),
              metric(r.get("KS")), metric(r.get("AUC")), metric(r.get("KS差值"))] for r in rows])

    intro = f"LightGBM 使用 **{count(features)} 个特征**。"
    title, note = "最终模型表现", "PSI 以训练集为参照。"
    tuning = data.get("超参数寻优信息") or {}
    if tuning:
        mode = {"single": "单目标", "multi": "多目标"}.get(tuning.get("优化模式"), "")
        directions = {"maximize": "最大化", "minimize": "最小化"}
        targets = "、".join(directions.get(t.get("方向"), "") + md_text(dataset(t.get("数据集"))) +
                           " " + md_text(str(t["指标"]).upper()) for t in tuning.get("优化目标") or [] if t.get("指标"))
        intro += f"采用 Optuna {mode}寻优" + ("，" + targets if targets else "") + "。"
        intro += f"完成 **{count(tuning.get('完成试验数'))} 次试验**，得到 **{count(tuning.get('可行解数'))} 个可行解**。"
        method = str(perf.get("模型寻优方式", ""))
        fallback = tuning.get("可行解数") == 0 or "兜底" in method or "无满足条件" in method or "选解提示" in perf
        title = "本次备选模型" if fallback else "本次推荐模型"
        trial = tuning.get("推荐试验编号")
        title += " · 试验 " + str(trial) if type(trial) is int else " · 未记录试验编号"
        if tuning.get("最终选解数据集"):
            note = md_text(dataset(tuning["最终选解数据集"])) + "用于最终选解。" + note
    table = chat_table(["数据集", "KS", "AUC", "与训练集的 KS 差", "PSI"], [
        [dataset(r.get("数据集")), metric(r.get("KS值")), metric(r.get("AUC值")),
         metric(r.get("KS差值")), metric(r.get("PSI值"))] for r in rows])
    return f"{intro}\n\n**{title}**\n\n{table}\n\n{note}"


def evaluation_chat(data):
    info = data.get("模型信息") or {}
    name = info.get("模型名称")
    primary = data.get("评估数据集")
    rows = data.get("模型效果评估") or []
    psi = (data.get("模型稳定性评估") or {}).get("PSI明细") or {}
    main = next((r for r in rows if r.get("数据集") == primary), {})
    intro = "本次复用 WOE-LR 评分卡训练结果" if name == "LrScorecard" else "本次评估模型为 " + md_text(name or "—")
    intro += "，主评估集为 **" + md_text(dataset(primary)) + "**"
    if main.get("时间范围"):
        intro += "（" + date_range(main["时间范围"]) + "）"
    intro += "。PSI 以训练集为参照。"
    table = chat_table(["数据集", "样本量", "坏率", "KS", "AUC", "PSI"], [
        [dataset(r.get("数据集")), count(r.get("样本总数", r.get("样本数"))), rate(r.get("坏率", r.get("坏样本率"))),
         metric(r.get("KS")), metric(r.get("AUC")), metric(r.get("评分PSI", psi.get(r.get("数据集"))))] for r in rows])
    parts = [intro, table]
    summary = risk_coverage(data, primary)
    if summary:
        parts.append(summary)
    return "\n\n".join(parts)


def risk_coverage(data, primary):
    # 只用主评估集的实际排序箱计数。有效标签数、分箱大小可能不同于总体和理论分位点。
    key = {"验证集(oot_main)": "oot_main", "测试集(test)": "TEST", "test": "TEST"}.get(primary, primary)
    bins = (data.get("分箱排序") or {}).get(key) or []
    if len(bins) >= 2 and all(type(r.get(k)) is int for r in bins for k in ("样本数", "坏样本数")):
        total = sum(r["样本数"] for r in bins)
        bad = sum(r["坏样本数"] for r in bins)
        n, hit = bins[0]["样本数"], bins[0]["坏样本数"]
        if 0 < n < total and bad > 0:
            share = "10%" if n * 10 == total else rate(n / total)
            return (f"主评估集风险最高的一箱有 {count(n)} 条样本（占入箱样本的 {share}），"
                    f"其中 {count(hit)} 个坏样本，占入箱坏样本（{count(bad)} 个）的 **{rate(hit / bad)}**，"
                    f"累计 Lift 为 **{metric(bins[0].get('累计Lift'))}**。")
    return ""


# HTML 概览复用对话的口径与格式化函数。三段依次为执行条件、主要结果（加粗）、比较依据。
def quality_overview(data, settings):
    info = data.get("样本整体概述") or {}
    stats = data.get("违约率分析") or {}
    overall = stats.get("总体情况") or {}
    label = f"以 {settings['label']} 为标签，" if settings.get("label") else ""
    title = (f"{label}分析 {date_range(info.get('样本时间范围'))} 的 {count(info.get('数据总量'))} 条样本，"
             f"覆盖 {count(info.get('样本渠道数量'))} 个渠道、{count((data.get('特征分析') or {}).get('特征总数'))} 个特征。")
    duplicates = info.get("最大重复次数")
    identity = "ID 无重复" if duplicates == 1 else f"同一 ID 最多出现 {count(duplicates)} 次"
    result = (f"{identity}，灰样本 {count(overall.get('灰样本数量'))} 条，"
              f"坏样本 {count(overall.get('坏样本数量'))} 条，整体坏率 {rate(overall.get('平均违约率'))}。")
    detail = ""
    channels = [r for r in stats.get("按渠道") or [] if number(str(r.get("违约率")).rstrip("%")) is not None]
    if len(channels) > 1:
        highest = max(channels, key=lambda r: float(str(r["违约率"]).rstrip("%")))
        n, bad = overall.get("样本总量"), overall.get("坏样本数量")
        if all(type(v) is int and v > 0 for v in (n, bad, highest.get("样本总量"), highest.get("坏样本数量"))):
            detail = (f"{highest['渠道']}的坏率为 {highest['违约率']}，"
                      f"样本量占 {highest['样本总量']/n:.1%}，坏样本数占 {highest['坏样本数量']/bad:.1%}。")
    return title, result, detail


def split_overview(data, settings):
    info, method = data.get("数据清洗概览") or {}, data.get("数据切分方式") or {}
    rules = []
    if settings.get("label_list_keep"):
        rules.append("保留标签为 " + "、".join(map(str, settings["label_list_keep"])) + " 的样本")
    if settings.get("fill_val") is not None:
        rules.append(f"缺失填充值为 {settings['fill_val']}")
    if method.get("切分方法"):
        rules.append(method["切分方法"])
    if settings.get("method") in ("date_proportion", "random") and settings.get("test_size") is not None:
        rules.append("测试集目标占比 " + rate(settings["test_size"]))
    groups = (data.get("数据集分布") or {}).get("整体分布") or []
    samples = []
    for row in groups:
        name = dataset(row.get("数据集"))
        if name not in ("训练集", "测试集", "跨期验证集"):
            continue
        dates = date_range(row.get("时间范围"))
        if dates != "—" and settings.get("method") == "date_range":
            name += f"（{dates}）"
        samples.append(f"{name}坏率 {rate(row.get('违约率'))}")
    source = method.get("PSI来源")
    if source in ("复制 TEST", "复制 OOT_MAIN"):
        samples.append(f"PSI 对照复用{dataset(source.split()[-1])}")
    result = f"主样本清洗前 {count(info.get('原始样本数量'))} 条，清洗后 {count(info.get('清洗后样本数量'))} 条。"
    return "，".join(rules) + ("。" if rules else ""), result, "，".join(samples) + ("。" if samples else "")


def selection_overview(data, settings):
    info = data.get("特征筛选概览") or {}
    steps = info.get("筛选过程") or []
    if settings.get("upload_fea_list") or any(s.get("步骤") == "指定特征清单" for s in steps):
        title = "本次按指定名单选取特征。"
    else:
        rules = [label + str(settings[k]) for k, label in (("iv_thresh", "IV ≥ "), ("psi_thresh", "PSI < "),
                 ("corr_thresh", "绝对相关系数上限 ")) if settings.get(k) is not None]
        if settings.get("miss_thresh") is not None:
            rules.append("缺失率 < " + rate(settings["miss_thresh"]))
        if settings.get("use_null_importance"):
            rules.append("启用 Null Importance")
        title = "筛选条件为 " + "、".join(rules) + "。" if rules else ""
    result = f"最终保留 {count(info.get('筛选后特征数'))} 个拟入模特征。"
    if info.get("总特征数") is not None:
        result = f"从 {count(info['总特征数'])} 个候选特征中" + result
    changes = []
    for prev, cur in zip(steps, steps[1:]):
        n, m = number(prev.get("剩余特征数")), number(cur.get("剩余特征数"))
        if n is not None and m is not None and n > m:
            changes.append(f"{cur.get('步骤')}剔除 {count(n-m)} 个")
    detail = "，".join(changes) + ("。" if changes else "")
    leaders = (data.get("特征详情") or {}).get("IV值TOP10特征") or []
    if leaders and all(leaders[0].get(k) is not None for k in ("特征名称", "IV值", "PSI值")):
        top = leaders[0]
        detail += f"入选特征中 {top['特征名称']} 的 IV 最高（{metric(top['IV值'])}），PSI 为 {metric(top['PSI值'])}。"
    return title, result, detail


def objective_label(target, *, show_code=False):
    direction = {"maximize": "最大化", "minimize": "最小化"}.get(target.get("方向"), target.get("方向") or "")
    metric = target.get("指标") or "—"
    label = {"ks": "KS", "lift_tail10": "高风险 10% Lift", "lift_head10": "低风险 10% Lift"}.get(metric, metric)
    code = target.get("数据集")
    name = dataset(code)
    if show_code and code and name != code:
        name += f"（{code}）"
    return f"{direction}{name} {label}"


def training_overview(data, settings):
    perf, tuning = data.get("模型性能指标") or {}, data.get("超参数寻优信息") or {}
    n = (data.get("入模特征信息") or {}).get("入模特征数量")
    result = ""
    if "leaderboard" in data or settings.get("model_select") == "AutoGluon":
        board = data.get("leaderboard") or []
        top = board[0] if board else {}
        return (f"AutoGluon 使用 {count(n)} 个特征。",
                f"验证集排名第一的模型为 {top.get('model')}，得分 {metric(top.get('score_val'))}。" if top else "",
                "本次未保存预测器，无法继续评估。" if settings.get("save_autogluon_predictor") is False else "")
    if "特征流转" in data or settings.get("model_select") == "LrScorecard":
        size = (data.get("特征流转") or {}).get("最终入模变量数")
        title = f"WOE-LR 评分卡最终使用 {count(size)} 个变量，主验证集为{dataset(perf.get('主验证集'))}。"
    else:
        title = f"LightGBM 使用 {count(n)} 个特征，"
        if tuning:
            mode = {"single": "单目标", "multi": "多目标"}.get(tuning.get("优化模式"), "")
            targets = [objective_label(t) for t in tuning.get("优化目标") or []]
            planned = count(tuning.get("寻优次数", settings.get("n_trials")))
            title += f"计划进行 {planned} 轮 Optuna {mode}寻优" + ("，" + "、".join(targets) if targets else "") + "。"
            if tuning.get("完成试验数") is not None and tuning.get("可行解数") is not None:
                result = f"实际完成 {count(tuning['完成试验数'])} 轮，得到 {count(tuning['可行解数'])} 个可行解。"
            else:
                result = "本次未完整记录实际完成数和可行解数。"
            trial, selection = tuning.get("推荐试验编号"), tuning.get("最终选解数据集")
            if type(trial) is int and trial >= 0:
                basis = f"按{dataset(selection)} KS " if selection else ""
                fallback = tuning.get("可行解数") == 0 or "兜底" in str(perf.get("模型寻优方式"))
                result += basis + ("选出备选" if fallback else "选中") + f"试验 {trial}。"
        else:
            source = (data.get("模型参数信息") or {}).get("模型参数来源")
            title += "使用上传的复现参数，未运行寻优。" if "上传" in str(source) else "采用固定参数训练，未运行寻优。"
            params = perf.get("模型关键参数") or {}
            if params.get("n_estimators") is not None and params.get("learning_rate") is not None:
                result = f"本次迭代轮数参数为 {params['n_estimators']}，学习率为 {params['learning_rate']}。"
    rows = perf.get("数据集指标对比") or []
    scores = []
    for r in rows:
        name = dataset(r.get("数据集标识") or r.get("数据集"))
        if name in ("训练集", "测试集", "跨期验证集") and number(r.get("KS值", r.get("KS"))) is not None:
            scores.append(f"{name} KS {metric(r.get('KS值', r.get('KS')))}")
    detail = "，".join(scores) + ("。" if scores else "")
    if dataset(tuning.get("最终选解数据集")) == "跨期验证集":
        detail += "跨期验证集参与了选模，需另用未参与选模的样本验证。"
    return title, result, detail


def evaluation_overview(data, settings):
    primary = data.get("评估数据集")
    name = (data.get("模型信息") or {}).get("模型名称")
    rows = data.get("模型效果评估") or []
    main = next((r for r in rows if r.get("数据集") == primary), {})
    title = f"本次用{dataset(primary)}"
    if date_range(main.get("时间范围")) != "—":
        title += f"（{date_range(main['时间范围'])}）"
    title += f"评估 {name or '当前模型'}"
    if settings.get("bin_num"):
        title += f"，按风险等频分箱，目标为 {settings['bin_num']} 箱"
    if name == "LrScorecard":
        title += "，沿用训练时的评分刻度"
    elif data.get("分数转换结果") and all(settings.get(k) is not None for k in ("p0", "pdo", "theta")):
        title += f"，转分采用 p0={settings['p0']}、PDO={settings['pdo']}、θ={settings['theta']}"
    psi = (data.get("模型稳定性评估") or {}).get("PSI明细") or {}
    value = main.get("评分PSI", psi.get(primary))
    result = f"主评估集 KS 为 {metric(main.get('KS'))}，AUC 为 {metric(main.get('AUC'))}"
    if number(value) is not None:
        result += f"，相对训练集的 PSI 为 {metric(value)}"
    return title + "。", result + "。", risk_coverage(data, primary).replace("**", "")


def overview(stage, data):
    render = {"data_analysis": quality_overview, "data_clean_split": split_overview,
              "feature_select": selection_overview, "model_train": training_overview, "model_eval": evaluation_overview}
    return render[stage](data, data.get("settings") or {})
