// Included verbatim in the offline report. All chart labels are text, never executable HTML.
"use strict";
document.querySelectorAll(".switcher").forEach(group => {
  const choices = group.querySelectorAll("[data-pick]");
  const views = group.querySelectorAll("[data-panel]");
  function select(key) {
    for (const item of choices) item.setAttribute("aria-pressed", String(item.dataset.pick === key));
    for (const panel of views) panel.hidden = panel.dataset.panel !== key;
  }
  choices.forEach(item => item.addEventListener("click", () => select(item.dataset.pick)));
  select("0");
});
document.documentElement.classList.add("js");

function append(parent, type, text, cls) {
  const el = document.createElement(type);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  parent.append(el);
  return el;
}
function copyPrompt(panel, action, text, config) {
  const prompt = text + "\n" + JSON.stringify(config);
  panel.hidden = false;
  panel.className = "request";
  if (panel.querySelector("textarea")?.value === prompt) return;
  panel.replaceChildren();
  const header = append(panel, "div", null, "request-head");
  append(header, "strong", action + "提示词");
  const button = append(header, "button", "复制提示词");
  button.type = "button";
  const field = append(panel, "textarea");
  field.setAttribute("aria-label", action + "提示词");
  field.readOnly = true;
  field.value = prompt;
  if (!CSS.supports("field-sizing", "content")) field.style.height = (field.scrollHeight + 2) + "px";
  field.addEventListener("click", () => field.select());
  const status = append(header, "span");
  status.setAttribute("role","status");
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(prompt);
      status.textContent = "已复制";
    } catch {
      field.focus();
      field.select();
      status.textContent = "已选中，请按 Ctrl+C 或 ⌘C 复制";
    }
  });
}

// Trial details
(() => {
  const data = document.getElementById("trial-data");
  const rows = JSON.parse(data.textContent);
  const group = data.closest(".tuning");
  const detail = group.querySelector(".trial-detail");
  const chart = group.querySelector(".scatter"), axes = chart.querySelector(".axes");
  const tooltip = group.querySelector("[role=tooltip]");
  const tabs = group.querySelectorAll("[data-status]");
  const info = group.querySelector(".criteria");
  const selected = row => String(row.试验编号) === group.dataset.recommended;
  const status = row => row.满足选解条件 ? "pass" : "fail";
  const positions = new Map();
  let active = [];

  info.addEventListener("keydown", e => {
    if (e.key === "Escape") {info.open = false; info.querySelector("summary").focus();}
  });
  document.addEventListener("click", e => {if (!info.contains(e.target)) info.open = false;});

  function metric(v, key) {
    if (!Number.isFinite(v)) return "—";
    const ratio = key === "整体坏率";
    const x = ratio ? v * 100 : v;
    const value = x && Math.abs(x) < .001 ? (x > 0 ? "<0.001" : ">−0.001") : Number(x.toFixed(3));
    return value + (ratio ? "%" : "");
  }
  function showTip(point, members) {
    const row = members[0], box = point.getBoundingClientRect(), base = group.getBoundingClientRect();
    const label = members.length > 1 ? members.length + " 次试验共用此点，点击查看编号" : "试验 " + row.试验编号;
    tooltip.textContent = label + "　选解 KS " + row.选解KS.toFixed(6) + "　差值 " + row.选解KS差值.toFixed(6);
    tooltip.hidden = false;
    const left = box.left + box.width/2 - base.left - tooltip.offsetWidth/2;
    tooltip.style.left = Math.max(0, Math.min(left, base.width - tooltip.offsetWidth)) + "px";
    tooltip.style.top = (box.top - base.top - tooltip.offsetHeight - 8) + "px";
  }
  function metricTable(parent, row) {
    const sets = {train:{KS:row.训练集KS},test:{KS:row.测试集KS},...row.指标};
    const table = append(append(parent, "div", null, "table"), "table");
    const header = table.createTHead().insertRow();
    append(header, "th", "指标").scope = "col";
    for (const name of Object.keys(sets)) {
      const label = name === "train" ? "训练集" : name === "test" ? "测试集" : name;
      append(header, "th", label).scope = "col";
    }
    const body = table.createTBody();
    const keys = new Set(Object.values(sets).flatMap(v => Object.keys(v || {})));
    const primary = ["KS", "AUC", "KS差值", "PSI", "高风险10% Lift", "低风险10% Lift"];
    for (const key of [...primary.filter(k => keys.has(k)), ...[...keys].filter(k => !primary.includes(k))]) {
      const tr = body.insertRow();
      append(tr, "th", key).scope = "row";
      for (const values of Object.values(sets)) append(tr, "td", metric(values?.[key], key), "metric");
    }
  }
  function selectTrial(row) {
    tooltip.hidden = true;
    const place = positions.get(row);
    for (const point of axes.querySelectorAll("button")) point.setAttribute("aria-pressed", String(place?.point === point));
    detail.replaceChildren();
    detail.hidden = !place;
    if (!place) return;
    place.current = row;
    const title = append(detail, "div", null, "trial-label");
    const label = selected(row) ? (row.满足选解条件 ? "本次推荐模型" : "本次备选模型") : "候选模型";
    append(title, "strong", "试验 " + row.试验编号 + " · " + label);
    append(title, "span", (row.满足选解条件 ? "达标" : "未达标") + "组第 " + row.组内排名 + " 名", status(row));
    if (row.帕累托前沿) append(title, "span", "帕累托前沿");
    if (row.出现次数) append(title, "span", "相同记录共 " + row.出现次数 + " 次");
    const nav = append(title,"div",null,"trial-nav");
    const at = active.indexOf(row);
    for (const [delta, text] of [[-1,"上一项"],[1,"下一项"],[0,"收起"]]) {
      const item = append(nav,"button",text);
      item.disabled = !active[at+delta];
      item.onclick = () => {
        const next = delta ? active[at+delta] : null;
        selectTrial(next);
        const target = delta ? detail.querySelectorAll(".trial-nav button")[delta < 0 ? 0 : 1] : place.point;
        (target.disabled ? detail.querySelector(".trial-nav button:not(:disabled)") : target).focus({preventScroll:true});
        tooltip.hidden = true;
      };
    }
    if (place.members.length > 1) {
      const list = append(detail,"div",null,"overlap");
      append(list,"small","这 " + place.members.length + " 次试验的选解集 KS 和 KS 差值相同，点击编号比较参数");
      for (const member of place.members) {
        const item = append(list,"button","试验 " + member.试验编号);
        item.setAttribute("aria-pressed",String(row === member));
        item.onclick = () => {
          selectTrial(member);
          detail.querySelector('.overlap [aria-pressed=true]').focus({preventScroll:true});
        };
      }
    }
    if (row.未达标原因) append(detail,"p","未达标原因　" + row.未达标原因 + "。","trial-warning");
    const columns = append(detail,"div",null,"trial-grid");
    const results = append(columns,"div");
    append(results, "h4", "各数据集表现");
    metricTable(results,row);
    const params = Object.entries(row.参数 || {});
    const settings = append(columns, "div");
    append(settings, "h4", "本轮参数");
    if (params.length) {
      const list = append(settings,"dl");
      for (const [k,v] of params) {
        const block = append(list,"div");
        append(block,"dt",k);
        append(block,"dd",String(v));
      }
    } else append(settings,"p","本次寻优记录中没有可用的参数明细。","note");
    if (row.可重训参数) {
      copyPrompt(append(settings,"div"), "重新训练",
        "重新训练 LightGBM，关闭超参数寻优，使用以下指定的模型参数进行训练。", row.可重训参数);
      const hint = append(settings,"p",null,"note");
      append(hint,"b","提示　");
      hint.append("复现需使用相同的数据、特征顺序和程序版本。");
    } else append(settings, "p", "本轮记录缺项或取值不符合训练配置，无法生成准确的重训提示词。", "note");
    append(detail, "p", "指标来自寻优记录，破折号表示未记录有效值。查看候选试验不会改变最终模型。", "note");
  }

  // 给每个轴留出边距。同一坐标共用圆点，原始数值、编号和排名始终独立。
  function axis(values, horizontal) {
    const lo = Math.min(...values), hi = Math.max(...values);
    const pad = Math.max((hi-lo)*.12,.001);
    const resolution = Math.pow(10,Math.floor(Math.log10(pad)));
    const start = Math.floor((lo-pad)/resolution)*resolution;
    const step = Math.ceil((hi+pad-start)/(4*resolution))*resolution;
    const digits = Math.max(0,Math.round(-Math.log10(resolution)));
    for (let i=0;i<=4;i++) {
      const tick = append(axes,"div",null,horizontal ? "xtick" : "ytick");
      tick.style[horizontal ? "left" : "bottom"] = 25*i+"%";
      append(tick,"small",(start+step*i).toFixed(digits));
    }
    return value => ((value-start)/(4*step)*100)+"%";
  }
  function compare(key) {
    positions.clear();
    axes.replaceChildren();
    active = rows.filter(row => status(row) === key);
    const chosen = active.find(selected);
    for (const tab of tabs) tab.setAttribute("aria-pressed",String(tab.dataset.status === key));
    chart.dataset.status = key;
    chart.querySelector("figcaption span").textContent = group.dataset.dataset + " KS";
    const last = active[active.length-1];
    const total = Number(group.querySelector('button[data-status="'+key+'"]').dataset.total);
    const range = last.组内排名 > active.length
      ? "前 " + (active.length-1) + " 名及本次选中试验（第 " + last.组内排名 + " 名）"
      : total > active.length ? "按 KS 取前 " + active.length + " 名" : "已全部展示";
    chart.querySelector("figcaption small").textContent =
      "本组可比较 " + total.toLocaleString("zh-CN") + " 个 · " + range;
    const legend = chart.querySelector(".chart-foot span");
    legend.textContent = key === "pass" ? "达标" : "未达标";
    if (chosen) append(legend,"b","本次" + (key === "pass" ? "推荐" : "备选") + " · 试验 " + chosen.试验编号);
    const x = axis(active.map(r => r.选解KS差值),true);
    const y = axis(active.map(r => r.选解KS),false);
    const clusters = new Map();
    for (const row of active) {
      const coord = row.选解KS差值 + "/" + row.选解KS;
      if (!clusters.has(coord)) clusters.set(coord,[]);
      clusters.get(coord).push(row);
    }
    chart.querySelector(".point-count").textContent = "图中 " + active.length + " 次试验，共 " + clusters.size + " 个圆点";
    chart.querySelector(".reading").textContent = clusters.size < active.length
      ? "选解集 KS 和 KS 差值都相同的试验共用一个圆点。数字表示试验次数，无数字代表 1 次。点击圆点可按编号查看参数。"
      : "每个圆点代表 1 次试验。点击圆点查看指标和参数。";
    for (const members of clusters.values()) {
      const row = members.find(selected) || members[0];
      const point = append(axes,"button",members.length > 1 ? members.length : "", "dot");
      point.classList.toggle("recommended",selected(row));
      point.dataset.trial = String(rows.indexOf(row));
      point.style.left = x(row.选解KS差值);
      point.style.bottom = y(row.选解KS);
      const descr = members.length === 1 ? "试验 " + row.试验编号 : members.length + " 个试验，点击切换编号";
      point.setAttribute("aria-label",descr + (selected(row) ? "，含本次选中" : "") +
        "，选解集 KS " + row.选解KS.toFixed(6) + "，KS 差值 " + row.选解KS差值.toFixed(6));
      const place = {point,members,current:row};
      for (const member of members) positions.set(member,place);
      point.onpointerenter = point.onfocus = () => showTip(point,members);
      point.onpointerleave = point.onblur = () => {tooltip.hidden = true;};
      point.onclick = () => selectTrial(place.current);
      point.onkeydown = e => {
        if (e.key === "Escape") selectTrial(null);
        if (!["ArrowLeft","ArrowRight"].includes(e.key)) return;
        e.preventDefault();
        const next = active[active.indexOf(place.current) + (e.key === "ArrowLeft" ? -1 : 1)];
        if (next) {positions.get(next).point.focus({preventScroll:true}); selectTrial(next);}
      };
    }
    selectTrial(chosen || active[0]);
  }
  for (const tab of tabs) {
    tab.disabled = !rows.some(row => status(row) === tab.dataset.status);
    tab.onclick = () => compare(tab.dataset.status);
  }
  compare(status(rows[0]));
})();
// Score preview
(() => {
  const node = id => document.getElementById(id);
  const form = node("score-controls"), dataset = node("dataset"), status = node("score-state");
  const trial = node("trial"), official = node("official"), instruction = node("instruction");
  const initial = status.textContent;
  let currentSet, points, total;

  // The sandbox sorted distinct log odds. Build cumulative counts only for the chosen dataset.
  // Then moving a slider costs O(number of cut points * log(number of groups)).
  function readSet(id) {
    if (currentSet === id) return;
    const data = JSON.parse(node("scores-" + id).textContent);
    for (let i = 1; i < data.length; i++) {
      data[i][1] += data[i-1][1];
      data[i][2] += data[i-1][2];
    }
    points = data;
    currentSet = id;
    total = data[data.length - 1][1];
  }

  function scoreBins(p0, pdo, theta, cuts) {
    const B = pdo / Math.log(0.5), A = p0 + B * Math.log(theta);
    function scoreAt(i) {
      // Match Python round (ties go to the even integer) and the 0…1000 clamp.
      const x = Math.min(1000, Math.max(0, A - B * points[i][0]));
      const floor = Math.floor(x), part = x - floor;
      return part === 0.5 ? floor + (floor % 2) : Math.round(x);
    }
    if (!cuts.length) {
      const min = scoreAt(0), max = scoreAt(points.length - 1);
      if (min === max) throw Error("该数据集的分数相同，无法自动等距分箱。请手动输入切点。");
      const step = (max - min) / 10;
      cuts = [0, ...Array.from({length:9}, (_,i) => min + (i+1)*step), 1000];
    }
    // Last element <= cut, as in pd.cut(..., right=True, include_lowest=False).
    const edges = cuts.map(limit => {
      let lo = 0, hi = points.length;
      while (lo < hi) {
        const mid = Math.floor((lo + hi)/2);
        if (scoreAt(mid) <= limit) lo = mid + 1;
        else hi = mid;
      }
      return lo ? points[lo-1] : [0, 0, 0];
    });
    return edges.slice(1).map((to, i) => {
      const count = to[1] - edges[i][1], bad = to[2] - edges[i][2];
      const lower = cuts[i], upper = cuts[i+1];
      return {range:"(" + lower + ", " + upper + "]", count, bad, share:100*count/total,
              rate:count ? 100*bad/count : null};
    });
  }

  function pct(value) {
    if (value === null) return "—";
    return value > 0 && value < .001 ? "<0.001%" : Number(value.toFixed(3)) + "%";
  }

  function draw(rows) {
    const figure = document.createElement("figure");
    figure.innerHTML = '<figcaption>试算分布</figcaption><div class="legend"><span class="s0">样本占比 · 左轴</span><span class="s1">坏率 · 右轴</span></div><div class="plot"></div>';
    const width = Math.max(690, 144 + 60*rows.length), step = (width-144)/rows.length;
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 " + width + " 302");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "转分试算结果，样本占比柱状图与分箱坏率折线");
    if (width <= 760 && rows.every(r => r.range.length <= 11)) svg.classList.add("compact");
    svg.style.minWidth = width*.78 + "px";
    figure.querySelector(".plot").append(svg);
    function shape(kind, props, text, parent = svg) {
      const el = document.createElementNS(svg.namespaceURI, kind);
      for (const [k, v] of Object.entries(props)) el.setAttribute(k, v);
      if (text !== undefined) el.textContent = text;
      parent.append(el);
      return el;
    }
    const label = (x,y,side,v) => shape("text",{x,y,"text-anchor":side},v);
    const max = field => {
      const step = rows.reduce((v,r) => Math.max(v,r[field]||0),0)/4;
      if (!step) return 1;
      const unit = 10 ** Math.floor(Math.log10(step));
      const tick = [1,1.5,2,2.5,3,4,5,6,8,10,12].find(n => n*unit >= step);
      return Math.min(100, 4*tick*unit);
    };
    const left = max("share"), right = max("rate");
    for (let j=0;j<=4;j++) {
      const y = 208 - j*47;
      shape("path",{d:"M72 "+y+"H"+(width-72),stroke:"#dce5ef"});
      label(65,y+4,"end",pct(left*j/4));
      label(width-65,y+4,"start",pct(right*j/4));
    }
    const x = i => 72+(i+.5)*step;
    rows.forEach((r,i) => {
      const h = 188*r.share/left;
      const bar = shape("rect",{x:x(i)-step*.285,y:208-h,width:step*.57,height:h,rx:3,fill:"#538bd8"});
      shape("title",{},r.range+" · "+r.count+" 条 · "+pct(r.share),bar);
      const tick = r.range.length>15 ? String(i+1) : r.range;
      shape("text",{transform:"translate("+x(i)+" 224) rotate(-43)","text-anchor":"end"},tick);
    });
    let prev = null;
    rows.forEach((r,i) => {
      if (r.rate === null) {prev = null; return;}
      const y = 208-188*r.rate/right, pos = x(i)+" "+y;
      if (prev) shape("path",{d:"M"+prev+"L"+pos,stroke:"#cc5134","stroke-width":2.4,fill:"none"});
      prev = pos;
      const dot = shape("circle",{cx:x(i),cy:y,r:4,fill:"#cc5134",stroke:"white"});
      shape("title",{},r.range+" · 坏率 "+pct(r.rate),dot);
      label(x(i),y-10,"middle",pct(r.rate)).setAttribute("class","label");
    });
    const box = document.createElement("div");
    box.className = "table";
    const table = document.createElement("table");
    box.append(table);
    const header = table.createTHead().insertRow();
    for (const key of ["箱","分数区间","样本数","好样本","坏样本","坏率","样本占比"]) {
      const th = document.createElement("th");
      th.textContent = key;
      header.append(th);
    }
    const body = table.createTBody();
    const peak = key => rows.reduce((v,r) => Math.max(v,r[key] || 0), 0);
    const top = {rate:peak("rate"), share:peak("share")};
    rows.forEach((r,i) => {
      const tr = body.insertRow();
      for (const v of [i+1,r.range,r.count,r.count-r.bad,r.bad,pct(r.rate),pct(r.share)]) tr.insertCell().textContent = v;
      for (const [key, tone, col] of [["rate","bad",5],["share","share",6]]) {
        if (r[key] === null) continue;
        const cell = tr.cells[col];
        cell.dataset.tone = tone;
        cell.style.setProperty("--strength", String(top[key] ? r[key]/top[key] : 0));
      }
    });
    trial.replaceChildren(figure,box);
  }

  function showInstruction(p0,pdo,theta,cuts) {
    copyPrompt(instruction, "重新评估", "重新进行模型评估，使用以下指定参数。",
      {p0, pdo, theta, cut_points:cuts});
  }
  function showOfficial(message) {
    official.hidden = false;
    trial.hidden = true;
    instruction.hidden = !!message;
    if (message) instruction.replaceChildren();
    status.textContent = message || initial;
    status.classList.toggle("warning", !!message);
  }
  function update() {
    const p0 = node("p0").valueAsNumber, pdo = node("pdo").valueAsNumber, theta = node("theta").valueAsNumber;
    const input = node("cuts").value.trim().replace(/[，、]/g,",");
    try {
      if (!Number.isSafeInteger(p0) || !Number.isSafeInteger(pdo) || pdo <= 0 || !Number.isFinite(theta) || theta <= 0)
        throw Error("p0 必须是整数，PDO 必须是正整数，θ 必须大于零。");
      const cuts = input === "" ? [] : input.split(",").map(s => s.trim() ? Number(s) : NaN);
      if (cuts.length === 1 || cuts.some((v,i) => !Number.isFinite(v) || (i>0 && v<=cuts[i-1])))
        throw Error("请提供至少两个递增且不重复的数字，或清空切点以自动分箱。");
      showInstruction(p0,pdo,theta,cuts);
      if (dataset.selectedOptions[0].defaultSelected &&
          ["p0","pdo","theta","cuts"].every(k => node(k).value === node(k).defaultValue)) return showOfficial();
      readSet(dataset.value);
      const rows = scoreBins(p0,pdo,theta,cuts);
      draw(rows);
      const outside = total - rows.reduce((sum,r) => sum + r.count,0);
      const name = dataset.selectedOptions[0].textContent;
      status.classList.add("warning");
      status.textContent = "本地试算 · " + name + " · 共 " + total.toLocaleString("zh-CN") + " 条，区间外 " + outside +
        " 条。样本占比以全体为分母。其他指标与 AI 分析仍对应正式结果。";
      official.hidden = true;
      trial.hidden = instruction.hidden = false;
    } catch (e) {
      showOfficial(e.message + " 下方显示原正式结果。");
    }
  }
  update();
  form.addEventListener("submit", event => event.preventDefault());
  form.addEventListener("reset", () => requestAnimationFrame(update));
  form.addEventListener("input", event => {
    const target = event.target;
    if (target.dataset.slider) node(target.dataset.slider).value = target.value;
    if (target.type === "number" && Number.isFinite(target.valueAsNumber))
      form.querySelector('[data-slider="'+target.id+'"]').value = target.value;
    update();
  });
})();
