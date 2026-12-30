# 环节 4：模型训练（model_train）

<!-- 参数表开始 -->
## 可修改参数

新需求以本环节默认模板为准，只提交本次指定的参数。用户明确要求沿用时，按[沿用规则](first-use.md#需求确认)核实上次成功配置。

`run_stage.py` 的 `--config-changes` 格式为 `{"model_train": {"model_select": 值}}`。

| 参数 | 中文名 | 默认值 | 说明 |
|---|---|---|---|
| `model_select` | 模型算法 | `"LightGBM"` | str类型，训练用到的模型，可选LightGBM、AutoGluon或LrScorecard。其中LightGBM为梯度提升树模型，选择后可以调整lightgbm_params下的相关模型参数，而AutoGluon代表执行多模型对比，选择后可以调整autogluon_params下的相关模型参数，LrScorecard为基于LR算法的标准评分卡模型，选择后可以调整lr_scorecard_params下的相关参数，默认为LightGBM |
| `n_trials` | 寻优次数 | `10` | int类型，超参数优化迭代次数，默认为10 |
| `ks_gap_threshold` | 训练/测试KS差值上限 | `1.0` | float类型，超参寻优时，训练集与测试集KS差值最大阈值，默认为1.0 |
| `run_hpo` | 是否超参寻优 | `false` | bool类型，是否启用超参寻优；设为true时采用Optuna，可通过optimization_mode设置单目标或多目标模式、optimization_targets指定优化目标、hpo_params设置参数搜索范围，默认为false |
| `optimization_mode` | 寻优模式 | `"multi"` | str类型，超参寻优模式，可选single或multi；single表示单目标，multi表示多目标，默认为multi |
| `optimization_targets` | 寻优目标 | `[]` | list[object]类型，超参寻优目标，如果指定必须按[{"dataset":"test","metric":"ks"}]格式填写；dataset取test或实际OOT名称（如oot_main、oot_1），metric仅取ks、lift_tail10、lift_head10；single填写1项，multi填写2~3项；非必填，空列表使用默认目标，默认为[] |

### autogluon_params（AutoGluon参数）

model_select 为 AutoGluon 时生效。写法：`{"model_train": {"autogluon_params": {"autogluon_time_limit": 值}}}`

| 参数 | 中文名 | 默认值 | 说明 |
|---|---|---|---|
| `autogluon_params.autogluon_time_limit` | AutoGluon时间限制(秒) | `300` | int类型，AutoGluon多模型对比的时间限制（秒），默认为300秒 |
| `autogluon_params.save_autogluon_predictor` | 是否保存AutoGluon模型文件 | `true` | bool类型，是否保存AutoGluon多模型对比的模型文件，默认true |

### lr_scorecard_params（评分卡参数）

model_select 为 LrScorecard 时生效。写法：`{"model_train": {"lr_scorecard_params": {"binning_method": 值}}}`

| 参数 | 中文名 | 默认值 | 说明 |
|---|---|---|---|
| `lr_scorecard_params.binning_method` | 分箱方法 | `"chi"` | str类型，评分卡自动分箱方法，可选chi、dt、quantile或step，分别表示卡方、决策树、等频和等宽分箱，默认为chi |
| `lr_scorecard_params.adj_rules` | 人工分箱规则 | `{}` | dict类型，人工指定的变量分箱规则；未指定变量继续自动分箱，默认为{} |
| `lr_scorecard_params.fine_selection_corr` | 细筛相关性阈值 | `0.6` | float类型，WOE后细筛的相关性阈值，范围为(0,1]，默认为0.6 |
| `lr_scorecard_params.stepwise_criterion` | 逐步回归准则 | `"aic"` | str类型，双向逐步回归准则，可选aic或bic，默认为aic |
| `lr_scorecard_params.score_scale` | 分数刻度 | `{"base_score": 500, "pdo": 30, "base_odds": 20}` | dict类型，评分卡转分数参数，包含base_score、pdo和base_odds，默认分别为500、30和20 |

### lightgbm_params（LightGBM参数）

model_select 为 LightGBM 时生效；run_hpo 为 false 时直接使用这些参数。写法：`{"model_train": {"lightgbm_params": {"random_state": 值}}}`

| 参数 | 中文名 | 默认值 | 说明 |
|---|---|---|---|
| `lightgbm_params.random_state` | 随机种子 | `42` | int类型，随机种子，默认为42 |
| `lightgbm_params.n_jobs` | CPU线程数 | `16` | int类型，LightGBM训练使用的CPU线程数；-1表示使用全部可见逻辑核，正整数表示指定线程数，默认为16 |
| `lightgbm_params.min_split_gain` | 最小分割增益 | `0` | int类型，最小分割增益，非负整数，用于防止过拟合，默认为0 |
| `lightgbm_params.learning_rate` | 学习率 | `0.033` | float类型，学习率，范围为(0,1]的浮点数，控制每次迭代的步长，默认为0.033 |
| `lightgbm_params.num_leaves` | 每棵树最大叶子数 | `11` | int类型，每棵树的最大叶子数，正整数，需要小于2^max_depth，默认为11 |
| `lightgbm_params.max_bin` | 最大分箱数 | `108` | int类型，特征离散化的最大箱数，正整数，影响训练速度和精度，默认为108 |
| `lightgbm_params.min_child_samples` | 叶节点最少样本数 | `20` | int类型，叶节点最少样本数，正整数，默认为20 |
| `lightgbm_params.reg_alpha` | L1正则 | `5.0` | float类型，L1正则化参数，非负浮点数，值越大模型权重越稀疏，默认为5.0 |
| `lightgbm_params.reg_lambda` | L2正则 | `125.0` | float类型，L2正则化参数，非负浮点数，值越大模型越平滑，默认为125.0 |
| `lightgbm_params.subsample` | 样本采样比例 | `0.539` | float类型，训练样本采样比例，范围为(0,1]的浮点数，用于防止过拟合，默认为0.539 |
| `lightgbm_params.subsample_freq` | 子采样频率 | `2` | int类型，子采样频率，正整数，表示每隔多少次迭代进行一次子采样，默认为2 |
| `lightgbm_params.colsample_bytree` | 特征采样比例 | `0.229` | float类型，每棵树特征采样比例，范围为(0,1]的浮点数，用于防止过拟合，默认为0.229 |
| `lightgbm_params.min_child_weight` | 叶节点最小权重和 | `17.0` | float类型，叶节点最小权重和，非负浮点数，用于防止过拟合，默认为17.0 |
| `lightgbm_params.scale_pos_weight` | 正负样本权重比 | `1.0` | float类型，正负样本权重比，>0，默认为1.0 |
| `lightgbm_params.n_estimators` | 树的数量 | `5` | int类型，提升迭代次数，即树的数量，默认为5 |
| `lightgbm_params.max_depth` | 最大深度 | `-1` | int类型，树的最大深度，-1表示不限制深度，正整数表示具体深度限制，默认为-1 |

### hpo_params（寻优搜索范围）

run_hpo 为 true 时，Optuna 在这些范围内搜索 LightGBM 参数。写法：`{"model_train": {"hpo_params": {"min_split_gain": 值}}}`

| 参数 | 中文名 | 默认值 | 说明 |
|---|---|---|---|
| `hpo_params.min_split_gain` | 最小分割增益范围 | `[0, 10, 1]` | list[int]类型，最小分割增益网格范围，每个值都是非负整数，用于防止过拟合，默认为[0,10,1] |
| `hpo_params.learning_rate` | 学习率范围 | `[0.03, 0.2]` | list[float]类型，学习率网格范围，每个值都是范围为(0,1]的浮点数，控制每次迭代的步长，默认为[0.03,0.2] |
| `hpo_params.num_leaves` | 叶子数范围 | `[8, 60]` | list[int]类型，每棵树的最大叶子数网格范围，每个值都是正整数，需要小于2^max_depth，默认为[8,60] |
| `hpo_params.max_bin` | 最大分箱数范围 | `[20, 350]` | list[int]类型，特征离散化的最大箱数网格范围，每个值都是正整数，影响训练速度和精度，默认为[20,350] |
| `hpo_params.min_child_samples` | 叶节点最少样本数范围 | `[20, 100, 10]` | list[int]类型，叶节点最少样本数的网格范围；格式为[下界,上界,步长]，上下界相同表示固定值，默认为[20,100,10] |
| `hpo_params.reg_alpha` | L1正则范围 | `[0, 20.0]` | list[float]类型，L1正则化参数网格范围，每个值都是非负浮点数，值越大模型权重越稀疏，默认为[0,20.0] |
| `hpo_params.reg_lambda` | L2正则范围 | `[0, 200.0, 5]` | list[float]类型，L2正则化参数网格范围，每个值都是非负浮点数，值越大模型越平滑，默认为[0,200.0,5] |
| `hpo_params.subsample` | 样本采样比例范围 | `[0.2, 1.0]` | list[float]类型，训练样本采样比例网格范围，每个值都是范围为(0,1]的浮点数，用于防止过拟合，默认为[0.2,1.0] |
| `hpo_params.colsample_bytree` | 特征采样比例范围 | `[0.2, 1.0]` | list[float]类型，每棵树特征采样比例网格范围，每个值都是范围为(0,1]的浮点数，用于防止过拟合，默认为[0.2,1.0] |
| `hpo_params.subsample_freq` | 子采样频率范围 | `[1, 10]` | list[int]类型，子采样频率网格范围，每个值都是非负整数，表示每隔多少次迭代进行一次子采样，0表示不进行子采样，默认为[1,10] |
| `hpo_params.min_child_weight` | 叶节点最小权重和范围 | `[1.0, 20.0, 0.5]` | list[float]类型，叶节点最小权重和网格范围；格式为[下界,上界,步长]，每个值都是非负浮点数，默认为[1.0,20.0,0.5] |
| `hpo_params.n_estimators` | 树的数量范围 | `[500]` | list[int]类型，提升迭代次数网格范围，每个值都是正整数，即树的数量，默认为[500] |
| `hpo_params.max_depth` | 最大深度范围 | `[-1, -1]` | list[int]类型，树的最大深度网格范围，每个值都是正整数或-1(不限制深度)，默认为[-1,-1] |
| `hpo_params.scale_pos_weight` | 正负样本权重比范围 | `[1.0, 1.0, 0.1]` | list[float]类型，正负样本权重比的网格范围；格式为[下界,上界,步长]，上下界相同表示固定值，默认为[1.0,1.0,0.1] |

### 参数之间的规则（make_config.py 会检查）

- optimization_targets：single 模式写 1 项，multi 模式写 2～3 项；dataset 只能是 test 或 data/ 下真实存在的 OOT 名称（如 oot_main）。
- lightgbm_params.num_leaves 不能超过 2^max_depth（max_depth 为 -1 时不限制）。
- 分组参数（如 lightgbm_params）只提交本次指定的子参数，未指定项取本次确认的参数来源。lr_scorecard_params.adj_rules 整体替换。
<!-- 参数表结束 -->

## 作用与前置条件

要求前三个环节成功且未过期，且入模特征非空。同一工作目录保存当前一次训练结果；切换模型会重建训练产物，并使旧评估过期。需要保留多模型历史时使用不同工作目录，不能把旧文件混入当前结果。

## 三类模型的实际行为

当前行内测试沙箱未安装 AutoGluon，暂不开放相关训练与评估。保留下列参数供查阅历史结果，不推荐启动、不安装依赖。

| 模型 | 使用的参数与主要产物 | 解读重点 |
|---|---|---|
| LightGBM | lightgbm_params；可选 Optuna 单/多目标及 hpo_params；model.pkl、model.pmml、final_model_fea.json | train/test/主验证集表现、寻优目标和入模特征来源 |
| AutoGluon | autogluon_params；比较后台支持的八类算法；leaderboard 和可选 predictor | 使用本次实际模型名称和排名，未成功训练的算法不算完成 |
| LrScorecard | lr_scorecard_params；自动或人工分箱、WOE、细筛、逐步回归、LR；LR 子目录中的模型、分箱表、评分表和 Excel | 每一步特征数量、实际入模变量、分箱、系数及验证口径 |

LightGBM 的 run_hpo、n_trials、hpo_params 不控制评分卡或 AutoGluon。AutoGluon 未保存 predictor 时，允许查看训练对比，但不能继续模型评估。
训练早停 test、寻优目标集、最终报告主验证集可能不同，按输出明确名称；不能把使用 OOT 寻优后的 OOT 当成从未参与选择的独立验证集。

## 当前 LightGBM 寻优约束的真实口径

参数表保留原接口名称，但 `ks_gap_threshold` 不能解释为“最终模型保证满足 train/test 的绝对 KS 差上限”。当前后台实际为：
- trial 的约束检查带符号的 `KS_train - KS_test <= threshold`，还检查 test 分箱单调性；不是绝对差。
- 最终选解优先使用 `oot_main`，没有它时才使用 test。即使 optimization_targets 明确指定 test，也不改变最终选解数据集。
- 合格候选还要求选解集的 gap 不超过阈值、分箱单调、训练 KS 严格大于该集 KS，以及 PSI 不超过 0.2。
- 先选合格的 Pareto 候选，再找全量完成 trial 中的合格候选；仍找不到时，会忽略条件，回退到选解集 KS 最高的候选。程序成功不代表约束满足。

用户要求硬约束，例如“最终必须满足 abs(train KS − test KS) ≤ 0.05，无合格候选就停止”，当前开放参数无法实现。执行前说明冲突，不把仅设置 ks_gap_threshold=0.05 的方案描述为满足这项要求；不能靠移走 OOT、增加轮数或调整措辞默默改变用户目标。

读取本次结果中的最终选解数据集和选解说明，必要时核对已保存的试验明细或日志。出现回退时说明哪项要求尚未证实。寻优次数可能是配置预算，不能把设置 10 次或曲线节点数当成实际完成次数。

普通模式与 HPO 的树数参数分开：当前普通模式模板为 5；HPO 默认候选 [500] 覆盖普通树数，并使用早停，最终采用的树数可能少于 500。“改为 100 棵树”时先核对本次 run_hpo。本次开启寻优时不能承诺只改 lightgbm_params.n_estimators 就能生效。

## 用户说法与参数

| 用户说法 | 本次 --config-changes 请求 |
|---|---|
| “用 LightGBM，100 棵树，2 线程” | `{"model_train":{"model_select":"LightGBM","lightgbm_params":{"n_estimators":100,"n_jobs":2}}}` |
| “单目标，以 test 的 KS 寻优 5 次” | `{"model_train":{"model_select":"LightGBM","run_hpo":true,"n_trials":5,"optimization_mode":"single","optimization_targets":[{"dataset":"test","metric":"ks"}]}}` |
| “LR 评分卡，用等频分箱” | `{"model_train":{"model_select":"LrScorecard","lr_scorecard_params":{"binning_method":"quantile"}}}` |

人工分箱 adj_rules 整体替换。在同一份待确认需求中修改单个变量时，保留这份需求中的其他变量并展示完整规则。除明确沿用外，新需求从模板开始，score_scale 也只覆盖本轮指定项。勿将其与评估的 pdo/p0 混用。

## 复现文件与参数优先级

预检按本次训练算法核对 `data/model_train_spec_lightgbm.json` 或 `data/model_train_spec_lrscorecard.json` 的影响。优先看本步 notes，有疑点时只读对应文件。非空 use_features 优先于筛选名单；非空 model_params 会覆盖基础参数，LightGBM 还会跳过 HPO。
将这种影响放入需求确认。若与本次请求冲突，先让用户选择复现现有文件或更新/移走该文件，不宣称普通参数覆盖了复现文件。输出 JSON 中的特征与参数来源是最终解读依据。

## 固定报告

**④ 模型训练报告**　按[统一规则](first-use.md#对话中的环节报告)展示摘要、AI 分析（仅供参考）和本步 HTML 产物卡。

- **对话**　先说算法和实际入模数。若已寻优，从“超参数寻优信息”给出寻优方式、目标、完成试验数、可行解数（满足全部选解条件）和最终选解集。不能用前沿数或 KS 曲线点数代替可行解数，记录缺失不猜。注明推荐试验编号或备选原因，用最终拟合的“数据集指标对比”列一张“数据集｜KS｜AUC｜与训练集的 KS 差｜PSI”表。未寻优时省略试验信息，其他算法依实有指标展示。
- **HTML**　报告前部的「模型训练设置」列明入模特征来源和数量。启用寻优时，同时展示寻优方式、计划轮数、各项目标和最终选解数据集。寻优目标和最终选解可能使用不同数据集，均按本次实际记录展示。模型性能指标展示最终模型的各集表现和关键参数。LightGBM 的概率等频十分箱按预测风险分组，实际箱数以结果为准。特征重要性按全模型分裂总次数计算，前 15 名不再归一化。有中文名优先展示。点击特征联动单变量分箱图，缺数据时不自行重新分箱。
- **超参数寻优**　放在训练结果最后。性能指标默认展示本次推荐模型，有回退提示时说明为本次备选模型。仅在本次结果提供“推荐试验编号”时才标试验编号，不按 KS 峰值、参数相似度或行号猜测。有本次 `optuna_trials.csv` 的有效记录时，悬停节点看 KS，点击查看该次试验的实际参数和已保存的 Lift 等指标。左侧显示全部数据集指标，右侧显示试验参数与一条可复制的重训提示。点击不改定版模型及报告概览。
- **HTML 试验比较**　默认展示达标模型，切换至未达标复核可看落选原因。排除无效记录、合并完全重复的记录后，按选解集 KS 降序各取前 30，数量不足时展示本组全部可比较试验。有效的选中试验若在前 30 名外，替换所属组最后一名并标注原排名。选解集 KS 和 KS 差值都相同的入选试验共用一个圆点，各自保留编号和参数。点内数字表示试验数，无数字表示 1 次，点击可切换编号。完整记录按需在重训前下载，见[工作区报告管理](first-use.md#工作区报告管理)。
- **复用试验参数**　用户可一键复制所选试验的重训提示到 AIWork。按新需求核对项目、有效特征和可用参数。将报告中单层 JSON 的参数映射到 `lightgbm_params`，指定 `model_select=LightGBM`、`run_hpo=false`。按同版模板覆盖这些项，保留原精度，不再叠加上轮配置。核对版本、样本、特征顺序和复现文件覆盖。用所选试验记录的 n_estimators，不按早停后的实际树数改写它。缺项或冲突先说明。原项目重训会替换旧模型并使评估失效。预检后展示需求确认，用户明确确认才执行。
- **参数解释（AI，仅供参考）**　仅依据结果 JSON 中“模型性能指标 → 模型关键参数”的实际键值，为每项生成 `parameter_notes`。每项用一两句说明该值控制什么、与其他实参如何共同生效、可能影响什么。结合学习率和实际树数解释更新步长，结合采样频率解释采样比例是否生效。不要照搬参数词典、搜索范围或某轮候选值，也不要把表现变化归功于单个参数。
- **分析重点**　推荐模型的区分能力能否延续，哪些证据还不充分？
  - **泛化表现。** 对照最终模型在训练、测试与主验证集的 KS、AUC 和可用的 PSI，明确参照集。区分表现减弱与分布变化，避免把差距直接归因于过拟合。
  - **排序质量。** 比较概率分箱的高低风险端坏率、坏样本数与可用的 Lift，定位相邻逆序是否跨集重现。先核对有效箱数与 Lift 定义，不能把训练期指标改称评估的累计 Lift。
  - **变量依赖。** 结合全量非零特征数、头部重要性占比和相应分箱，判断是否依赖少数变量。只有前 15 名时不推断全部非零数量。重要性不能单独说明作用方向或因果关系。
  - **选解依据。** 结合参数、实际树数、寻优记录和回退说明，解释哪项约束或表现值得复查。写明哪些集合参与早停、寻优或选解。若 OOT 已参与选解，指出仍需未参与选模的后续样本复核。提出评估阶段需追踪的具体分箱或指标，不仅建议继续调参。
- 评分卡使用自身训练分箱，和筛选期口径区分。AutoGluon 展示实际模型排名与保存状态，不把 leaderboard 的 score_val 当成 KS。

仅示意 `parameter_notes` 的写法。若最终参数中只有 `subsample=0.8` 和 `subsample_freq=0` 两项，在训练交付请求中合并以下字段。实际键名和解释须由本次结果生成。

```json
{"parameter_notes":{"subsample":"采样比例设为 80%，但采样频率为 0，本轮没有按这一比例抽取样本。","subsample_freq":"0 表示关闭按轮行采样。若要比较抽样效果，需同时核对采样频率和比例。"}}
```

## 结果与明细

LightGBM 读取模型性能指标、寻优信息和特征重要性；重要性 JSON 可能只列前 15 个，完整表为 `outputs/model_train/outputs/feature_imp.csv`。
预测值过少、分箱退化或 Lift 含 nan/inf 时，直接说明报告局限。当前单调性函数在有效分箱不足两个时也可能返回“零违背”，不能解释成十分箱单调性良好；必须同时看实际分箱数量与有效值。特征重要性中只有少数非零变量，与筛选阶段保留了多少变量是不同事实。
AutoGluon JSON 排名可能只列前 15 个，完整表为 `outputs/model_train/outputs/autogluon_leaderboard.csv`。具体模型名从这次排名读取。
评分卡的 IV 来自训练评分卡分箱，PSI 按训练切点比较主验证集（优先 oot_main，否则 test）与 train；不能与特征筛选阶段数字直接对照判错。查看 `outputs/model_train/LR/outputs/` 的 binning_review.csv、binning_detail.csv、scorecard_points.csv；完整报告在 `LR/report/评分卡模型报告.xlsx`。

## 推荐下一步与失败处理

仅在本次授权范围结束时按[统一交互格式](first-use.md#环节指引与推荐问)提示下一步可评估区分能力与稳定性。评分卡分支复用本次训练结果生成摘要。

LightGBM 推荐问候选（选择后仍需标准需求确认）：
1. “使用默认评估参数，评估刚训练的模型。”
2. “评估刚训练的模型，将 Lift 分箱数设为 20。”
3. “评估刚训练的模型，不生成后台评估 Excel。”
4. LightGBM：“重新训练 LightGBM，关闭寻优，树数设为 50。”

前两项在 LightGBM 分支需于确认清单说明 Excel 复现拟合；第三项对应 `gen_eval_report=false`，仍有 JSON/Markdown/HTML 摘要。已有明确“不拟合”要求时不能推荐相冲突的默认报告方案。
评分卡只给有效选项，例如“生成本次评分卡评估摘要”“重新训练评分卡，改用等频分箱”；不要凑四项，不推荐用评估参数调整评分卡。模型未保存、硬约束未满足或退化分箱时先说明限制，必要时给训练纠正选项，不暗示评估能修复训练问题。

PMML 缺失是 LightGBM 训练交付失败，即使已有 JSON 也不能放行。评分卡 list.remove 异常属于已知依赖边界，不自行删样本、改算法或升级包。训练数据单一标签、空特征、内存不足、Java 异常均按日志证据处理。AutoGluon 限时导致部分模型失败时如实说明实际排名，不承诺所有算法都已成功。
