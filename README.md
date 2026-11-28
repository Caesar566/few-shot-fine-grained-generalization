# A03 小样本细粒度鸟类分类的跨数据集泛化

本项目以 CUB-200-2011 为源域、NABirds 为目标域，研究当目标物种只有少量标注样本时，模型能否区分外观相近的鸟类。实验围绕两个因素展开：ResNet-18 学到的特征表示，以及 ProtoNet 使用的匹配方式。研究设计见 [开题报告](docs/reference/A03_模式识别开题报告.pdf)。

## 研究目标与技术路线

- 比较随机、ImageNet 监督预训练与 SimCLR 初始化，并测试冻结主干后训练轻量线性 Adapter 的效果。
- 比较全局余弦原型、平方欧氏距离和共享收缩对角马氏距离，以及 DN4 Top-3 局部匹配和全局与局部融合。Stage 07 的融合在每个 query 的类别分数上做 z-score，再按 0.5/0.5 固定加权。
- 在控制评估任务和训练条件后，考察哪些改动对跨数据集准确率影响更大，以及相对指定 ProtoNet 基线是否达到 5 个百分点的提升目标。

## 数据集与评估协议

| 数据集 | 划分与用途 |
| --- | --- |
| CUB-200-2011 | 项目类别划分包含训练 100 类 / 5,890 张、验证 50 类 / 2,947 张、历史测试 50 类 / 2,951 张。Stage 07 使用 `cub_clean_v1` 训练清单，并将 **CUB Val** 作为跨数据集对照。早期 CUB test 结果见 [历史报告](reports/cub_study_v1.md)。 |
| NABirds | 原数据包含 48,562 张图和 555 个视觉类别，视觉类别可含年龄或性别子类。实际评估从官方 test split 取图，447 个保留视觉类别归并为 **317 个物种、19,307 张图**。 |

CUB 与 NABirds 分别冻结 600 个 5-way 1-shot 和 600 个 5-way 5-shot 任务，每个类别有 5 个 query。各方法在同一域内共享任务。两个 shot 的 query 一致，1-shot support 嵌套于 5-shot support。两个数据集的类别池与任务各自独立，泛化差以同一训练种子下的 NABirds 准确率减 CUB Val 准确率计算。训练预算实验使用 1-shot 训练的检查点复评 5-shot。详见 [Stage 07 协议](docs/stage07_ablation.md)。

### NABirds 物种筛选与正式评估

已运行的协议使用 Cornell eBird v2026 固定分类表，将视觉子类映射到物种，并以 CUB Train 物种的保守分类集合为排除约束。555 个视觉类中，90 类因分类语义重叠排除，18 类因旧名未知或冲突排除。候选图像还经过 SHA256 内容检查。类级映射及排除理由见 [映射审计](outputs/stage06_nabirds/protocol/visual_mapping_audit.csv)、[物种表](outputs/stage06_nabirds/protocol/species_mapping.csv)和[协议审计](outputs/stage06_nabirds/protocol/audit_summary.json)。

自动准备脚本负责生成清单和任务，正式评估使用提前冻结的检查点和任务完成了模型推理。该协议记录为 `human_reviewed=false`。仓库另有人工审核流程，要求人工确认物种映射后生成对应清单。自动审核结论仍受分类名称、同义名和外部预训练数据可核查性的限制。见 [已运行的自动评估协议](docs/stage06_nabirds_automatic.md)和[人工审核流程](docs/nabirds_protocol.md)。

## 已完成的研究工作（2026-11-28）

- 已完成 CUB 数据划分与去重审计、监督与 episodic 基础实验、度量对照，以及 CUB 验证任务上的 DN4 改进与错误复核。
- 已完成 Stage 06 冻结配置的 NABirds 跨数据集评估，Stage 07 在固定任务上补齐多种子对照。
- 已完成 Stage 07 四组消融、种子 **42、43、44** 的结果统计、显著性检验、混淆分析和最终实验验收。[Stage 07 最终验收](outputs/stage07_ablation/STAGE07_FINAL_ACCEPTANCE.md)

## Stage 07 消融实验成果

| 组别 | 对照内容 | 结果 |
| --- | --- | --- |
| A 骨干与初始化 | 同一 ResNet-18 架构和全局余弦，比较随机、ImageNet、SimCLR 初始化的监督表征训练 | [骨干消融](outputs/stage07_ablation/backbone_ablation.csv) |
| B 距离度量 | 同一特征与任务上比较平方欧氏、余弦及共享收缩对角马氏。包含 800-episode 轻量适配主轨和监督表征对照 | [距离消融](outputs/stage07_ablation/distance_ablation.csv) |
| C 训练 episode 预算 | 冻结余弦 ProtoNet 锚点（0 episode）与轻量 Adapter 的 90、400、800 episode 对照 | [预算消融](outputs/stage07_ablation/training_budget_ablation.csv) |
| D 特征表示 | 在各初始化下比较全局余弦、DN4 Local Top-3 和等权融合 | [表示消融](outputs/stage07_ablation/representation_ablation.csv) |

结果表提供逐种子准确率、均值、样本标准差（SD）和 95% Student-t 置信区间。配对检验以训练种子为单位，固定模型的 episode 检验另行记录，报告 Holm 校正结果。0-episode 冻结锚点为确定性对照，和三种子训练结果比较时采用单样本检验。见 [逐种子记录](outputs/stage07_ablation/seed_summary.csv)、[总表](outputs/stage07_ablation/overall_summary.csv)、[显著性检验](outputs/stage07_ablation/significance_tests.csv)和[统计审计](outputs/stage07_ablation/STAGE07_R1_STATISTICAL_AUDIT.md)。

## 实验结果与研究结论

**NABirds 官方测试任务的代表性结果**。表中 1-shot 均值、SD 和 95% CI 均来自三种子结果，SD 单位为百分点。

| 设置 | 1-shot 均值 ± SD | 1-shot 95% CI | 5-shot 均值 |
| --- | ---: | ---: | ---: |
| ImageNet 初始化监督表征，全局余弦（D） | 77.93% ± 0.51 | 76.66%–79.20% | 91.07% |
| 同一表征，DN4 Local（D） | 72.79% ± 0.76 | 70.89%–74.68% | 87.19% |
| 同一表征，等权融合（D） | 76.77% ± 0.63 | 75.20%–78.33% | 90.61% |
| ImageNet 初始化，800-episode Adapter，全局余弦（B/C） | 78.91% ± 0.24 | 78.31%–79.51% | 90.90% |

- **特征表示的差异在本实验中更大。** 固定全局余弦匹配时，NABirds 1-shot 的随机、SimCLR、ImageNet 初始化分别为 54.18%、61.32%、77.93%，最高与最低差 23.75 个百分点。固定 800-episode 特征时，余弦较平方欧氏和马氏分别高 4.90 和 6.34 个百分点。两组实验采用不同训练设置，这些效应量说明本项目中的观察幅度，因果归因限于各组内部的对照。[初始化表](outputs/stage07_ablation/backbone_ablation.csv) · [距离表](outputs/stage07_ablation/distance_ablation.csv)
- **轻量适配的提升取决于基线。** NABirds 1-shot 中，冻结余弦锚点为 73.28%，90、400、800 episode 依次为 76.96%、78.34%、78.91%。800 episode 相对 0 episode 提升 **5.63 个百分点**（差值 95% CI 5.03–6.23，Holm 校正后 *p*=0.0031）。同一 800-episode 特征下，余弦相对平方欧氏提升 **4.90 个百分点**（Holm 校正后 *p*=0.0028），未达到 5 个百分点。[预算表](outputs/stage07_ablation/training_budget_ablation.csv) · [检验记录](outputs/stage07_ablation/significance_tests.csv)
- **等权融合的收益有限。** 它高于单独 DN4，但低于全局余弦。NABirds 1-shot 低 1.16 个百分点（Holm 校正后 *p*=0.0058），5-shot 低 0.46 个百分点（校正后 *p*=0.1741）。CUB 上另有范数门控融合探索，配对区间仍含零，结果适用于相应的 CUB 验证任务。[表示表](outputs/stage07_ablation/representation_ablation.csv) · [CUB 错误复核](reports/cub_candidate_error_analysis_2026-11-13.md)
- **跨数据集差距在 1-shot 更明显。** 800-episode 余弦 ProtoNet 的 CUB Val / NABirds 均值分别为 81.07% / 78.91%（1-shot，−2.16 个百分点）和 92.36% / 90.90%（5-shot，−1.46 个百分点）。差距同时受图像来源、类别池和任务难度影响。[泛化差距表](outputs/stage07_ablation/generalization_gap.csv)

## 失败案例与局限

错误案例中可见背景纹理相似、视角或尺度差异、树枝遮挡和近缘物种混淆。均匀局部匹配容易受到背景干扰是与观察相符的解释，现有案例不足以确认其因果贡献。三种子区间反映本实验条件下的波动，对训练配方变化和新种子仍有不确定性。NABirds 采用自动分类筛选，预训练图像或物种重叠也尚未完全排查。详见 [失败分析](outputs/stage07_ablation/failure_analysis.md)和[预训练审计](reports/cub_pretraining_audit_2026-11-05.md)。

## 科研档案与复现导航

| 档案 | 内容 |
| --- | --- |
| [Stage 07 最终验收](outputs/stage07_ablation/STAGE07_FINAL_ACCEPTANCE.md) · [实验成果目录](outputs/stage07_ablation/) · [运行记录](outputs/stage07_ablation/run_record.json) | 四组消融、统计检验、混淆矩阵、失败分析和图表 |
| [复现说明](docs/stage07_ablation.md) · [配置](configs/stage07_ablation.json) · [运行入口](scripts/run_stage07_ablation.py) | 任务协议、权重来源、训练预算和汇总命令 |
| [工程状态](PROJECT_STATUS.md) · [报告索引](reports/README.md) · [输出索引](outputs/README.md) · [协议索引](docs/README.md) | 研究进展及项目目录 |
| [实验档案索引](FINAL_EXPERIMENT_INDEX.md) · [2026-11-09 研究快照](RESEARCH_STATUS_20261109_FINAL.md) | CUB 统一训练及候选模型的阶段记录 |
| [结果重新核算](EXPERIMENT_RESULT_RECONCILIATION.md) · [模型定义审计](MODEL_DEFINITION_AUDIT.md) | CUB 消融记录核对、模型定义与参数量 |
| [数据划分审计](reports/DATA_SPLIT_AUDIT.md) · [CUB 去重清单](data/splits/cub_clean_v1/dedup_manifest.json) | 划分边界、图像重复检查及可复现清单 |
| [工程维护日志](reports/CLEANUP_LOG.md) · [存储审计](reports/DRIVE_LOCATION_AUDIT.md) | 历史资产及目录记录 |

复现实验需要 Python 3.11、原数据和与记录哈希一致的检查点。先用 `uv sync` 安装依赖，再按复现说明核对配置和输入。仓库提供可直接查阅的清单、逐种子统计和实验结果。
