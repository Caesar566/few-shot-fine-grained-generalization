# 研究报告与实验档案导航 (`reports/README.md`)

本目录是本课题“少样本细粒度图像分类与跨数据集泛化研究”（基于 CUB-200-2011 与 NABirds）的成果归档与文档统一入口。

---

## 1. 核心报告与审计导航

- [工程状态与目录](../PROJECT_STATUS.md)
- [Stage 07 最终实验验收](../outputs/stage07_ablation/STAGE07_FINAL_ACCEPTANCE.md) · [统计审计](../outputs/stage07_ablation/STAGE07_R1_STATISTICAL_AUDIT.md) · [复现说明](../docs/stage07_ablation.md)
- [已完成的 NABirds 冻结协议评估](../docs/stage06_nabirds_automatic.md) · [物种筛选审计](../outputs/stage06_nabirds/protocol/audit_summary.json)
- [2026-11-13 CUB 候选模型错误分析](cub_candidate_error_analysis_2026-11-13.md)及[物种混淆与配对计数](records/cub_candidate_error_summary_20261113.json)

| 报告名称 | 存储路径 | 核心内容与科研结论 |
| :--- | :--- | :--- |
| **全周期实验最终索引** | [`../FINAL_EXPERIMENT_INDEX.md`](../FINAL_EXPERIMENT_INDEX.md) | 贯穿 Stage 1 至 Stage 3 的实验目的、数据划分、模型变体、48 个检查点位置与准入状态总表 |
| **2026-11-09 研究状态快照** | [`../RESEARCH_STATUS_20261109_FINAL.md`](../RESEARCH_STATUS_20261109_FINAL.md) | 全面总结当前研究目标、数据集规范、正式模型、真实评测结果、统计局限与后续计划 |
| **模型定义真实性与参数审计** | [`../MODEL_DEFINITION_AUDIT.md`](../MODEL_DEFINITION_AUDIT.md) | 从源码与 48 个检查点物理核验模型定义，澄清 D2 真实数学定义、澄清 M3c 固定权重属性与 262k 参数量 |
| **实验结果重新核算与对齐报告** | [`../EXPERIMENT_RESULT_RECONCILIATION.md`](../EXPERIMENT_RESULT_RECONCILIATION.md) | 直接基于 2,880 行逐 Episode 记录重新核算 8 种模型指标，消除跨文档数据分歧，审计 Episode 独立性 |
| **数据划分一致性审计** | [`DATA_SPLIT_AUDIT.md`](DATA_SPLIT_AUDIT.md) | 澄清 CUB train (5,890) / val (2,947) 真实划分，查明报告笔误根因，确立正式数据清单 |
| **工程清理与维护日志** | [`CLEANUP_LOG.md`](CLEANUP_LOG.md) | 记录临时缓存清理范围、保留科研资产清单与工程磁盘体积变化 |
| **工程目录与存储隔离审计** | [`DRIVE_LOCATION_AUDIT.md`](DRIVE_LOCATION_AUDIT.md) | 审计工程路径、虚拟环境、预训练权重与缓存，确认全量严格位于 D 盘，C 盘零泄漏 |
| **DN4 改进与统一训练报告** | [`../DN4_IMPROVEMENT_REPORT.md`](../DN4_IMPROVEMENT_REPORT.md) | 记录单因素受控消融（A–E）及统一 120-ep 预算下三大类 8 种模型的训练与 CUB 验证确认结果 |
| **DN4 局部匹配诊断报告** | [`../LOCAL_MATCH_DIAGNOSTICS.md`](../LOCAL_MATCH_DIAGNOSTICS.md) | 针对 $7\times 7$ 局部描述子空间环带、背景负边际、范数显著性先验的系统性定量诊断 |
| **第一轮融合实验报告** | [`../DN4_FUSION_EXPERIMENT_REPORT.md`](../DN4_FUSION_EXPERIMENT_REPORT.md) | 早期冻结特征下 ProtoNet、马氏距离与原始 DN4 对比历史记录 |
| **早期项目审计记录** | [`../PROJECT_AUDIT.md`](../PROJECT_AUDIT.md) | 记录数据划分历史核查与训练预算对齐规范建议 |

---

## 2. 数据与资产存储指引

1. **原始数据与标注**：`data/raw/CUB_200_2011/`（包含官方 `images/`, `classes.txt`, `images.txt`, `bounding_boxes.txt` 等）。
2. **划分清单与法定依据**：
   - 划分文本：`data/splits/train_images.txt` (5,890 行), `val_images.txt` (2,947 行), `test_images.txt` (2,951 行，第一轮历史测试已使用)。
   - 正式清单 JSON：[`../data/manifests/cub_train_val_manifest_20261109.json`](../data/manifests/cub_train_val_manifest_20261109.json)。
3. **模型检查点与实验输出**：
   - 统一训练 48 个正式检查点：`outputs/cub_dn4_unified_v2/runs/<model_id>_5way_<shot>shot_seed<seed>/best.pt`。
   - 局部诊断图表与消融表：`outputs/cub_dn4_diagnostics_v2/`。
   - 历史探索记录：`outputs/cub_dn4_fusion_v1/`。
4. **结构化指标档案库**：
   - 存放于 `reports/records/`，包含历次运行记录、Episode 明细 CSV、逐种子汇总及独立审计 JSON。

---

## 3. CUB 局部匹配阶段成果

1. **DN4 局部度量诊断发现**：
   - 原始 DN4 采用 $1/49$ 空间等权平均，外圈 24 个边缘网格（占总数 48.98%）在 1-shot 下产生负判别边际（$-0.0173$），完全抵消了中心 9 个前景网格的正边际（$+0.0470$）；
   - 逐网格归一化抹平了 CNN 编码在特征范数中的显著性先验（中心范数 `51.55` vs 外圈 `25.13`），放大了背景噪声；
   - 径向尺度不变性（$\frac{\partial \hat{q}}{\partial \|q\|} \equiv 0$）导致线性 Adapter 无法单纯通过缩小背景网格模长来消除背景干扰。
2. **支持集范数中位数门控（D2: Support Norm Gate）被确立为最优改进方案**：
   - 阈值 $\tau_S$ 完全取自支持集局部向量范数中位数，无额外可学习参数；
   - 统一训练后，D2 局部模型（`M2d`）在 1-shot 确认集上达到 **`78.89% ± 3.42%`**（较原始 DN4 提升 **`+8.89 pp`**），在 5-shot 确认集上达到 **`90.67% ± 2.40%`**（较原始 DN4 提升 **`+6.89 pp`**），追平全局余弦 ProtoNet（`78.67%` / `90.89%`）。
3. **全局—局部双分支融合表现出温和的正向增益**：
   - 融合模型 `M3c` 采用严格固定线性加权（全局 0.75 + D2 局部 0.25，无 MLP 门控，参数量严格为 262,144）；
   - 在 1-shot 确认集上达到 **`80.22% ± 1.68%`**（超全局 ProtoNet `+1.56 pp`），在 5-shot 确认集上达到 **`91.56% ± 2.69%`**（超全局 ProtoNet `+0.67 pp`）；
   - **统计稳健性界定**：由于 3 种子配对差值的 95% 置信区间包含 0（1-shot CI `[-3.23, +6.34]`，5-shot CI `[-2.20, +3.54]`），应准确定性为“正向改进趋势”，尚不能声称绝对统计显著超越。

---

## 4. CUB 验证阶段核心候选模型

为后续第四阶段正式评估锁定了 3 个主力模型及 1 个对照基线：
1. **`M1_global_cosine_protonet`**：全局余弦原型基准。
2. **`M2a_dn4_local_baseline`**：原始 DN4 局部匹配（消融对照基准）。
3. **`M2d_dn4_local_support_norm_gate`**：基于支持集范数门控的最优局部改进模型。
4. **`M3c_fusion_support_norm_gate`**：全局与 D2 局部固定权重融合最佳候选模型。

本节是 CUB 验证阶段的候选档案。Stage 06 已完成冻结配置的 NABirds 测试，Stage 07 评估选用的配置、结果及证据见 [Stage 07 验收](../outputs/stage07_ablation/STAGE07_FINAL_ACCEPTANCE.md)。CUB 历史测试已用于比较，新候选的独立确认依照 [独立评估协议](../docs/independent_eval_protocol.md)。
