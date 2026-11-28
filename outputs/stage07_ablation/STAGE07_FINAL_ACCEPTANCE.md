# Stage 07 课程项目最终实验验收报告 (STAGE 07 FINAL ACCEPTANCE)

**验收结论状态**: **`PASS`**（课程硬性实验、指标、重复种子、统计检验、失败分析与研究结论要求全部真实完成，无阻塞项）\
**验收日期**: 2026-11-25\
**工程目录**: `D:\YMU\class\project\few-shot-fine-grained-generalization`\
**当前分支**: `codex/integrate-team-updates-20261121`（未推送 GitHub，Stage 01–06 成果及 149 个历史 `best.pt` 100% 完好保留）\

---

## A. 消融实验验收（4 组完整真实实验，满足 ≥3 组硬性要求）

| 消融组 | 对照设置 | 训练随机种子 | 评估协议 | 完成状态 | 核心结果文件 |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **消融 A：特征骨干及初始化** | A1 Random / A2 ImageNet / A3 SimCLR (统一 ResNet-18 + Global Cosine) | `42, 43, 44` (`42` 复用 Stage04–06，`43/44` 同协议补齐) | CUB Val 600 ep + NABirds 600 ep (1-shot & 5-shot) | **已完成** | [`backbone_ablation.csv`](backbone_ablation.csv) |
| **消融 B：距离度量方式** | B1 Squared Euclidean / B2 Cosine / B3 Train-Shared Diag Mahalanobis ($\alpha=0.1$) | `42, 43, 44` (含 800-ep 少样本主轨全 3 种子双数据集 + Stage04 监督轨核验) | 同一冻结特征、同一 Support/Query 600 ep (CUB Val + NABirds) | **已完成** | [`distance_ablation.csv`](distance_ablation.csv) |
| **消融 C：训练 Episode 数量** | C0=0 (冻结锚点) / **C1=90 / C2=400 / C3=800 Episodes** (5-way 1-shot 嵌套前缀轨迹) | `42, 43, 44` (3 独立训练种子 × 真实保存检查点) | CUB Val 600 ep + NABirds 600 ep (1-shot & 5-shot 跨 Shot 复评) | **已完成** | [`training_budget_ablation.csv`](training_budget_ablation.csv) |
| **消融 D：全局/局部/融合表示** | D1 Global Cosine / D2 DN4 Local (Top-3) / D3 Row-ZScore 0.5 Fusion | `42, 43, 44` × 3 种初始化 (`42` 复用 Stage05–06，`43/44` 补齐) | CUB Val 600 ep + NABirds 600 ep (1-shot & 5-shot) | **已完成** | [`representation_ablation.csv`](representation_ablation.csv) |

---

## B. 统计要求验收

- **至少 3 个独立训练随机种子 (`42, 43, 44`)**：全部核心结论（消融 A、B、C、D）均基于 `42, 43, 44` 三个独立训练种子计算，严格区分了**独立训练种子层面（$n=3$）**与**固定模型下配对评估任务层面（$n=600$）**，绝未将 600 个测试 Episode 冒充 600 次独立训练。
- **Mean ± SD 与 95% CI**：在 [`overall_summary.csv`](overall_summary.csv) 及各分表中完整报告了三种子独立成绩、样本标准差（`ddof=1`）及双侧 Student-$t$ 95% 置信区间（$df=2$）。
- **统计显著性检验与高精度 $p$ 值**：在 [`significance_tests.csv`](significance_tests.csv)（Stage 07-R1 修订后共 240 行检验记录）中采用对数生存函数（`scipy.stats.t.logsf` / `norm.logsf`）与未截断自然对数空间 **Holm 逐步校正**，彻底消除了浮点下溢导致的 `p=0.0`（全部 240 行中 `p=0` 数量为 **0**），新增 `log10_p_value` 与可读字段 `p_value_display`。对确定性冻结基线 `C0=0 Episodes`（无独立训练重复），明确采用针对固定基线的**单样本 $t$ 检验（`one_sample_t_test_against_fixed_baseline`）**，不将固定基线零方差包装为三次独立训练。同时如实说明了 $n=3$ 时非参数符号秩检验双侧最小可达 $p=0.25$ 的统计功效局限。

---

## C. 量化评价指标验收（共 7 项指标 + 双层混淆矩阵，满足 ≥3 项硬性要求）

1. **Accuracy（主指标）**：完整覆盖全部配置、种子、数据集与 Shot。
2. **Macro-F1（分类必报指标）**：同时报告逐 Episode 平均 Macro-F1 与真实物种汇总级 Macro-F1（明确区分平均范围，不混用）。
3. **跨数据集准确率差（泛化指标，`NABirds − CUB Val`）**：完整汇总于 [`generalization_gap.csv`](generalization_gap.csv)。
4. **95% 置信区间（鲁棒性/不确定性指标）**：同时提供训练种子级与 Episode 采样级 95% CI。
5. **推理与训练效率（效率指标）**：记录单图特征提取耗时（`ms/image`）、单 Episode 分类耗时（`ms/episode`）、GPU 显存峰值（`MiB`）及各训练预算实际训练耗时（`s`）。
6. **NLL 与 ECE（校准补充指标）**：全部新评估配置均完整计算并汇总于 [`metrics_summary.csv`](metrics_summary.csv)。
7. **混淆矩阵（分类必报指标）**：通过真实样本映射恢复全局物种 ID，导出机器可读的 **50×50 CUB Val 物种混淆矩阵**（[`confusion_matrix_cub_val_species.csv`](confusion_matrix_cub_val_species.csv)）、**317×317 NABirds 物种混淆矩阵**（[`confusion_matrix_nabirds_species.csv`](confusion_matrix_nabirds_species.csv)）、Top-20 易混淆物种对（[`confusion_top_pairs.csv`](confusion_top_pairs.csv)）以及明确标注语义边界的 **5×5 Episode 局部槽位诊断矩阵**（[`confusion_matrix_episode_slots.csv`](confusion_matrix_episode_slots.csv)）。

---

## D. 失败实验与错误分析验收

- 在 [`failure_analysis.md`](failure_analysis.md) 及 [`figures/fig07_failure_cases_panel.png`](figures/fig07_failure_cases_panel.png) 中，如实报告并深入剖析了 **DN4 Local (`72.79%`) 与 0.5/0.5 Fusion (`76.77%`) 未能超越 Global Cosine (`77.93%`)** 以及 **1-shot 马氏距离 (`72.57%`) 劣于余弦相似度 (`78.91%`)** 两组未达预期结果，结合 NABirds 官方测试集真实错误照片分析了背景草地/水面纹理干扰、视角尺度失配、树枝遮挡与同属近缘物种混淆。

---

## E. 研究目标达成度与核心研究问题结论

1. **关于“相对于基础原型网络提升至少 5 个百分点”研究目标的诚实核验（双基线并行呈现）**：
   - **A. 主要对照基线 —— 0-Episode 冻结余弦 ProtoNet**（仅改变是否进行 5-way 1-shot Episodic 轻量适配）：
     - NABirds 1-shot：`73.28%` $\to$ **`78.91%`**，提升 **`+5.63 个百分点`**（单样本 $t$ 检验 $p=6.12\times 10^{-4}$, Holm-$p=0.0031$）—— **达到 ≥5 个百分点目标**（CUB Val 1-shot 提升 `+8.08 pp`）。
   - **B. 传统距离度量基线 —— 同一 800-Episode 特征下的平方欧氏 ProtoNet**（仅改变距离度量）：
     - NABirds 1-shot：`74.01%` $\to$ **`78.91%`**，提升 **`+4.90 个百分点`**（配对 $t$ 检验 $p=0.0017$, Holm-$p=0.0028$）—— **严格报告为 `+4.90 pp`，不四舍五入为 `5.00 pp`**（距 +5.00 pp 差 `0.10 pp`；CUB Val 1-shot 提升 `+6.80 pp`）。
   - **补充对照 —— Stage 06 训练后全局余弦原型网络（`77.93%`）**：
     - 主线冻结 `DN4 Local`（`-5.14 pp`）与 `0.5/0.5 Fusion`（`-1.16 pp`）均**未达到** `+5.00 pp` 提升目标；即便是本地补充研究中表现最优的 `M3c` 在 CUB Val 上相对 `M1` 亦仅为 `+1.56 pp`。因此不作“所有基线下均达标”的无条件宣称。
2. **核心研究问题回答与实验边界（“小样本细粒度模型的泛化瓶颈在特征还是在对齐方式？”）**：
   - 在当前实验范围内，**特征表示质量对跨数据集泛化能力的影响幅度明显更大**（骨干初始化 NABirds 1-shot 跨度达 **`+23.75 pp`**），而**方向归一化对齐（余弦 vs 欧氏/马氏 `+4.90 ~ +6.34 pp`）是 1-shot 下的关键次要因素**，这并不意味着对齐方式、训练预算或前景筛选没有作用。
   - **协议边界声明**：消融 A（骨干初始化）采用 50-Epoch 监督表征学习，消融 C（训练预算）采用冻结骨干 + 轻量线性适配；两组实验用于受控研究不同因素，不应将不同训练体系下的效应量直接视作严格等价的因果贡献。

---

## F. 工程完整性核验

- **D 盘唯一工程目录约束**：全部代码、虚拟环境、解压后的 `data/raw/nabirds`、特征缓存 `data/cache/stage07_features`、模型检查点、CSV/JSON 与图表 100% 位于 `D:\YMU\class\project\few-shot-fine-grained-generalization\`，C 盘零项目产物写入。
- **历史资产保护**：Stage 01–06 全部正式文件未修改、未覆盖；全工程原有 149 个历史 `best.pt` 权重文件 100% 保留（现共新增 6 个 Stage 07 监督检查点 + 18 个预算节点检查点）；Git 备份分支 `backup/pre-team-update-20261121` 与 `stash@{0}` 完好保留；未推送 GitHub。
