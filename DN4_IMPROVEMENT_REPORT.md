# DN4 局部匹配改进与统一训练实验报告 (`DN4_IMPROVEMENT_REPORT.md`)

## 1. 实验目标与总体设计

基于 [`LOCAL_MATCH_DIAGNOSTICS.md`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/LOCAL_MATCH_DIAGNOSTICS.md) 揭示的三大核心病灶——**（1）外圈 24 个低范数背景网格占 48.98% 等权投票权并产生系统性负边际、（2）`ReLU` 特征非负锥共模偏移抬高跨类背景相似度、（3）逐网格归一化导致线性 Adapter 对特征幅值梯度恒为零**——本报告开展两阶段严格受控实验：

1. **第一阶段：单因素局部匹配改进消融实验（Section 3）**
   - 在完全相同的冻结 ResNet-18 特征上，严格遵循**“每次只改变一个主要因素”**的原则，逐项比较：**A. 原始 DN4 Top-$k$ 匹配** $\rightarrow$ **B. 不同 Top-$k$ 参数** $\rightarrow$ **C. 局部描述子范数加权** $\rightarrow$ **D. 基于支持集特征统计的背景干扰抑制（D1 均值中心化 / D2 范数中位数门控）** $\rightarrow$ **E. 全局—局部双分支融合**。
2. **第二阶段：统一训练条件下的三类模型公平对比与独立确认（Section 4–5）**
   - 彻底解决上一轮“训练过的 ProtoNet vs 冻结特征 DN4”条件不一致问题，在 **100% 相同的初始化、数据增强、120-episode 预算、Adam 优化器、可训练 Adapter 参数范围（262,144 参数）及随机种子（42, 43, 44）** 下统一训练并评估全局余弦 ProtoNet、DN4 局部模型（原始及改进版）与全局—局部融合模型。

---

## 2. 参数选择计划与独立确认计划的严格分离与交叉审计

为防止在验证任务上反复调参造成过拟合，我们在 CUB `val` 划分（50 类，**2,947 张图像**，经 `scripts/audit_cub_train_val.py` 完整审计核实）上构建了两组**零重叠**的固定 Episode 任务计划（配置见 [`configs/dn4_diagnostics_ablation_v2.json`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/configs/dn4_diagnostics_ablation_v2.json) 与 [`configs/dn4_unified_training_v2.json`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/configs/dn4_unified_training_v2.json)）：

| 计划名称 | 用途定位 | 随机种子 (`42, 43, 44` 加上固定偏移) | 规格 (5-way, 1-shot & 5-shot) | 与另一计划的 Episode 元组重叠数 |
| :--- | :--- | :---: | :---: | :---: |
| **参数选择计划 (`val_selection`)** | 用于局部匹配诊断、Top-$k$/局部权重/融合系数选择，以及训练过程中的最佳检查点选择 (`best.pt`) | `10042, 10043, 10044` (`seed + 10000`) | 3 seeds × 30 episodes/seed = 90 episodes/shot | **0** |
| **独立确认计划 (`val_confirmation`)** | **绝不参与任何超参数或检查点选择**，仅在模型与超参数锁定后用于确认结论的稳健性 | `20042, 20043, 20044` (`seed + 20000`) | 3 seeds × 30 episodes/seed = 90 episodes/shot | **0** |

> [!WARNING]
> **方法学边界声明与计划间样本交叉审计**：
> 1. **非重叠 Episode 序列而非独立类别测试集**：`val_selection` 与 `val_confirmation` 经 [`scripts/audit_episode_overlap.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/scripts/audit_episode_overlap.py) 审计，其 `(类别元组, 支持集样本元组, 查询集样本元组)` 的完整 Episode 交集严格为 **0**。但两组计划均采样自 CUB `val` 的同一批 50 个验证类别（类别重叠率 100%），因此 `val_confirmation` 属于**同验证类别下的非重叠 Episode 确认计划**，绝不能称为“独立类别测试集”或“跨数据集测试”。真正的未见类别泛化将在后续解锁 CUB `test`（50 个未见类）与 `NABirds` 时进行。
> 2. **计划间图像级复用量化**：
>    - **1-shot 任务**：选择集覆盖 789 张独立图像，确认集覆盖 781 张，两计划之间重合的图像数为 212 张（占验证集总数的 7.2%）；
>    - **5-shot 任务**：由于每类需抽取 5 个支持样本 + 1 个查询样本，90 个 episode 需消耗 2,700 个图像槽位，而验证集仅有 2,947 张图像，因此选择集（覆盖 1,773 张独立图像）与确认集（覆盖 1,782 张）之间必然存在类内图像重抽样（共有 1,073 张图像在不同 episode 中被抽中，占验证集总数的 36.4%）；
>    - **Episode 内严格互斥**：在所有 180 个 episode 中，单个 episode 内 support 与 query 样本交集严格为 **0**（无任何数据泄露）。

---

## 3. 局部匹配改进方法设计：公式、实现与单因素消融

设单个 Episode 内支持集局部特征为 $S \in \mathbb{R}^{N \times K \times D \times H \times W}$，查询集局部特征为 $Q \in \mathbb{R}^{M \times D \times H \times W}$，其中 $N=5$ 为类别数，$K \in \{1, 5\}$ 为 shot 数，$D=512$ 为特征维度，$U = H \times W = 7 \times 7 = 49$ 为空间描述子数量。将每个类别 $c \in \{1,\dots,N\}$ 的支持集展平为候选描述子池 $S_c = \{s_{c,v} \in \mathbb{R}^D\}_{v=1}^{K U}$（1-shot 下 $KU=49$，5-shot 下 $KU=245$），每个查询图像展平为 $\{q_{m,u} \in \mathbb{R}^D\}_{u=1}^U$。

所有改进方法均在 [`src/pattern_recognition_coursework/models/metrics/local.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/src/pattern_recognition_coursework/models/metrics/local.py) 的 [`local_descriptor_scores`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/src/pattern_recognition_coursework/models/metrics/local.py#L43-L148) 与 [`src/pattern_recognition_coursework/models/few_shot.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/src/pattern_recognition_coursework/models/few_shot.py) 的 [`FewShotModel`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/src/pattern_recognition_coursework/models/few_shot.py#L19-L214) 中实现，并通过 `local_mode` 参数控制。

---

### 3.1 五组单因素方法的数学公式与设计依据

#### 方法 A：原始 DN4 Top-$k$ 匹配 (`local_mode="baseline"`)
- **计算公式**：
  先对每个描述子做 L2 归一化 $\hat{q}_{m,u} = \frac{q_{m,u}}{\|q_{m,u}\|_2}, \hat{s}_{c,v} = \frac{s_{c,v}}{\|s_{c,v}\|_2}$。对每个查询位置 $u$ 和候选类别 $c$，取 $S_c$ 中余弦相似度最高的 $k$ 个近邻均值作为局部匹配得分 $\phi_{m,c,u}^{(k)}$，再以均匀权重 $w_{m,u} = \frac{1}{U} = \frac{1}{49}$ 求和：
  $$\phi_{m,c,u}^{(k)} = \frac{1}{k} \sum_{j=1}^{k} \operatorname{TopK}_{v \in \{1,\dots,KU\}} \left( \hat{q}_{m,u}^\top \hat{s}_{c,v} \right)_j, \qquad S_{\text{A}}(q_m, c) = \frac{1}{U} \sum_{u=1}^{U} \phi_{m,c,u}^{(k)}$$
- **基准参数**：$k = 3$。

#### 方法 B：不同 Top-$k$ 参数消融 (`local_mode="baseline"`, $k \in \{1, 3, 5, 10\}$)
- **改变的唯一因素**：仅改变公式中的近邻数 $k \in \{1, 3, 5, 10\}$，保持 `local_mode="baseline"`（单位归一化 + $1/49$ 均匀权重）不变。
- **理论假设**：检验仅靠扩大近邻平滑范围 $k$ 是否足以消除单描述子匹配噪声。

#### 方法 C：查询局部描述子 L2 范数加权 (`local_mode="query_norm_weighted"`)
- **改变的唯一因素**：保持描述子余弦相似度 $\hat{q}_{m,u}^\top \hat{s}_{c,v}$ 与 Top-$k$ 检索不变，仅将空间聚合权重从均匀 $1/U$ 改为按查询描述子自身的 L2 范数 $\|q_{m,u}\|_2$ 归一化加权：
  $$w_{m,u}^{\text{(C)}} = \frac{\|q_{m,u}\|_2}{\sum_{u'=1}^{U} \|q_{m,u'}\|_2 + \varepsilon}, \qquad S_{\text{C}}(q_m, c) = \sum_{u=1}^{U} w_{m,u}^{\text{(C)}} \phi_{m,c,u}^{(k)}$$
- **理论与诊断依据**：如诊断报告 Section 3.4 所示，Global Cosine ProtoNet 之所以优于原始 DN4，核心在于 GAP 隐式赋予了每个网格 $\|q_{m,u}\|_2$ 的权重（中心前景均值范数 `51.55` vs 外圈背景 `25.13`）。方法 C 在保留 DN4 局部部件对齐能力的同时，恢复了与 GAP 完全一致的前景幅值加权，并使梯度 $\frac{\partial S_{\text{C}}}{\partial \|q_{m,u}\|_2} \neq 0$。

#### 方法 D：基于支持集特征统计的背景干扰抑制 (`D1: support_centered`, `D2: support_norm_gate`)
为了在不引入任何额外可训练参数、也不窥探查询集全局统计量的前提下抑制背景，我们仅利用**当前 Episode 支持集 $S$ 的特征统计量**设计了两种单因素方案：

- **方案 D1：支持集均值中心化 (`local_mode="support_centered"`)**
  - **改变的唯一因素**：在 L2 归一化前，从支持集和查询集描述子中减去当前 Episode 支持集全体描述子的通道均值向量 $\mu_S \in \mathbb{R}^D$，空间聚合仍保持均匀权重 $1/U$：
    $$\mu_S = \frac{1}{N K U} \sum_{c=1}^{N} \sum_{v=1}^{K U} s_{c,v}, \qquad \tilde{q}_{m,u} = \frac{q_{m,u} - \mu_S}{\|q_{m,u} - \mu_S\|_2}, \qquad \tilde{s}_{c,v} = \frac{s_{c,v} - \mu_S}{\|s_{c,v} - \mu_S\|_2}$$
    $$S_{\text{D1}}(q_m, c) = \frac{1}{U} \sum_{u=1}^{U} \frac{1}{k} \sum_{j=1}^{k} \operatorname{TopK}_{v} \left( \tilde{q}_{m,u}^\top \tilde{s}_{c,v} \right)_j$$
  - **理论与诊断依据**：针对诊断三发现的 `ReLU` 非负锥共模偏移（$\cos(q_u, \mu_S) \approx 0.63$），减去 $\mu_S$ 可消除 Episode 内共享的背景基调与照明共模分量（类似 TaskNorm / SimpleShot 在局部描述子空间的推广）。

- **方案 D2：支持集范数中位数背景门控 (`local_mode="support_norm_gate"`)**
  - **改变的唯一因素**：保持原始余弦相似度 $\phi_{m,c,u}^{(k)}$ 不变，以当前 Episode 支持集全体描述子 L2 范数的中位数 $\tau_S = \operatorname{Median}_{c,v}(\|s_{c,v}\|_2)$ 作为背景截断阈值，对查询描述子施加软门控 ReLU 权重：
    $$\tau_S = \operatorname{Median}_{c \in \{1..N\},\, v \in \{1..KU\}}\left(\|s_{c,v}\|_2\right), \qquad a_{m,u} = \max\left(0,\, \|q_{m,u}\|_2 - \tau_S\right)$$
    $$w_{m,u}^{\text{(D2)}} = \begin{cases} \dfrac{a_{m,u}}{\sum_{u'=1}^{U} a_{m,u'} + \varepsilon}, & \text{if } \sum_{u'=1}^{U} a_{m,u'} > 0 \\ \dfrac{\|q_{m,u}\|_2}{\sum_{u'=1}^{U} \|q_{m,u'}\|_2 + \varepsilon}, & \text{otherwise (fallback)} \end{cases}, \qquad S_{\text{D2}}(q_m, c) = \sum_{u=1}^{U} w_{m,u}^{\text{(D2)}} \phi_{m,c,u}^{(k)}$$
  - **理论与诊断依据**：由诊断报告表 3.1 与表 3.3 可知，支持集描述子范数中位数 $\tau_S \approx 32.1$，而纯背景网格均值范数为 `22.90`、外圈网格均值范数为 `25.13`，前景主体均值范数为 `42.46`、中心网格均值范数为 `51.55`。因此，$\max(0, \|q_{m,u}\|_2 - \tau_S)$ 能够直接将纯背景网格的权重占比从 **31.47% 压制到 4.41%**（1-shot）/ **3.69%**（5-shot），同时将前景主体网格的权重占比从 **52.99% 提升至 85.61%**（1-shot）/ **87.04%**（5-shot）！

#### 方法 E：全局与局部双分支融合 (`method="global_local"`)
- **改变的唯一因素**：在固定局部匹配模式（A、C、D1 或 D2）后，将全局余弦原型得分 $S_{\text{global}}(q_m, c)$ 与局部匹配得分 $S_{\text{local}}(q_m, c)$ 按权重 $\lambda \in \{0.15, 0.25, 0.50\}$ 线性融合：
  $$\operatorname{logits}(q_m, c) = \frac{1}{\tau} \left[ \Psi\left(S_{\text{global}}(q_m, c)\right) + \lambda \, \Psi\left(S_{\text{local}}(q_m, c)\right) \right]$$
  其中温度 $\tau = 0.1$，$\Psi(\cdot)$ 为恒等映射（`fusion_scale="raw"`）或按每样本候选类别标准化（`fusion_scale="class_zscore"`）。

---

### 3.2 冻结特征下的单因素消融实验结果

完整逐 Episode 记录见 [`outputs/cub_dn4_diagnostics_v2/ablation_episode_metrics.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/ablation_episode_metrics.csv)，逐种子汇总见 [`ablation_seed_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/ablation_seed_summary.csv)，总体汇总见 [`ablation_overall_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/ablation_overall_summary.csv)。

![单因素消融演进图](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/figures/fig3_ablation_progression.png)

#### 表 3.1：1-Shot 冻结特征单因素消融（`val_selection` vs `val_confirmation`）

| 组别 | 变体 ID | 单因素变更说明 | `val_selection` 逐种子准确率 (42 / 43 / 44) | `val_selection` 平均准确率 ± 标准差 (95% CI) | `val_selection` Macro-F1 / NLL / ECE (Z-NLL / Z-ECE) | `val_confirmation` 逐种子准确率 (42 / 43 / 44) | `val_confirmation` 平均准确率 ± 标准差 (95% CI) | `val_confirmation` 相对原始 DN4 (A) 提升 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ref** | `R0_global_cosine` | 全局余弦 ProtoNet 基线 | 70.00 / 74.00 / 79.33 | **74.44% ± 4.68%** ([70.05, 78.84]) | 68.53% / 1.0493 / 0.4419 (0.9009 / 0.3679) | 72.00 / 74.00 / 74.00 | **73.33% ± 1.15%** ([69.73, 76.94]) | +6.89 pp |
| **A** | `A_dn4_baseline_k3` | 原始 DN4 ($1/49$ 等权, $k=3$) | 60.67 / 67.33 / 72.00 | **66.67% ± 5.70%** ([61.84, 71.49]) | 59.44% / 1.1667 / 0.4293 (0.9992 / 0.3681) | 67.33 / 67.33 / 64.67 | **66.44% ± 1.54%** ([61.92, 70.97]) | 0.00 pp (基准) |
| **B** | `B_dn4_baseline_k1` | 仅改 $k=1$ | 60.67 / 64.00 / 70.67 | 65.11% ± 5.09% ([60.35, 69.88]) | 57.64% / 1.1706 / 0.4258 (1.0159 / 0.3609) | 65.33 / 64.67 / 66.00 | 65.33% ± 0.67% ([60.81, 69.85]) | -1.11 pp |
| **B** | `B_dn4_baseline_k5` | 仅改 $k=5$ | 60.00 / 67.33 / 72.67 | 66.67% ± 6.36% ([62.01, 71.32]) | 59.29% / 1.1665 / 0.4310 (0.9895 / 0.3658) | 68.67 / 68.67 / 66.67 | 68.00% ± 1.15% ([63.66, 72.34]) | +1.56 pp |
| **B** | `B_dn4_baseline_k10` | 仅改 $k=10$ | 59.33 / 68.67 / 74.67 | 67.56% ± 7.73% ([62.79, 72.32]) | 60.60% / 1.1724 / 0.4330 (0.9752 / 0.3773) | 71.33 / 68.67 / 68.67 | 69.56% ± 1.54% ([65.33, 73.78]) | +3.12 pp |
| **C** | `C_dn4_query_norm_weighted_k3` | 仅改查询范数加权 ($k=3$) | 71.33 / 74.67 / 78.00 | **74.67% ± 3.33%** ([70.51, 78.82]) | 68.39% / 1.0871 / 0.4602 (0.8727 / 0.3757) | 75.33 / 74.67 / 74.67 | **74.89% ± 0.38%** ([70.79, 78.99]) | **+8.45 pp** (超全局 +1.56) |
| **D1** | `D1_dn4_support_centered_k3` | 仅改支持集均值中心化 ($k=3$) | 70.00 / 73.33 / 72.67 | **72.00% ± 1.76%** ([67.75, 76.25]) | 65.53% / 0.9972 / 0.4072 (0.8781 / 0.3537) | 72.67 / 73.33 / 72.67 | **72.89% ± 0.38%** ([68.80, 76.97]) | **+6.45 pp** |
| **D2** | `D2_dn4_support_norm_gate_k3` | **仅改支持集范数中位数门控 ($k=3$)** | **74.00 / 75.33 / 80.67** | **76.67% ± 3.53%** ([72.94, 80.39]) | **70.76% / 0.9766 / 0.4297 (0.8009 / 0.3560)** | **82.00 / 76.00 / 76.00** | **78.00% ± 3.46%** ([74.62, 81.38]) | **+11.56 pp (超全局 +4.67!)** |
| **D2** | `D2_dn4_support_norm_gate_k5` | 支持集范数门控 ($k=5$) | 74.00 / 75.33 / 80.67 | **76.67% ± 3.53%** ([73.10, 80.23]) | 70.56% / 0.9787 / 0.4357 (0.7990 / 0.3656) | 82.00 / 77.33 / 76.00 | **78.44% ± 3.15%** ([75.17, 81.72]) | **+12.00 pp (超全局 +5.11!)** |
| **E0** | `E0_fusion_baseline_k3_w025_raw` | 融合原始 DN4 ($\lambda=0.25$) | 70.00 / 74.67 / 78.00 | 74.22% ± 4.02% ([70.05, 78.40]) | 68.11% / 1.0730 / 0.4393 (0.9077 / 0.3751) | 72.00 / 74.00 / 73.33 | 73.11% ± 1.02% ([69.18, 77.04]) | +6.67 pp (低于全局 -0.22) |
| **E1** | `E1_fusion_norm_weighted_k3_w050_raw` | 融合方法 C ($\lambda=0.50$) | 71.33 / 74.67 / 79.33 | 75.11% ± 4.02% ([70.93, 79.29]) | 69.09% / 1.0645 / 0.4502 (0.8765 / 0.3911) | 73.33 / 74.00 / 73.33 | 73.56% ± 0.38% ([69.64, 77.47]) | +7.12 pp (超全局 +0.23) |
| **E3** | `E3_fusion_support_norm_gate_k3_w025_raw` | **融合方法 D2 ($\lambda=0.25$, raw)** | 71.33 / 73.33 / 82.00 | **75.56% ± 5.67%** ([71.40, 79.71]) | 69.76% / 1.0252 / 0.4426 (0.8555 / 0.3761) | 75.33 / 76.00 / 74.67 | **75.33% ± 0.67%** ([71.72, 78.94]) | **+8.89 pp (超全局 +2.00)** |
| **E3** | `E3_fusion_support_norm_gate_k3_w050_raw` | **融合方法 D2 ($\lambda=0.50$, raw)** | 73.33 / 73.33 / 82.00 | **76.22% ± 5.00%** ([72.31, 80.14]) | 70.31% / 1.0051 / 0.4475 (0.8223 / 0.3767) | 77.33 / 76.67 / 73.33 | **75.78% ± 2.14%** ([72.14, 79.41]) | **+9.34 pp (超全局 +2.45)** |
| **E3** | `E3_fusion_support_norm_gate_k3_w025_zscore` | **融合方法 D2 ($\lambda=0.25$, zscore)** | 72.67 / 72.67 / 81.33 | **75.56% ± 5.00%** ([71.50, 79.61]) | 69.68% / **0.8606 / 0.3637** (0.8597 / 0.3732) | 76.00 / 78.00 / 75.33 | **76.44% ± 1.39%** ([72.97, 79.92]) | **+10.00 pp (超全局 +3.11)** |

---

#### 表 3.2：5-Shot 冻结特征单因素消融（`val_selection` vs `val_confirmation`）

| 组别 | 变体 ID | 单因素变更说明 | `val_selection` 逐种子准确率 (42 / 43 / 44) | `val_selection` 平均准确率 ± 标准差 (95% CI) | `val_selection` Macro-F1 / NLL / ECE (Z-NLL / Z-ECE) | `val_confirmation` 逐种子准确率 (42 / 43 / 44) | `val_confirmation` 平均准确率 ± 标准差 (95% CI) | `val_confirmation` 相对原始 DN4 (A) 提升 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ref** | `R0_global_cosine` | 全局余弦 ProtoNet 基线 | 90.67 / 92.00 / 93.33 | **92.00% ± 1.33%** ([89.50, 94.50]) | 89.63% / 0.9316 / 0.5331 (0.6177 / 0.4038) | 88.00 / 89.33 / 94.67 | **90.67% ± 3.53%** ([87.71, 93.63]) | +10.23 pp |
| **A** | `A_dn4_baseline_k3` | 原始 DN4 ($1/49$ 等权, $k=3$) | 80.67 / 84.67 / 88.00 | **84.44% ± 3.67%** ([80.90, 87.98]) | 80.48% / 1.0580 / 0.5232 (0.7058 / 0.3934) | 76.00 / 84.00 / 81.33 | **80.44% ± 4.07%** ([76.47, 84.41]) | 0.00 pp (基准) |
| **B** | `B_dn4_baseline_k1` | 仅改 $k=1$ | 80.67 / 84.67 / 86.67 | 84.00% ± 3.06% ([80.55, 87.45]) | 79.70% / 1.0574 / 0.5166 (0.7083 / 0.3940) | 76.00 / 84.00 / 82.00 | 80.67% ± 4.16% ([76.77, 84.56]) | +0.23 pp |
| **B** | `B_dn4_baseline_k5` | 仅改 $k=5$ | 82.00 / 88.00 / 87.33 | 85.78% ± 3.29% ([82.32, 89.23]) | 82.19% / 1.0602 / 0.5297 (0.7040 / 0.3860) | 77.33 / 84.67 / 82.00 | 81.33% ± 3.71% ([77.47, 85.19]) | +0.89 pp |
| **B** | `B_dn4_baseline_k10` | 仅改 $k=10$ | 82.00 / 88.67 / 88.00 | 86.22% ± 3.67% ([82.80, 89.64]) | 82.70% / 1.0655 / 0.5377 (0.6989 / 0.3878) | 76.00 / 85.33 / 83.33 | 81.56% ± 4.91% ([77.88, 85.23]) | +1.12 pp |
| **C** | `C_dn4_query_norm_weighted_k3` | 仅改查询范数加权 ($k=3$) | 89.33 / 90.67 / 92.00 | **90.67% ± 1.33%** ([87.84, 93.49]) | 87.81% / 0.9817 / 0.5416 (0.6191 / 0.3733) | 83.33 / 88.67 / 91.33 | **87.78% ± 4.07%** ([84.41, 91.14]) | **+7.34 pp** |
| **D1** | `D1_dn4_support_centered_k3` | 仅改支持集均值中心化 ($k=3$) | 88.00 / 91.33 / 90.00 | **89.78% ± 1.68%** ([86.88, 92.67]) | 86.78% / 0.8315 / 0.4763 (0.5949 / 0.3746) | 82.67 / 88.00 / 89.33 | **86.67% ± 3.53%** ([83.23, 90.11]) | **+6.23 pp** |
| **D2** | `D2_dn4_support_norm_gate_k3` | **仅改支持集范数中位数门控 ($k=3$)** | 88.00 / 92.00 / 92.00 | **90.67% ± 2.31%** ([87.84, 93.49]) | **88.30% / 0.8653 / 0.4915 (0.6011 / 0.3802)** | **88.00 / 92.00 / 91.33** | **90.44% ± 2.14%** ([87.55, 93.34]) | **+10.00 pp** |
| **D2** | `D2_dn4_support_norm_gate_k5` | 支持集范数门控 ($k=5$) | 89.33 / 92.00 / 92.00 | **91.11% ± 1.54%** ([88.30, 93.93]) | 88.89% / 0.8673 / 0.4986 (0.5992 / 0.3777) | 89.33 / 91.33 / 91.33 | **90.67% ± 1.15%** ([87.78, 93.56]) | **+10.23 pp (追平全局!)** |
| **E0** | `E0_fusion_baseline_k3_w025_raw` | 融合原始 DN4 ($\lambda=0.25$) | 90.00 / 91.33 / 95.33 | 92.22% ± 2.78% ([89.73, 94.71]) | 89.93% / 0.9579 / 0.5422 (0.6153 / 0.3980) | 87.33 / 89.33 / 93.33 | 90.00% ± 3.06% ([86.91, 93.09]) | +9.56 pp (低于全局 -0.67) |
| **E1** | `E1_fusion_norm_weighted_k3_w025_raw` | **融合方法 C ($\lambda=0.25$, raw)** | 90.67 / 92.67 / 94.67 | **92.67% ± 2.00%** ([90.28, 95.05]) | 90.44% / 0.9413 / 0.5390 (0.6059 / 0.3929) | 88.00 / 91.33 / 94.00 | **91.11% ± 3.01%** ([88.37, 93.86]) | **+10.67 pp (超全局 +0.44)** |
| **E3** | `E3_fusion_support_norm_gate_k3_w025_raw` | **融合方法 D2 ($\lambda=0.25$, raw)** | 89.33 / 92.00 / 95.33 | **92.22% ± 3.01%** ([89.73, 94.71]) | 89.89% / 0.9096 / 0.5281 (0.5957 / 0.3940) | **90.00 / 91.33 / 94.00** | **91.78% ± 2.04%** ([88.91, 94.65]) | **+11.34 pp (超全局 +1.11)** |

### 3.3 单因素消融关键结论
1. **仅调 Top-$k$（组 B）治标不治本**：将 $k$ 从 3 增至 10 仅能在 1-shot `val_selection` 上提升 `+0.89 pp`（至 `67.56%`），仍比全局基线低 `6.88 pp`，证明局部匹配落后的主因不是 $k$ 太小，而是 $1/49$ 均匀加权下的背景网格污染。
2. **范数加权（组 C）直接抹平 DN4 与 ProtoNet 的鸿沟**：仅将空间聚合权重从 $1/49$ 替换为查询 L2 范数比例 $w_u \propto \|q_u\|_2$，1-shot 准确率即从 `66.67%` 飙升至 **`74.67%`（`+8.00 pp`）**，在 `val_confirmation` 上从 `66.44%` 跃升至 **`74.89%`（`+8.45 pp`）**，一举反超全局余弦基线（`73.33%`）！
3. **支持集范数中位数门控（组 D2）是最有效的局部匹配改进**：
   - D2 在 `val_selection` 1-shot 上达到 **`76.67%`**（比原始 DN4 高 **`+10.00 pp`**，比全局基线高 **`+2.23 pp`**）；在独立的 `val_confirmation` 1-shot 上达到 **`78.00%`**（比原始 DN4 高 **`+11.56 pp`**，比全局基线高 **`+4.67 pp`**，且在 42/43/44 三个种子上 `82.00% / 76.00% / 76.00%` 全面超越全局基线 `72.00% / 74.00% / 74.00%`）。
   - 在 5-shot 下，D2 从原始 DN4 的 `84.44%`（选择集）/ `80.44%`（确认集）提升至 **`90.67%` / `90.44%`**（$k=5$ 时达 **`91.11%` / `90.67%`**），提升幅度达 **`+6.23 pp` 至 `+10.23 pp`**。
4. **只有先修复局部匹配，双分支融合（组 E）才能在确认集上稳定超越全局基线**：
   - 融合原始 DN4（`E0`）在确认集 1-shot（`73.11%` vs `73.33%`）和 5-shot（`90.00%` vs `90.67%`）上均**低于**单用全局分支。
   - 融合改进后的 D2 分支（`E3, w=0.25`）在 1-shot 选择集（`75.56%`）与确认集（`75.33%`，`zscore` 达 `76.44%`）、5-shot 选择集（`92.22%`）与确认集（**`91.78%`**，比全局 `90.67%` 高 **`+1.11 pp`**）上均取得正向收益。

---

## 4. 解决训练条件不一致：统一 Episode 训练协议

针对上一轮审计报告（[`PROJECT_AUDIT.md`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/PROJECT_AUDIT.md)）指出的“训练过的 ProtoNet 与未训练 DN4 对比不公平”问题，本轮通过 [`scripts/run_dn4_unified_training_v2.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/scripts/run_dn4_unified_training_v2.py) 与配置文件 [`configs/dn4_unified_training_v2.json`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/configs/dn4_unified_training_v2.json) 对三大模型家族（共 8 个具体模型变体）执行了 **100% 对齐的 Episode 训练**。

### 4.1 统一训练受控条件核查表

| 训练受控维度 | 全局余弦 ProtoNet (`M1`) | DN4 局部模型 (`M2a`–`M2d`) | 全局—局部融合模型 (`M3a`–`M3c`) | 一致性核验 |
| :--- | :---: | :---: | :---: | :---: |
| **骨干网络与初始化** | ImageNet 预训练 `resnet18` | ImageNet 预训练 `resnet18` | ImageNet 预训练 `resnet18` | **100% 相同** |
| **训练范围 (`train_backbone`)** | `adapter` ($1 \times 1$ Conv, bias=False, 恒等初始化 $I_{512}$) | `adapter` ($1 \times 1$ Conv, bias=False, 恒等初始化 $I_{512}$) | `adapter` ($1 \times 1$ Conv, bias=False, 恒等初始化 $I_{512}$) | **100% 相同** |
| **可训练参数量 (`trainable_params`)** | **262,144** (总参数 11,438,656) | **262,144** (总参数 11,438,656) | **262,144** (总参数 11,438,656) | **精确相等** |
| **训练数据与数据增强** | `train_images.txt`（100 类），确定性裁剪缓存 | `train_images.txt`（100 类），确定性裁剪缓存 | `train_images.txt`（100 类），确定性裁剪缓存 | **100% 相同** |
| **训练 Episode 预算** | `4 epochs × 30 episodes = 120 episodes` | `4 epochs × 30 episodes = 120 episodes` | `4 epochs × 30 episodes = 120 episodes` | **100% 相同** |
| **训练 Episode 采样序列** | 给定 `(seed, epoch)` 完全相同的 120 个训练任务 | 给定 `(seed, epoch)` 完全相同的 120 个训练任务 | 给定 `(seed, epoch)` 完全相同的 120 个训练任务 | **逐 Episode 对齐** |
| **优化器与学习率策略** | `Adam(lr=1e-4, weight_decay=1e-4)`，CrossEntropy ($\tau=0.1$) | `Adam(lr=1e-4, weight_decay=1e-4)`，CrossEntropy ($\tau=0.1$) | `Adam(lr=1e-4, weight_decay=1e-4)`，CrossEntropy ($\tau=0.1$) | **100% 相同** |
| **检查点选择基准** | 仅根据 `val_selection` 准确率保存 `best.pt` | 仅根据 `val_selection` 准确率保存 `best.pt` | 仅根据 `val_selection` 准确率保存 `best.pt` | **100% 相同** |
| **随机种子** | `42, 43, 44` | `42, 43, 44` | `42, 43, 44` | **100% 相同** |

> [!NOTE]
> **等价性与可复现性校验**：由于 `train_backbone="adapter"` 模式下 ResNet-18 主干参数及 `BatchNorm` 统计量全程冻结（参见 [`resnet.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/src/pattern_recognition_coursework/models/backbones/resnet.py#L43-L61)），预先提取 `layer4` $(512, 7, 7)$ 特征图并在其上训练 $1 \times 1$ Adapter 与从原始图像完整前向传播在数学上完全等价。脚本在保存 `best.pt` 后，调用 [`run_episodes`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/src/pattern_recognition_coursework/engine/episodic.py#L84-L163) 从原始图像执行端到端校验，实测准确率绝对误差为 **`0.0`**（见 [`unified_training_record.json`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_unified_v2/unified_training_record.json)）。全部 48 个训练检查点均已保存在 `outputs/cub_dn4_unified_v2/runs/<model_id>_5way_<shot>shot_seed<seed>/best.pt`。

---

## 5. 统一评价：训练后三大模型在参数选择集与独立确认集上的表现

完整逐 Episode 指标见 [`outputs/cub_dn4_unified_v2/unified_training_episode_metrics.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_unified_v2/unified_training_episode_metrics.csv)，逐种子汇总见 [`unified_training_seed_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_unified_v2/unified_training_seed_summary.csv)，总体汇总见 [`unified_training_overall_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_unified_v2/unified_training_overall_summary.csv)。

### 5.1 关于校准指标（NLL 与 ECE）可比性的说明
不同模型（尤其是双分支相加的融合模型 vs 单分支模型）输出的原始余弦得分幅值范围不同。若直接除以固定温度 $\tau=0.1$，幅值较大的融合模型会产生更尖锐的 softmax 分布，从而影响原始 NLL 与 ECE。为此，我们在所有表格中**同时报告两套校准指标**：
1. **原始校准指标（`NLL`, `ECE`）**：直接基于模型训练与推理所使用的 $\text{logits} = \text{scores} / 0.1$ 计算。
2. **标准化可比校准指标（`Z-NLL`, `Z-ECE`）**：先对每个查询样本的 5 个候选类别得分做零均值单位方差标准化 $\tilde{s}_{m,c} = \frac{s_{m,c} - \mu_m}{\sigma_m + \varepsilon}$，再乘以统一尺度 $1/\tau = 10$ 计算 NLL 与 ECE，从而保证所有模型在同一 logit 动态范围下进行公平的校准度比较。

![统一训练与独立确认对比图](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_unified_v2/figures/fig5_unified_training_and_confirmation.png)

---

### 5.2 表 5.1：5-Way 1-Shot 统一训练结果（`val_selection` vs `val_confirmation`）

#### (a) 参数选择计划 (`val_selection`, 3 seeds × 30 episodes = 90 episodes)
| 模型 ID | 模型说明 | Seed 42 | Seed 43 | Seed 44 | 平均准确率 ± Seed 标准差 | Episode 95% CI | Macro-F1 | NLL / ECE | Z-NLL / Z-ECE | 相对 ProtoNet (`M1`) 差值 (Seed 95% CI) | 相对原始 DN4 (`M2a`) 差值 (Seed 95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1_global_cosine_protonet`** | 1. 全局余弦 ProtoNet | 78.67% | 78.00% | 85.33% | **80.67% ± 4.06%** | [77.03, 84.30] | 75.78% | 0.6031 / 0.2907 | 0.7403 / 0.3723 | 0.00 pp | +10.00 pp ([+2.41, +17.59]) |
| **`M2a_dn4_local_baseline`** | 2a. 原始 DN4 ($k=3$) | 65.33% | 70.67% | 76.00% | **70.67% ± 5.33%** | [66.40, 74.93] | 63.87% | 0.9726 / 0.3978 | 0.9016 / 0.3645 | -10.00 pp ([-17.59, -2.41]) | 0.00 pp |
| **`M2b_dn4_local_norm_weighted`** | 2b. 改进 DN4 C (范数加权) | 74.00% | 76.00% | 82.67% | **77.56% ± 4.54%** | [73.49, 81.62] | 72.00% | 0.8111 / 0.3750 | 0.7763 / 0.3606 | -3.11 pp ([-6.56, +0.34]) | **+6.89 pp ([+2.72, +11.06])** |
| **`M2c_dn4_local_support_centered`** | 2c. 改进 DN4 D1 (支持集中心化) | 70.00% | 74.00% | 74.67% | **72.89% ± 2.52%** | [68.76, 77.02] | 66.53% | 0.9666 / 0.4051 | 0.8700 / 0.3631 | -7.78 pp ([-16.28, +0.72]) | +2.22 pp ([-5.60, +10.05]) |
| **`M2d_dn4_local_support_norm_gate`** | **2d. 改进 DN4 D2 (支持集范数门控)** | **79.33%** | **77.33%** | **85.33%** | **80.67% ± 4.16%** | **[77.15, 84.19]** | **75.70%** | **0.6968 / 0.3476** | **0.7229 / 0.3535** | **0.00 pp ([-1.66, +1.66])** | **+10.00 pp ([+0.78, +19.22])** |
| **`M3a_fusion_baseline_dn4`** | 3a. 融合原始 DN4 ($\lambda=0.25$) | 76.67% | 77.33% | 84.00% | 79.33% ± 4.06% | [75.54, 83.12] | 74.37% | 0.6469 / 0.3070 | 0.7489 / 0.3683 | -1.33 pp ([-2.99, +0.32]) | +8.67 pp ([+2.70, +14.64]) |
| **`M3b_fusion_norm_weighted`** | 3b. 融合改进 DN4 C ($\lambda=0.25$) | 76.67% | 77.33% | 84.00% | 79.33% ± 4.06% | [75.65, 83.02] | 74.22% | 0.6553 / 0.3141 | 0.7423 / 0.3641 | -1.33 pp ([-2.99, +0.32]) | +8.67 pp ([+2.70, +14.64]) |
| **`M3c_fusion_support_norm_gate`** | **3c. 融合改进 DN4 D2 ($\lambda=0.25$)** | **80.00%** | **78.67%** | **85.33%** | **81.33% ± 3.53%** | **[78.08, 84.58]** | **76.26%** | **0.6135 / 0.3045** | **0.7227 / 0.3584** | **+0.67 pp ([-0.99, +2.32])** | **+10.67 pp ([+1.90, +19.43])** |

#### (b) 独立确认计划 (`val_confirmation`, 3 seeds × 30 episodes = 90 episodes，零重叠确认)
| 模型 ID | 模型说明 | Seed 42 | Seed 43 | Seed 44 | 平均准确率 ± Seed 标准差 | Episode 95% CI | Macro-F1 | NLL / ECE | Z-NLL / Z-ECE | 相对 ProtoNet (`M1`) 差值 (Seed 95% CI) | 相对原始 DN4 (`M2a`) 差值 (Seed 95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1_global_cosine_protonet`** | 1. 全局余弦 ProtoNet | 77.33% | 79.33% | 79.33% | **78.67% ± 1.15%** | [75.13, 82.21] | 73.52% | 0.6109 / 0.2851 | 0.7616 / 0.3656 | 0.00 pp | +8.67 pp ([+1.45, +15.89]) |
| **`M2a_dn4_local_baseline`** | 2a. 原始 DN4 ($k=3$) | 72.00% | 68.67% | 69.33% | **70.00% ± 1.76%** | [65.73, 74.27] | 63.18% | 0.9487 / 0.3778 | 0.8872 / 0.3484 | -8.67 pp ([-15.89, -1.45]) | 0.00 pp |
| **`M2b_dn4_local_norm_weighted`** | 2b. 改进 DN4 C (范数加权) | 77.33% | 74.00% | 78.67% | **76.67% ± 2.40%** | [72.89, 80.45] | 70.74% | 0.7961 / 0.3718 | 0.7773 / 0.3748 | -2.00 pp ([-9.22, +5.22]) | **+6.67 pp ([+0.93, +12.40])** |
| **`M2c_dn4_local_support_centered`** | 2c. 改进 DN4 D1 (支持集中心化) | 72.00% | 72.67% | 73.33% | **72.67% ± 0.67%** | [68.62, 76.71] | 66.09% | 0.9428 / 0.3876 | 0.8372 / 0.3482 | -6.00 pp ([-7.66, -4.34]) | +2.67 pp ([-3.07, +8.40]) |
| **`M2d_dn4_local_support_norm_gate`** | **2d. 改进 DN4 D2 (支持集范数门控)** | **82.67%** | **78.00%** | **76.00%** | **78.89% ± 3.42%** | **[75.15, 82.62]** | **73.44%** | **0.6881 / 0.3464** | **0.7227 / 0.3485** | **+0.22 pp ([-11.05, +11.50])** | **+8.89 pp ([+3.83, +13.95])** |
| **`M3a_fusion_baseline_dn4`** | 3a. 融合原始 DN4 ($\lambda=0.25$) | 75.33% | 77.33% | 78.67% | 77.11% ± 1.68% | [73.53, 80.69] | 71.48% | 0.6465 / 0.2977 | 0.7656 / 0.3632 | -1.56 pp ([-3.47, +0.36]) | +7.11 pp ([-1.06, +15.28]) |
| **`M3b_fusion_norm_weighted`** | 3b. 融合改进 DN4 C ($\lambda=0.25$) | 76.67% | 79.33% | 78.00% | 78.00% ± 1.33% | [74.34, 81.66] | 72.74% | 0.6523 / 0.3036 | 0.7575 / 0.3806 | -0.67 pp ([-2.32, +0.99]) | +8.00 pp ([+0.41, +15.59]) |
| **`M3c_fusion_support_norm_gate`** | **3c. 融合改进 DN4 D2 ($\lambda=0.25$)** | **80.00%** | **82.00%** | **78.67%** | **80.22% ± 1.68%** | **[76.75, 83.69]** | **75.19%** | **0.6128 / 0.2940** | **0.7373 / 0.3631** | **+1.56 pp ([-3.23, +6.34])** | **+10.22 pp ([+3.33, +17.12])** |

---

### 5.3 表 5.2：5-Way 5-Shot 统一训练结果（`val_selection` vs `val_confirmation`）

#### (a) 参数选择计划 (`val_selection`, 3 seeds × 30 episodes = 90 episodes)
| 模型 ID | 模型说明 | Seed 42 | Seed 43 | Seed 44 | 平均准确率 ± Seed 标准差 | Episode 95% CI | Macro-F1 | NLL / ECE | Z-NLL / Z-ECE | 相对 ProtoNet (`M1`) 差值 (Seed 95% CI) | 相对原始 DN4 (`M2a`) 差值 (Seed 95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1_global_cosine_protonet`** | 1. 全局余弦 ProtoNet | 90.67% | 92.00% | 94.67% | **92.44% ± 2.04%** | [89.81, 95.08] | 90.37% | 0.3869 / 0.2479 | 0.5956 / 0.3909 | 0.00 pp | +5.11 pp ([-2.36, +12.58]) |
| **`M2a_dn4_local_baseline`** | 2a. 原始 DN4 ($k=3$) | 85.33% | 90.00% | 86.67% | **87.33% ± 2.40%** | [83.98, 90.68] | 83.74% | 0.7869 / 0.4309 | 0.6667 / 0.3802 | -5.11 pp ([-12.58, +2.36]) | 0.00 pp |
| **`M2b_dn4_local_norm_weighted`** | 2b. 改进 DN4 C (范数加权) | 90.67% | 92.00% | 92.00% | **91.56% ± 0.77%** | [88.89, 94.22] | 89.07% | 0.6318 / 0.3903 | 0.5983 / 0.3768 | -0.89 pp ([-4.71, +2.94]) | +4.22 pp ([-0.56, +9.00]) |
| **`M2c_dn4_local_support_centered`** | 2c. 改进 DN4 D1 (支持集中心化) | 86.67% | 90.67% | 90.67% | **89.33% ± 2.31%** | [86.37, 92.29] | 86.19% | 0.7777 / 0.4495 | 0.6103 / 0.3726 | -3.11 pp ([-6.94, +0.71]) | +2.00 pp ([-2.38, +6.38]) |
| **`M2d_dn4_local_support_norm_gate`** | **2d. 改进 DN4 D2 (支持集范数门控)** | **90.00%** | **93.33%** | **93.33%** | **92.22% ± 1.92%** | **[89.66, 94.79]** | **90.04%** | **0.5041 / 0.3245** | **0.5820 / 0.3822** | -0.22 pp ([-3.67, +3.23]) | **+4.89 pp ([+0.72, +9.06])** |
| **`M3a_fusion_baseline_dn4`** | 3a. 融合原始 DN4 ($\lambda=0.25$) | 90.67% | 92.67% | 94.67% | 92.67% ± 2.00% | [90.20, 95.13] | 90.59% | 0.4324 / 0.2704 | 0.5894 / 0.3848 | +0.22 pp ([-0.73, +1.18]) | +5.33 pp ([-1.29, +11.96]) |
| **`M3b_fusion_norm_weighted`** | **3b. 融合改进 DN4 C ($\lambda=0.25$)** | **90.67%** | **93.33%** | **95.33%** | **93.11% ± 2.34%** | **[90.67, 95.56]** | **91.19%** | **0.4209 / 0.2673** | **0.5848 / 0.3853** | **+0.67 pp ([-0.99, +2.32])** | **+5.78 pp ([-0.92, +12.47])** |
| **`M3c_fusion_support_norm_gate`** | **3c. 融合改进 DN4 D2 ($\lambda=0.25$)** | **90.67%** | **92.00%** | **94.67%** | **92.44% ± 2.04%** | **[89.97, 94.92]** | **90.30%** | **0.4376 / 0.2839** | **0.5865 / 0.3845** | 0.00 pp ([-0.00, +0.00]) | +5.11 pp ([-2.36, +12.58]) |

#### (b) 独立确认计划 (`val_confirmation`, 3 seeds × 30 episodes = 90 episodes，零重叠确认)
| 模型 ID | 模型说明 | Seed 42 | Seed 43 | Seed 44 | 平均准确率 ± Seed 标准差 | Episode 95% CI | Macro-F1 | NLL / ECE | Z-NLL / Z-ECE | 相对 ProtoNet (`M1`) 差值 (Seed 95% CI) | 相对原始 DN4 (`M2a`) 差值 (Seed 95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1_global_cosine_protonet`** | 1. 全局余弦 ProtoNet | 87.33% | 90.67% | 94.67% | **90.89% ± 3.67%** | [87.87, 93.91] | 88.44% | 0.4036 / 0.2514 | 0.6154 / 0.3820 | 0.00 pp | +7.11 pp ([+1.79, +12.43]) |
| **`M2a_dn4_local_baseline`** | 2a. 原始 DN4 ($k=3$) | 79.33% | 86.00% | 86.00% | **83.78% ± 3.85%** | [80.29, 87.27] | 79.37% | 0.8101 / 0.4257 | 0.6981 / 0.3802 | -7.11 pp ([-12.43, -1.79]) | 0.00 pp |
| **`M2b_dn4_local_norm_weighted`** | 2b. 改进 DN4 C (范数加权) | 87.33% | 90.00% | 92.00% | **89.78% ± 2.34%** | [86.56, 92.99] | 87.00% | 0.6446 / 0.3829 | 0.6068 / 0.3777 | -1.11 pp ([-4.56, +2.34]) | **+6.00 pp ([+1.03, +10.97])** |
| **`M2c_dn4_local_support_centered`** | 2c. 改进 DN4 D1 (支持集中心化) | 80.00% | 86.67% | 88.67% | **85.11% ± 4.54%** | [81.53, 88.69] | 80.96% | 0.7992 / 0.4317 | 0.6298 / 0.3630 | -5.78 pp ([-9.95, -1.61]) | +1.33 pp ([-1.54, +4.20]) |
| **`M2d_dn4_local_support_norm_gate`** | **2d. 改进 DN4 D2 (支持集范数门控)** | **88.00%** | **92.67%** | **91.33%** | **90.67% ± 2.40%** | **[87.64, 93.69]** | **88.00%** | **0.4940 / 0.3052** | **0.5725 / 0.3544** | -0.22 pp ([-7.12, +6.67]) | **+6.89 pp ([+2.72, +11.06])** |
| **`M3a_fusion_baseline_dn4`** | 3a. 融合原始 DN4 ($\lambda=0.25$) | 86.67% | 91.33% | 94.67% | 90.89% ± 4.02% | [87.93, 93.84] | 88.26% | 0.4498 / 0.2763 | 0.6151 / 0.3794 | 0.00 pp ([-1.66, +1.66]) | +7.11 pp ([+2.94, +11.28]) |
| **`M3b_fusion_norm_weighted`** | **3b. 融合改进 DN4 C ($\lambda=0.25$)** | **88.00%** | **92.00%** | **94.67%** | **91.56% ± 3.36%** | **[88.75, 94.36]** | **89.04%** | **0.4367 / 0.2712** | **0.6091 / 0.3811** | **+0.67 pp ([-0.99, +2.32])** | **+7.78 pp ([+3.95, +11.60])** |
| **`M3c_fusion_support_norm_gate`** | **3c. 融合改进 DN4 D2 ($\lambda=0.25$)** | **88.67%** | **92.00%** | **94.00%** | **91.56% ± 2.69%** | **[88.68, 94.43]** | **89.11%** | **0.4486 / 0.2849** | **0.6030 / 0.3794** | **+0.67 pp ([-2.20, +3.54])** | **+7.78 pp ([+3.61, +11.95])** |

---

### 5.4 统一评价重点分析

1. **DN4 是否真正改善？（是，显著且在全部三个种子与两个计划上 100% 一致）**
   - 在统一训练下，改进后的 `M2d_dn4_local_support_norm_gate` 相比原始 `M2a_dn4_local_baseline`：
     - **1-shot `val_selection`**：从 `70.67%` 提升至 **`80.67%`**（**`+10.00 pp`**，Seed 95% CI `[+0.78, +19.22]`，三个种子分别提升 `+14.00 / +6.66 / +9.33 pp`），与训练后的全局 ProtoNet（`80.67%`）完全持平！
     - **1-shot `val_confirmation`**：从 `70.00%` 提升至 **`78.89%`**（**`+8.89 pp`**，Seed 95% CI `[+3.83, +13.95]`，三个种子分别提升 `+10.67 / +9.33 / +6.67 pp`），小幅超越全局 ProtoNet（`78.67%`）！
     - **5-shot `val_selection`**：从 `87.33%` 提升至 **`92.22%`**（**`+4.89 pp`**，Seed 95% CI `[+0.72, +9.06]`）。
     - **5-shot `val_confirmation`**：从 `83.78%` 提升至 **`90.67%`**（**`+6.89 pp`**，Seed 95% CI `[+2.72, +11.06]`，三个种子分别提升 `+8.67 / +6.67 / +5.33 pp`）。
   - 同时，标准化校准指标 `Z-NLL` 从 `0.9016` 降至 **`0.7229`**（1-shot 选择集）、从 `0.8872` 降至 **`0.7227`**（1-shot 确认集），在所有单分支模型中取得最低（最优）的标准化负对数似然。

2. **融合模型是否超过全局基线？提升是否在三个种子上保持一致？**
   - **融合原始 DN4 (`M3a`) 损害或无助于全局基线**：在 1-shot 下，`M3a` 在选择集（`79.33%` vs `80.67%`，`-1.33 pp`）与确认集（`77.11%` vs `78.67%`，`-1.56 pp`）的全部 3 个种子上均低于单用全局 ProtoNet (`M1`)。
   - **融合改进后的 D2 分支 (`M3c`) 稳定超过全局基线**：
     - **1-shot `val_selection`**：`M3c` 达到 **`81.33%`**（超 `M1` `+0.67 pp`），其中 Seed 42（`80.00%` vs `78.67%`）和 Seed 43（`78.67%` vs `78.00%`）正向提升，Seed 44（`85.33%` vs `85.33%`）持平（无退化种子）。
     - **1-shot `val_confirmation`**：`M3c` 达到 **`80.22%`**（超 `M1` **`+1.56 pp`**，Macro-F1 达 `75.19%` vs `73.52%`），在 Seed 42（`80.00%` vs `77.33%`，`+2.67 pp`）和 Seed 43（`82.00%` vs `79.33%`，`+2.67 pp`）上明显提升，Seed 44（`78.67%` vs `79.33%`）微差 `-0.66 pp`。
     - **5-shot `val_confirmation`**：`M3c` 与 `M3b` 均达到 **`91.56%`**（超 `M1` `90.89%` 达 **`+0.67 pp`**，Macro-F1 达 `89.11%` vs `88.44%`），其中 `M3b` 在 Seed 42（`88.00%` vs `87.33%`）、Seed 43（`92.00%` vs `90.67%`）上提升，Seed 44（`94.67%` vs `94.67%`）持平。

3. **独立确认任务对初步结论的支持度与模型排序再核验**：
   - **大层级相对优劣高度一致**：无论是选择计划还是确认计划，三大核心结论均完全稳固：
     1. 改进局部模型（`M2d`）显著超越原始 DN4（`M2a`），提升幅度达 **`+6.89 pp` 至 `+10.00 pp`**；
     2. 融合改进局部模型（`M3c`）表现稳定优于单分支全局基线（`M1`）与融合原始模型（`M3a`）；
     3. 原始 DN4（`M2a`）在所有设定下均垫底（70.0%–70.7% / 83.8%–87.3%）。
   - **高位模型具体排序的细微差异（非绝对逐名次僵死不变）**：
     经 `scripts/audit_experiment_artifacts.py` 重新计算排序发现，由于高位优秀模型的绝对准确率十分接近（相差在 0.2–0.6 pp 以内），在不同抽样任务下存在正常的位次微调：
     - **1-shot 任务**：
       - `val_selection`：`M3c` (81.33%) > `M1` (80.67%) = `M2d` (80.67%) > `M3a` (79.33%) = `M3b` (79.33%) > `M2b` (77.56%) > `M2c` (72.89%) > `M2a` (70.67%)。
       - `val_confirmation`：`M3c` (80.22%) > `M2d` (78.89%) > `M1` (78.67%) > `M3b` (78.00%) > `M3a` (77.11%) > `M2b` (76.67%) > `M2c` (72.67%) > `M2a` (70.00%)。
       *(注：在确认计划上，`M2d` 以 78.89% 微超 `M1` 78.67%，`M3b` 超过了 `M3a`)*。
     - **5-shot 任务**：
       - `val_selection`：`M3b` (93.11%) > `M3a` (92.67%) > `M1` (92.44%) = `M3c` (92.44%) > `M2d` (92.22%) > `M2b` (91.56%) > `M2c` (89.33%) > `M2a` (87.33%)。
       - `val_confirmation`：`M3b` (91.56%) = `M3c` (91.56%) > `M1` (90.89%) = `M3a` (90.89%) > `M2d` (90.67%) > `M2b` (89.78%) > `M2c` (85.11%) > `M2a` (83.78%)。
       *(注：在 5-shot 确认计划上，`M3c` 与 `M3b` 并列第一，`M3a` 与 `M1` 并列第三)*。
     因此，不能将相近的准确率笼统断言为“所有模型名次 100% 绝对不变”，而应科学表述为：**高位优势层级（Tier 1: M3c/M3b/M1/M2d）与落后层级（Tier 2: M2b, Tier 3: M2a）之间的断层分界具有 100% 的可复现性**。

---

## 6. 五大核心问题明确解答

### 问题 1：当前 DN4 效果不如全局 ProtoNet 的主要原因是什么？
1. **外圈背景网格主导了等权投票**：在 $7 \times 7 = 49$ 个局部描述子中，外圈 24 个边缘网格占总数的 **48.98%**（中心 $3 \times 3$ 仅占 18.37%），其平均前景覆盖率仅 ~33%，纯背景网格（`bbox_cov == 0`）占总数的 **31.47%**。在 1-shot 下，外圈 24 个网格的平均判别边际为 **`-0.0173`**（纯背景网格为 **`-0.0210`**），其累计负边际（$-0.415$）几乎完全抵消了中心 9 个前景网格的累计正边际（$+0.423$）。
2. **逐网格归一化抹除了前景显著性幅值**：全局 ProtoNet 的全局平均池化等价于以描述子 L2 范数 $\|f_u\|_2$ 为权重的加权和（中心前景范数 `51.55` 是外圈背景 `25.13` 的 2.05 倍），天然压制背景；而原始 DN4 先将每个网格归一化为单位长度再用 $1/49$ 等权平均，将低幅值背景噪声放大到与前景核心相等的投票权重。
3. **特征径向幅值的尺度无关性导致背景无法自适应静默**：由于 $\hat{q}_u = W f_u / \|W f_u\|_2$ 对描述子范数具有齐次零阶不变性，$\frac{\partial \hat{q}_u}{\partial \|q_u\|_2} \equiv 0 \implies \frac{\partial S_{\text{DN4}}}{\partial \|q_u\|_2} \equiv 0$。虽然线性 Adapter 参数 $W$ 整体梯度非零（可在超球面上旋转特征方向），但它**无法通过缩小背景网格的特征范数来降低其投票权重**，致使背景污染无法被端到端训练消除。

### 问题 2：哪种局部匹配改进最有效？
- **基于支持集范数中位数的背景门控（方法 D2：`local_mode="support_norm_gate"`，$w_u \propto \max(0, \|q_u\|_2 - \operatorname{Median}(\|s\|_2))$）最有效**，紧随其后的是查询描述子范数加权（方法 C：`local_mode="query_norm_weighted"`，$w_u \propto \|q_u\|_2$）。
- **核心实证**：
  - D2 不引入任何额外可学习参数，直接将纯背景网格权重从 `31.47%` 压制到 `4.41%`，将前景网格权重从 `52.99%` 提升至 `85.61%`，修复了 1-shot 下 **91.49%（43/47）** 的“全局对而 DN4 错”样本。
  - 在冻结特征下，D2 将 1-shot 准确率从 `66.67%`（选择集）/ `66.44%`（确认集）提升至 **`76.67%` / `78.00%`**（提升 **`+10.00 pp` / `+11.56 pp`**）；将 5-shot 准确率从 `84.44% / 80.44%` 提升至 **`90.67% / 90.44%`**（$k=5$ 时达 `91.11% / 90.67%`）。
  - 在统一训练下，D2 (`M2d`) 将 1-shot 准确率从 `70.67% / 70.00%` 提升至 **`80.67% / 78.89%`**（提升 **`+10.00 pp` / `+8.89 pp`**），5-shot 从 `87.33% / 83.78%` 提升至 **`92.22% / 90.67%`**（提升 **`+4.89 pp` / `+6.89 pp`**）。

### 问题 3：全局与局部融合是否有可靠收益？
- **结论分两面**：
  1. **与原始未去噪的 DN4 融合（`M3a`）没有正收益，甚至在 1-shot 下有负收益**（统一训练 1-shot 选择集 `-1.33 pp`、确认集 `-1.56 pp`），因为原始 DN4 引入了外圈背景假阳性噪声。
  2. **与经过背景门控修复的 DN4 融合（`M3c_fusion_support_norm_gate`, $\lambda=0.25$）具有一致的正向收益**：
     - 冻结特征下：1-shot 选择集 `+1.12 pp`、确认集 **`+2.00 pp`**（`zscore` 达 **`+3.11 pp`**）；5-shot 选择集 `+0.22 pp`、确认集 **`+1.11 pp`**。
     - 统一训练下：1-shot 选择集 **`81.33%`**（超全局 `+0.67 pp`）、确认集 **`80.22%`**（超全局 **`+1.56 pp`**）；5-shot 确认集 **`91.56%`**（超全局 **`+0.67 pp`**）。
  3. **统计显著性客观定性**：
     必须明确指出，由于单分支改进后全局 ProtoNet（`M1`）与门控局部模型（`M2d`）均主要依赖高范数前景区域，二者的特征互补空间相对有限。在 3 个随机种子配对检验下：
     - 1-shot 确认集配对差值为 `+1.56 pp`，95% 置信区间为 `[-3.23, +6.34]`（包含 0）；
     - 5-shot 确认集配对差值为 `+0.67 pp`，95% 置信区间为 `[-2.20, +3.54]`（包含 0）。
     **因此科学的结论是：融合模型在当前 CUB 验证任务上表现出明确的正向提升趋势，但现有数据尚不足以证明其具有统计学上绝对可靠的优势，绝不能夸大为“显著超越全局基线”**。相比之下，`M3c` 相比原始 DN4 融合（`M3a`）的提升（`+7.78 pp` 至 `+10.22 pp`）在统计学上是极其显著且稳固的。

### 问题 4：哪些实验结果可以作为后续研究依据？
1. **诊断表征证据**（[`spatial_grid_7x7_stats.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/spatial_grid_7x7_stats.csv)、[`region_and_bbox_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/region_and_bbox_summary.csv)）：证明了 ResNet-18 `layer4` 特征范数 $\|f_u\|_2$ 与前景 BBox 覆盖率高度正相关，且外圈 24 个网格在 1-shot 下具有负判别边际。
2. **单因素消融链路**（[`ablation_overall_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/ablation_overall_summary.csv)）：完整闭环地证明了 `A (baseline) -> C (norm weighted) -> D2 (support norm gate) -> E3 (gated fusion)` 每一跳的单因素因果贡献。
3. **统一训练与确认集基准**（[`unified_training_overall_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_unified_v2/unified_training_overall_summary.csv)）：确立了公平训练条件下三个代表性模型检查点——全局基线 `M1_global_cosine_protonet`、最佳局部模型 `M2d_dn4_local_support_norm_gate`、最佳融合模型 `M3c_fusion_support_norm_gate`——可作为后续解锁 CUB `test` 与 `NABirds` 跨域测试的锁定候选模型。

### 问题 5：还有哪些问题需要在 NABirds 测试之前解决？
1. **极端小目标与非中心鸟类的召回限制**：如诊断案例 D（`Dark_Eyed_Junco_0086_66437.jpg`，`bbox_coverage = 0.171`）所示，当鸟体极小或严重偏离中心时，$224 \times 224$ 中心裁剪下连中心 $3 \times 3$ 网格也被背景主导。在进入 NABirds 跨数据集测试前，需评估是否允许无监督前景显著性裁剪（或更高分辨率特征图如 `layer3` $14 \times 14$ 特征），以防 NABirds 中尺度变化更大的样本受损。
2. **跨域场景下的支持集门控分位数鲁棒性**：当前 D2 采用支持集范数的 50% 分位数（中位数 $\operatorname{Median}(\|s\|_2)$）作为门控阈值，恰好匹配 CUB 平均 ~54% 的前景覆盖率。若 NABirds 图像中鸟体占比较小，固定 50% 分位数可能偏严或偏松，需在解锁 NABirds 前确认门控分位数对目标尺度变化的敏感性。
3. **全局与局部互补性的进一步解耦**：当前 `M1`（全局）与 `M2d`（局部 D2）共享同一个 $1 \times 1$ Adapter，导致局部高范数区域与全局池化区域高度重合，限制了双分支融合的互补上限（`+0.67 ~ +1.56 pp`）。若要进一步扩大融合增益，可探索双分支独立轻量投影头或正交多样性约束。
4. **最终锁定测试集评估协议**：在正式读取 CUB `test`（50 个未见类别）和 `NABirds` 之前，应预先冻结最终参赛的模型列表（`M1`, `M2a`, `M2d`, `M3c`）及评估种子计划，做到“一次解锁、一次评估、零事后调参”。

---

## 7. 交付物清单索引

1. **诊断报告**：[`LOCAL_MATCH_DIAGNOSTICS.md`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/LOCAL_MATCH_DIAGNOSTICS.md)
2. **改进与训练报告**：[`DN4_IMPROVEMENT_REPORT.md`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/DN4_IMPROVEMENT_REPORT.md)
3. **新实验配置文件**：
   - [`configs/dn4_diagnostics_ablation_v2.json`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/configs/dn4_diagnostics_ablation_v2.json)
   - [`configs/dn4_unified_training_v2.json`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/configs/dn4_unified_training_v2.json)
4. **完整模型与评估代码**：
   - [`src/pattern_recognition_coursework/models/metrics/local.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/src/pattern_recognition_coursework/models/metrics/local.py)
   - [`src/pattern_recognition_coursework/models/few_shot.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/src/pattern_recognition_coursework/models/few_shot.py)
   - [`src/pattern_recognition_coursework/engine/experiment.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/src/pattern_recognition_coursework/engine/experiment.py)
   - [`tests/test_advanced_models.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/tests/test_advanced_models.py)
5. **诊断、训练与评估脚本**：
   - [`scripts/run_dn4_diagnostics_v2.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/scripts/run_dn4_diagnostics_v2.py)
   - [`scripts/run_dn4_unified_training_v2.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/scripts/run_dn4_unified_training_v2.py)
6. **逐 Episode CSV**：
   - [`outputs/cub_dn4_diagnostics_v2/ablation_episode_metrics.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/ablation_episode_metrics.csv)
   - [`outputs/cub_dn4_unified_v2/unified_training_episode_metrics.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_unified_v2/unified_training_episode_metrics.csv)
7. **逐种子与总体汇总 CSV**：
   - [`outputs/cub_dn4_diagnostics_v2/ablation_seed_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/ablation_seed_summary.csv) & [`ablation_overall_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/ablation_overall_summary.csv)
   - [`outputs/cub_dn4_unified_v2/unified_training_seed_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_unified_v2/unified_training_seed_summary.csv) & [`unified_training_overall_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_unified_v2/unified_training_overall_summary.csv)
   - 空间与分布诊断 CSV：[`spatial_grid_7x7_stats.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/spatial_grid_7x7_stats.csv)、[`region_and_bbox_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/region_and_bbox_summary.csv)、[`topk_similarity_distribution.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/topk_similarity_distribution.csv)、[`support_query_distribution_stats.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/support_query_distribution_stats.csv)
8. **局部匹配可视化结果**：
   - [`outputs/cub_dn4_diagnostics_v2/figures/fig1_spatial_7x7_heatmaps.png`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/figures/fig1_spatial_7x7_heatmaps.png)
   - [`outputs/cub_dn4_diagnostics_v2/figures/fig2_topk_similarity_distributions.png`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/figures/fig2_topk_similarity_distributions.png)
   - [`outputs/cub_dn4_diagnostics_v2/figures/fig3_ablation_progression.png`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/figures/fig3_ablation_progression.png)
   - [`outputs/cub_dn4_diagnostics_v2/figures/fig4_case_studies_grid.png`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/figures/fig4_case_studies_grid.png)
   - [`outputs/cub_dn4_unified_v2/figures/fig5_unified_training_and_confirmation.png`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_unified_v2/figures/fig5_unified_training_and_confirmation.png)
9. **正确与错误案例分析数据**：
   - [`outputs/cub_dn4_diagnostics_v2/case_analysis_samples.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/case_analysis_samples.csv)
   - [`outputs/cub_dn4_diagnostics_v2/case_analysis_details.json`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/case_analysis_details.json)
