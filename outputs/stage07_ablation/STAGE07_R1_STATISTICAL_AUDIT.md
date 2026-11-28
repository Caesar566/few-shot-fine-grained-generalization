# Stage 07-R1 最终统计核验与报告一致性审计报告 (STATISTICAL AUDIT)

**修订日期**: 2026-11-26\
**工程目录**: `D:\YMU\class\project\few-shot-fine-grained-generalization`\
**修订范围**: 仅修复统计数值精度、`C0` 固定基线检验口径、双基线目标核定、研究边界声明与失败分析措辞；**未重新训练任何模型，未改动 Stage 01–06 任何文件，未删除任何历史权重，未推送 GitHub**。

---

## 1. 原始统计问题诊断

对 Stage 07 首版生成的 `outputs/stage07_ablation/significance_tests.csv`（208 行）及汇总表进行审计，发现以下 4 项统计精度与表述问题：

1. **极小 $p$ 值被四舍五入截断或下溢为 `0.0`**：
   - 首版 `_add_family()` 在写入 CSV 前执行了 `round(float(p_value), 6)` 与 `round(ap, 6)`，同时在配对 Episode 层（$n=600$，统计量 $|t|$ 可达 `43.07` 以上）直接依赖线性空间的 `scipy.stats.ttest_rel().pvalue` 与 `wilcoxon().pvalue`，导致 **74 行原始 `p_value` 与 73 行 `adjusted_p_value` 被错误输出为 `0.0`**。
2. **确定性冻结基线 `C0=0 Episodes` 被按“3 种子配对”统计口径包装**：
   - `C0=0 Episodes` 是未经过任何源域训练的确定性冻结 ImageNet 模型，并不存在三次独立训练；首版 `training_budget_ablation.csv` 将其记录为 `num_training_seeds=3`、`SD=0.0`，且在 `significance_tests.csv` 中将 `C0 vs C1` 标记为 `paired_t_test_two_sided` / `training_seed`，未补全 `C0 vs C2 (400ep)` 与 `C0 vs C3 (800ep)` 的单样本检验记录。
3. **研究目标“提升 ≥5 个百分点”的双基线定义需进一步显式并列**：
   - 需在全部三份核心报告中统一明确：**主要对照基线（0-Episode 冻结余弦 ProtoNet，仅改变是否做 Episodic 轻量适配）**下提升 **`+5.63 pp`**（达标），而**传统距离度量基线（同 800-ep 特征平方欧氏 ProtoNet）**下提升 **`+4.90 pp`**（绝不四舍五入为 `5.00 pp`），避免被误读为所有基线下无条件达标。
4. **跨协议效应量边界与失败分析措辞校准**：
   - 消融 A（50-Epoch 监督表征学习）与消融 C（冻结骨干 + 轻量线性适配）属于不同训练范式，须在最终报告第六章明确不可将效应量直接视作严格等价的因果贡献；同时须在 `failure_analysis.md` 中对未做人工像素标注的背景占比估计明确标注为定性视觉观察/粗估，严格区分已测事实与机制假设。

---

## 2. 修正方式

1. **自然对数空间生存函数（Log-Survival Function）计算**：
   - Student-$t$ 检验：改用 `log_p = min(0.0, math.log(2.0) + stats.t.logsf(abs(t_stat), df=n-1))`；
   - Wilcoxon 符号秩检验（$n \ge 30$ 近似分支）：提取 SciPy `zstatistic`，改用 `log_p = min(0.0, math.log(2.0) + stats.norm.logsf(abs(z_stat)))`（$n < 30$ 保持精确双侧计算）。
   - **未截断对数空间 Holm 逐步校正（`holm_adjust_log`）**：直接在全精度自然对数概率上执行 `min(0.0, max_{j <= i} (log_p_j + math.log(m - j)))`，杜绝线性乘法前的截断与下溢。
   - **新增可读与对数精度字段**：在 `significance_tests.csv` 中保留 `p_value`（科学计数法 `%.6e` 或 `<1e-300`，**彻底杜绝 `0.0`**），新增 `log10_p_value`、`p_value_display`、`log10_adjusted_p_value`、`adjusted_p_value_display`。
2. **`C0` 确定性冻结基线专用口径**：
   - 在 `overall_summary.csv`、`training_budget_ablation.csv`、`generalization_gap.csv` 中新增 `baseline_type="deterministic_frozen_baseline"`，`C0` 的 `num_training_seeds=0`，清空虚假的 `SD=0.0` 与 3 种子 CI 栏位。
   - 在 `significance_tests.csv` 中补齐全部 `C0 vs C1 (90ep)`、`C0 vs C2 (400ep)`、`C0 vs C3 (800ep)` 比较（总行数由 208 增至 **240 行**），并在种子层明确使用 **`one_sample_t_test_against_fixed_baseline`**（`scipy.stats.ttest_1samp`）与 `statistical_unit="candidate_training_seeds_vs_fixed_baseline"`。
3. **报告一致性同步修订**：
   - 同步更新 `docs/FINAL_RESEARCH_REPORT.md`、`outputs/stage07_ablation/STAGE07_FINAL_ACCEPTANCE.md`、`docs/COURSE_REQUIREMENTS_CHECKLIST.md`、`docs/stage07_ablation.md` 与 `outputs/stage07_ablation/failure_analysis.md`。

---

## 3. 修正前后 $p$ 值对比（典型案例）

修订后全部 **240 行** 统计记录中，`p_value == 0` 与 `adjusted_p_value == 0` 的行数均为 **0**（修订前分别为 74 行与 73 行）：

| 比较项（数据集 / Shot / 统计单位） | 检验方法 | 统计量 | 修订前 `p_value` / `adj_p` | 修订后 `p_value_display` (`log10_p`) | 修订后 `adj_p_display` | 显著性结论变化 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `A_random` vs `A_imagenet` (CUB 1s, $n=600$) | Paired $t$-test | `43.0728` | `0.0` / `0.0` | **`1.35e-185`** (`-184.8684`) | **`4.06e-185`** | 无变化 (`True`) |
| `A_random` vs `A_imagenet` (CUB 1s, $n=600$) | Wilcoxon | `607.5` | `0.0` / `0.0` | **`8.31e-97`** (`-96.0806`) | **`2.49e-96`** | 无变化 (`True`) |
| `A_simclr` vs `A_imagenet` (CUB 1s, $n=600$) | Paired $t$-test | `30.5324` | `0.0` / `0.0` | **`3.47e-124`** (`-123.4595`) | **`6.94e-124`** | 无变化 (`True`) |
| `B_stage04_euclidean` vs `cosine` (CUB 1s, $n=600$) | Paired $t$-test | `22.3966` | `0.0` / `0.0` | **`3.57e-81`** (`-80.4468`) | **`1.07e-80`** | 无变化 (`True`) |
| `B_stage04_cosine` vs `mahalanobis` (CUB 1s, $n=600$) | Paired $t$-test | `-20.8023` | `0.0` / `0.0` | **`9.47e-73`** (`-72.0239`) | **`1.89e-72`** | 无变化 (`True`) |
| `C_budget_0ep` vs `C_budget_90ep` (NABirds 1s, $n=3$) | One-sample $t$ | `63.7308` | `0.000246` / `0.000984` *(原配对口径)* | **`2.46e-04`** (`-3.6089`) | **`0.0015`** *(6 项 Holm 族)* | 无变化 (`True`) |
| `C_budget_0ep` vs `C_budget_400ep` (NABirds 1s, $n=3$) | One-sample $t$ | `32.7431` | *(新增补齐)* | **`9.31e-04`** (`-3.0308`) | **`0.0037`** | 新增显著 (`True`) |
| `C_budget_0ep` vs `C_budget_800ep` (NABirds 1s, $n=3$) | One-sample $t$ | `40.4203` | *(新增补齐)* | **`6.12e-04`** (`-3.2134`) | **`0.0031`** | 新增显著 (`True`) |

---

## 4. `C0` 统计口径核定说明

- `C0=0 Episodes` 表示直接使用官方冻结 ImageNet ResNet-18（`resnet18-f37072fd.pth`）+ 恒等线性层 $I_{512}$，在固定 600 个 Episode 上执行确定性前向推理，**不涉及任何训练随机性，因此不存在 3 次独立训练重复**。
- 在比较 `C1 (90ep)`、`C2 (400ep)`、`C3 (800ep)`（各具备 `seed=42, 43, 44` 三次独立训练）与 `C0` 时：
  - 种子层检验统计单位记为 `candidate_training_seeds_vs_fixed_baseline`（$n=3, df=2$），检验方法为 `one_sample_t_test_against_fixed_baseline`（以固定常量 $c_0$ 为零假设总体均值）；
  - 固定模型任务层仍保留 `paired_episode_seed42`（$n=600$）作为补充任务级证据。

---

## 5. 两种基础原型网络基线的目标达成情况

在 NABirds 5-way 1-shot（600 个冻结跨数据集 Episode）上同时报告两类基础基线（严格不四舍五入）：

1. **A. 主要对照基线 —— 0-Episode 冻结余弦 ProtoNet**（仅改变是否执行 Episodic 轻量适配）：
   - `73.28%` $\to$ `78.91%`，净提升 **`+5.63 pp`**（95% CI `[+5.03, +6.23] pp`，单样本 $t=40.42$，Holm-$p=0.0031$）—— **达到 ≥5.00 pp 目标**。
2. **B. 传统距离度量基线 —— 同一 800-Episode 特征下的平方欧氏 ProtoNet**（仅改变距离度量方式）：
   - `74.01%` $\to$ `78.91%`，净提升 **`+4.90 pp`**（95% CI `[+4.02, +5.78] pp`，配对 $t=23.99$，Holm-$p=0.0028$）—— **严格报告为 `+4.90 pp`（未四舍五入为 `5.00 pp`），距目标差 `0.10 pp`**。
3. **补充说明**：相对已采用余弦度量的 Stage 06 训练后全局原型基线（`77.93%`），DN4 Local（`-5.14 pp`）与 Fusion（`-1.16 pp`）均未达标。

---

## 6. 研究结论的适用边界

- 消融 A（骨干初始化）采用 **50-Epoch 监督表征学习**（全网络更新），消融 C（训练预算）采用 **冻结主干 + 轻量线性适配**（5-way 1-shot Episodic 更新）。两者分别独立控制其研究因素，**跨训练体系测得的效应量不可直接等同为同一协议下的严格因果份额**。
- 在当前实验范围内，特征初始化带来的泛化跨度明显大于距离度量与训练预算，但并不否定方向归一化对齐（1-shot `+4.90~+6.34 pp`）及适度预算适配对跨数据集性能的重要作用。

---

## 7. 是否影响原有实验结论

**不影响任何原有实验数据、模型排名或显著性方向结论**。本次修订仅修复了极小 $p$ 值的数值表示精度（将下溢/截断的 `0.0` 恢复为精确科学计数法与 `log10_p_value`）、规范了 `C0` 冻结基线的单样本检验统计口径，并增强了双基线判定、实验边界与失败分析措辞的学术严谨性。
