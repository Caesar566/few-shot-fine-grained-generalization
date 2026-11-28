# Stage 07：消融实验、统计分析与最终验收说明

本文件记录 Stage 07 消融实验的设计边界、复用规则、补充训练协议、统计检验口径及一键复现入口。

---

## 1. 设计原则与复用边界

Stage 07 严格建立在小组 `test/cross-dataset` 主线（Stage 01–06）之上，遵循“**先复用、后补跑，不覆盖任何历史产物**”原则：

1. **完整复用 Stage 04–06 已验证的 `seed=42` 成果**：
   - `outputs/stage05_protonet/distance_comparison_seed42_600/`（CUB Val 600 Episodes 欧氏/余弦/共享对角马氏结果）
   - `outputs/stage05_protonet/representation_full_seed42_600_cuda/`（CUB Val 600 Episodes Global/Local/Fusion 结果）
   - `outputs/stage06_nabirds/full_seed42_600_cuda/`（NABirds 317 物种、19,307 张官方测试图、600 Paired Episodes Global/Local/Fusion 结果）
2. **仅补齐缺失的独立训练随机种子与训练预算节点**：
   - **消融 A / B / D 缺失种子补齐**：按与 Stage 04 完全一致的 50-Epoch 监督训练协议（`cub_clean_v1` Train 100 类/5,890 图，`SGD lr=0.01, momentum=0.9, weight_decay=1e-4, CosineAnnealingLR, AMP, grad_clip=5.0, val_episodes=100`），仅补充训练缺失的 `seed=43` 与 `seed=44`（共 6 个模型，保存在 `outputs/stage07_ablation/backbone/runs/`），并在完全相同的 600 个 CUB Val 与 600 个 NABirds 冻结任务上评估。
   - **消融 C（训练 Episode 数量）**：按照课程 5-way 1-shot 训练设定，在 `cub_clean_v1` 上使用嵌套前缀任务序列（`C0=0` 冻结锚点、`C1=90`、`C2=400`、`C3=800` Episodes，`Adam lr=1e-4` 恒定学习率，保证短预算轨迹严格是长预算轨迹的数学前缀），独立运行 `42, 43, 44` 三个训练种子，保存各预算真实检查点并在 600 个 CUB Val 与 600 个 NABirds 任务上评估 `1-shot` 与 `5-shot`（明确标注 5-shot 为 1-shot 检查点的跨 Shot 复评）。

---

## 2. 复现命令与统一配置

配置文件：[`configs/stage07_ablation.json`](../configs/stage07_ablation.json)\
统一入口：[`scripts/run_stage07_ablation.py`](../scripts/run_stage07_ablation.py)

```powershell
# 1. 仅生成/刷新实验缺口与复用清单
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts\run_stage07_ablation.py --group inventory

# 2. 执行训练预算消融 C 与 3 种子距离消融 B（已完成检查点自动复用）
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts\run_stage07_ablation.py --group training_budget --device cuda

# 3. 执行骨干初始化消融 A 与表示消融 D 缺失种子补齐（支持按 --init-filter 分批断点续跑）
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts\run_stage07_ablation.py --group backbone --device cuda

# 4. 重新汇总全部 CSV、双层显著性检验、物种混淆矩阵与高分辨率矢量图表
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts\run_stage07_ablation.py --group figures --device cpu
```

所有运行自动通过 `enforce_d_drive_environment()` 将 `TMP`、`TEMP`、`TORCH_HOME`、`HF_HOME`、`PIP_CACHE_DIR`、`UV_CACHE_DIR` 固定指向 D 盘工程目录，绝不向 C 盘写入缓存或结果。

---

## 3. 统计显著性与混淆矩阵口径

1. **严格分离两类统计单位并杜绝 `p=0.0` 下溢**：
   - `training_seed`（$n=3$，核心结论口径）：对 `seed=42, 43, 44` 三个独立训练模型的配对差值计算双侧配对 $t$ 检验、Student-$t$ 95% CI（$df=2$）及 Wilcoxon 符号秩检验（注：$n=3$ 时双侧精确符号秩检验最小可达 $p=0.25$，故小样本种子层以 $t$ 检验与置信区间为主）。
   - `candidate_training_seeds_vs_fixed_baseline`（$n=3$，`C0=0` 确定性冻结基线专用口径）：明确 `C0` 为无独立训练重复的确定性冻结基线（`deterministic_frozen_baseline`），对其与 `C1/C2/C3` 的比较采用**针对固定基线的单样本 $t$ 检验（`one_sample_t_test_against_fixed_baseline`）**。
   - `paired_episode`（$n=600$，固定模型任务层补充证据）：在同一 Checkpoint、同一 `episode_id=0..599` 上计算双侧配对 $t$ 检验与 Wilcoxon 符号秩检验。
   - **对数空间高精度计算与 Holm 校正**：全部 $p$ 值均通过 `scipy.stats.t.logsf` / `scipy.stats.norm.logsf` 在自然对数空间计算，并在**未截断的原始对数概率**上执行 Holm 逐步校正（`holm_adjust_log`）；输出包含 `p_value`（科学计数法或 `<1e-300`）、`log10_p_value`、`p_value_display` 与对应校正字段，彻底消除浮点截断/下溢导致的 `p=0`。详见 [`STAGE07_R1_STATISTICAL_AUDIT.md`](../outputs/stage07_ablation/STAGE07_R1_STATISTICAL_AUDIT.md)。
2. **物种级混淆矩阵恢复**：
   - 通过每个 Episode 支持集类别映射 `slot_to_species` 将局部槽位 `0..4` 还原为全局真实物种 ID（CUB Val 50 类、NABirds 317 类），绝不将不同 Episode 的局部标签 `0..4` 直接当作固定物种。
   - 同时区分 `mean_episode_macro_f1_percent`（逐 Episode 5 类 Macro-F1 等权均值）与 `mean_species_macro_f1_percent`（跨全部查询汇总后的真实物种级 Macro-F1）。

---

## 4. 核心产物索引

- 实验盘点清单：[`outputs/stage07_ablation/experiment_inventory.csv`](../outputs/stage07_ablation/experiment_inventory.csv)
- 四组消融主表：
  - [`backbone_ablation.csv`](../outputs/stage07_ablation/backbone_ablation.csv)
  - [`distance_ablation.csv`](../outputs/stage07_ablation/distance_ablation.csv)
  - [`training_budget_ablation.csv`](../outputs/stage07_ablation/training_budget_ablation.csv)
  - [`representation_ablation.csv`](../outputs/stage07_ablation/representation_ablation.csv)
- 统计与泛化汇总：
  - [`seed_summary.csv`](../outputs/stage07_ablation/seed_summary.csv)、[`overall_summary.csv`](../outputs/stage07_ablation/overall_summary.csv)
  - [`significance_tests.csv`](../outputs/stage07_ablation/significance_tests.csv)
  - [`generalization_gap.csv`](../outputs/stage07_ablation/generalization_gap.csv)、[`metrics_summary.csv`](../outputs/stage07_ablation/metrics_summary.csv)
- 混淆矩阵与失败分析：
  - [`confusion_matrix_nabirds_species.csv`](../outputs/stage07_ablation/confusion_matrix_nabirds_species.csv)、[`confusion_matrix_cub_val_species.csv`](../outputs/stage07_ablation/confusion_matrix_cub_val_species.csv)、[`confusion_top_pairs.csv`](../outputs/stage07_ablation/confusion_top_pairs.csv)
  - [`failure_analysis.md`](../outputs/stage07_ablation/failure_analysis.md)
  - [`STAGE07_FINAL_ACCEPTANCE.md`](../outputs/stage07_ablation/STAGE07_FINAL_ACCEPTANCE.md)
