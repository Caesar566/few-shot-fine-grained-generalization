# 实验输出

统一输出目录为 `outputs/`，现有 `output/` 内容已迁入，报告、可视化与检查证据纳入 Git。

- `cub_preview/`：CUB 数据预览。
- `stage01_data/`：第一阶段数据检查，包含 `cub_dedup/` 逻辑去重审计。
- `stage02_backbone/`：第二阶段 Backbone 与初始化检查。
- `stage03_smoke_train/`、`stage04_training/`、`stage05_protonet/`、`stage06_nabirds/`：阶段化训练、度量比较、配对 episodic 评测与 NABirds 跨数据集迁移输出。
- [stage07_ablation/](stage07_ablation/) 含四组消融、三种子与逐 episode 记录、置信区间、显著性检验和图表。见 [最终验收](stage07_ablation/STAGE07_FINAL_ACCEPTANCE.md)、[逐种子结果](stage07_ablation/seed_summary.csv)和[复现说明](../docs/stage07_ablation.md)。

历史 JSON、日志中的旧绝对路径为当时运行记录，保留原文；当前脚本与 Markdown 链接已更新。迁移没有运行训练或修改原始数据。

`runs/` 保存本地检查点和训练记录，`episodes/` 保存任务计划，`evaluations/` 保存复评记录。已归档的实验统计、任务计划和图表按阶段随仓库分发，权重、特征缓存和大型逐 query 预测留在本地。

正式报告需要多随机种子和足够数量的固定测试 episode；单个 episode 的贯通检查不构成实验结论。

现有 `cub_study_v1/` 含第一轮 CUB 测试与验证选模记录。`cub_weight_sweep_v1/`、`cub_5shot_selection_v1/`、`cub_fixed_feature_v1/`、`cub_simclr_v1/`、`cub_random_frozen_v1/`、`cub_method_ablation_v1/`、`cub_meta_baseline_v1/` 和 `cub_scope_v1/` 为后续验证集实验；它们的结果索引见 `reports/cub_progress_2026-10-23.md`。检查点和 episode 计划保留用于复核，不提交 Git。

`cub_fce_v1/`、`cub_fce_5shot_v1/` 为完整上下文 Matching Networks 的专门 1-shot/5-shot 训练；`cub_supervised_v1/` 为监督最近类中心对照；`cub_budget_v1/` 和 `cub_budget_comparison_v1/` 为长预算与原短训的同任务验证。结果和限制见 `reports/cub_followup_2026-10-23.md`。

`cub_temperature_v1/` 与 `cub_temperature_comparison_v1/` 为 1-shot 可学习温度对照；`cub_combination_v1/`、`cub_combination_comparison_v1/` 和 `cub_combination_recheck_v1/` 为 5-shot 标准化、收缩马氏和温度组合及配对验证。它们全部是验证集记录，见 `reports/cub_temperature_combination_2026-11-06.md`。

## DN4 统一训练与错误分析

- `cub_dn4_diagnostics_v2/` 保存局部诊断结果，`cub_dn4_unified_v2/` 保存统一训练检查点、固定验证任务和指标。详见 [统一训练档案](../FINAL_EXPERIMENT_INDEX.md)。
- `cub_candidate_errors_v1/` 保存 `errors.jsonl` 逐图记录及 `summary.json` 混淆汇总。汇总另存于 [reports/records](../reports/records/cub_candidate_error_summary_20261113.json)，解读见 [错误分析报告](../reports/cub_candidate_error_analysis_2026-11-13.md)。
