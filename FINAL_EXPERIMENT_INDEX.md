# 科研实验全周期最终档案索引 (FINAL_EXPERIMENT_INDEX)

> 本文记录 2026-11-09 的统一训练阶段。当前进度见 [工程状态](PROJECT_STATUS.md) 和 [候选模型错误分析](reports/cub_candidate_error_analysis_2026-11-13.md)。CUB test 已用于第一轮历史比较，文中的 val_confirmation 使用 CUB 验证类。后续独立确认以 [评估协议](docs/independent_eval_protocol.md) 为准。

**版本基准**: 2026-11-09 终版\
**代码基准指纹**: `b6bf3be18b502e27cd9a8e9d7c4b1528f8bd90e35d9ad8b74b72e3d4be5ff048`\
**数据基准**: CUB-200-2011 官方划分（`train: 100 类 / 5,890 张`，`val: 50 类 / 2,947 张`，测试集封存隔离）

---

## 一、科研实验演进四阶段总表

| 阶段代号 | 实验根目录 | 核心目的与方法 | 关键输出成果 | 阶段定位 | 后续测试准入 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Stage 1A** | `outputs/cub_study_v1/` | 探索少样本细粒度原型网络基线，筛选温度超参数 $\tau$ | 历史训练日志、温度对比 CSV | 历史探索基准 | 否（仅作前期对比） |
| **Stage 1B** | `outputs/cub_dn4_fusion_v1/` | 探索冻结特征下原始 DN4、马氏距离及初步双分支融合 | 历史评估 CSV、运行记录 JSON | 暴露问题阶段：发现原始 DN4 显著弱于 ProtoNet | 否（训练条件未对齐） |
| **Stage 2** | `outputs/cub_dn4_diagnostics_v2/` | 5 维度空间诊断（7x7 网格、BBox 重叠率）与单因素消融（A–E） | `ablation_*.csv`, 诊断图 `fig1`–`fig4` | 机理诊断与方案筛选：证实支持集范数门控（D2）为最优局部改进 | 否（基于冻结特征选型） |
| **Stage 3** | `outputs/cub_dn4_unified_v2/` | 统一受控条件（相同 ResNet-18、120-ep 预算、相同 262k Adapter）训练 8 款模型 | **48 个正式检查点 `best.pt`**、全量 CSV 表 | **主实验基准**：确立 M1、M2d、M3c 核心候选 | **是（核心候选模型来源）** |

---

## 二、主实验 (Stage 3: `outputs/cub_dn4_unified_v2`) 规范资产清单

### 1. 规范控制依据
- **配置文件**: [`configs/dn4_unified_training_v2.json`](configs/dn4_unified_training_v2.json)（SHA256: `4bbb9cd7f9b0da3a238070b630524ee211e77dfcdf343ff8be84d6f2a26cacda`）
- **训练与评估脚本**: [`scripts/run_dn4_unified_training_v2.py`](scripts/run_dn4_unified_training_v2.py)（SHA256: `e0ef1fe75969e33d198823fe2ac76eb73797f90fd21e97311399aec772fc137c`）
- **数据清单文件**: [`data/manifests/cub_train_val_manifest_20261109.json`](data/manifests/cub_train_val_manifest_20261109.json)（SHA256: `7f9b88eb34fb813cefa7713d2f9547cb0ce4009772a08892f33c373b98fe4fa3`）
- **逐 Episode 记录**: `outputs/cub_dn4_unified_v2/unified_training_episode_metrics.csv`（2,880 行，SHA256: `a087c2361563df9c483770c63aa5f90bc4d3909d0de3ddae315f2072609591d4`）
- **逐种子汇总表**: `outputs/cub_dn4_unified_v2/unified_training_seed_summary.csv`（48 行，SHA256: `7f81b6d587fb9fef779669471bccbf605b3eb8a2b8143208280a1560cbf82534`）
- **总体全量汇总表**: `outputs/cub_dn4_unified_v2/unified_training_overall_summary.csv`（32 行，SHA256: `b416e98fc648598a39905c736c2b8f76d4579211f9125c90c5f0dbaaccce2deb`）
- **训练运行总记录**: `outputs/cub_dn4_unified_v2/unified_training_record.json`
- **对比可视化图**: `outputs/cub_dn4_unified_v2/figures/fig5_unified_training_and_confirmation.png`

---

## 三、锁定核心候选模型清单 (用于后续 CUB Test 与 NABirds 测试)

根据 Stage 3 统一训练与确认实验，正式锁定以下四款模型（3 款主力候选 + 1 款消融基线对照）：

### 1. 核心模型速查表

| 模型代码 | 模型标识符 (`model_id`) | 真实架构与度量定义 | 可训练参数量 | 1-Shot 确认集 Acc (%) | 5-Shot 确认集 Acc (%) | 角色定位 | 准入状态 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Ref** | `M1_global_cosine_protonet` | ResNet-18 + Adapter + 全局余弦原型度量 ($\tau=0.1$) | 262,144 | 78.67 ± 1.15 | 90.89 ± 3.67 | 全局强基准 | **已锁定** |
| **Ctrl** | `M2a_dn4_local_baseline` | ResNet-18 + Adapter + 原始 DN4 ($k=3$, 1/49 均匀加权) | 262,144 | 70.00 ± 1.76 | 83.78 ± 3.85 | 局部消融基准 | **已锁定** |
| **Cand-1** | `M2d_dn4_local_support_norm_gate` | ResNet-18 + Adapter + 支持集范数中位数门控局部 ($k=3$) | 262,144 | **78.89 ± 3.42** | 90.67 ± 2.40 | 最优局部改进 | **已锁定** |
| **Cand-2** | `M3c_fusion_support_norm_gate` | ResNet-18 + Adapter + M1 与 M2d 固定权重融合 ($\lambda=0.25$) | 262,144 | **80.22 ± 1.68** | **91.56 ± 2.69** | 最优综合融合 | **已锁定** |

---

### 2. 核心候选模型物理 Checkpoint 校验与哈希表 (24 个关键检查点)

#### A. 1-Shot 核心检查点
- **M1 (`M1_global_cosine_protonet`)**:
  - `seed42`: `outputs/cub_dn4_unified_v2/runs/M1_global_cosine_protonet_5way_1shot_seed42/best.pt` (SHA256: `2e370b3e953f4115a23318a6e2f4c846f25254beb7f610655b4c3dfee27f43ef`, Best Epoch: 4)
  - `seed43`: `outputs/cub_dn4_unified_v2/runs/M1_global_cosine_protonet_5way_1shot_seed43/best.pt` (SHA256: `94c08c61946e6c0020f3c84d85acd4226f1caf1d877f06f1f47327fe1781574b`, Best Epoch: 3)
  - `seed44`: `outputs/cub_dn4_unified_v2/runs/M1_global_cosine_protonet_5way_1shot_seed44/best.pt` (SHA256: `d3dd7b771c355cc750665e3ed931f43c10ff4195bd8998118d7d82f6cb48a165`, Best Epoch: 4)
- **M2a (`M2a_dn4_local_baseline`)**:
  - `seed42`: `outputs/cub_dn4_unified_v2/runs/M2a_dn4_local_baseline_5way_1shot_seed42/best.pt` (SHA256: `4dadf39765bddf25bd2f8fec05687fcff9da1689824ee7c7d6b215d1c5aa6f0f`, Best Epoch: 4)
  - `seed43`: `outputs/cub_dn4_unified_v2/runs/M2a_dn4_local_baseline_5way_1shot_seed43/best.pt` (SHA256: `61c8fdb94d88afa82b6fccd9ebc74c9f9707ae2c0e4a5c59bb0acca363109498`, Best Epoch: 3)
  - `seed44`: `outputs/cub_dn4_unified_v2/runs/M2a_dn4_local_baseline_5way_1shot_seed44/best.pt` (SHA256: `41138ac828ad1d04685c28976ff0253c35d6243f657e017b22382bec355ee298`, Best Epoch: 2)
- **M2d (`M2d_dn4_local_support_norm_gate`)**:
  - `seed42`: `outputs/cub_dn4_unified_v2/runs/M2d_dn4_local_support_norm_gate_5way_1shot_seed42/best.pt` (SHA256: `81d5217266e9c751b0d2cf1db5cb21e8b62e355e659809b71ec74b14197550c8`, Best Epoch: 3)
  - `seed43`: `outputs/cub_dn4_unified_v2/runs/M2d_dn4_local_support_norm_gate_5way_1shot_seed43/best.pt` (SHA256: `4878405e2d83704174aabb9ed51e36d72ca7fac80bfd7a18ff19c88f31e293e6`, Best Epoch: 4)
  - `seed44`: `outputs/cub_dn4_unified_v2/runs/M2d_dn4_local_support_norm_gate_5way_1shot_seed44/best.pt` (SHA256: `0ca1f91f8151d3d087b659b41a921ddbbf448fd0d6ee7760090faf9607b21496`, Best Epoch: 2)
- **M3c (`M3c_fusion_support_norm_gate`)**:
  - `seed42`: `outputs/cub_dn4_unified_v2/runs/M3c_fusion_support_norm_gate_5way_1shot_seed42/best.pt` (SHA256: `fa8d288bfac237d719be667aaf78f7c045cdd67b7e0eac7728d87a86cc6a4b0a`, Best Epoch: 4)
  - `seed43`: `outputs/cub_dn4_unified_v2/runs/M3c_fusion_support_norm_gate_5way_1shot_seed43/best.pt` (SHA256: `6b373248d3159c81d6e0aa5a95a03c7b2ae80a08c298b1b0c9d00658755488c8`, Best Epoch: 4)
  - `seed44`: `outputs/cub_dn4_unified_v2/runs/M3c_fusion_support_norm_gate_5way_1shot_seed44/best.pt` (SHA256: `5d2b4236744d9e08bd81307212a09a09e85ecb7e7c2694cd871c193240e3778e`, Best Epoch: 2)

#### B. 5-Shot 核心检查点
- **M1 (`M1_global_cosine_protonet`)**:
  - `seed42`: `outputs/cub_dn4_unified_v2/runs/M1_global_cosine_protonet_5way_5shot_seed42/best.pt` (SHA256: `de916716535dc007167cbc990aeb26e6e2ee17e0c9c965e8d0940e99d74a1dcb`, Best Epoch: 2)
  - `seed43`: `outputs/cub_dn4_unified_v2/runs/M1_global_cosine_protonet_5way_5shot_seed43/best.pt` (SHA256: `9c18128fef20aecbbcb8d7b44978ee2629b313763b32506fbc3729a94636d938`, Best Epoch: 1)
  - `seed44`: `outputs/cub_dn4_unified_v2/runs/M1_global_cosine_protonet_5way_5shot_seed44/best.pt` (SHA256: `4d89a0b20d8c9c00b1c068521660ce7317a30fc038c6bea2806347b048567cfd`, Best Epoch: 1)
- **M2a (`M2a_dn4_local_baseline`)**:
  - `seed42`: `outputs/cub_dn4_unified_v2/runs/M2a_dn4_local_baseline_5way_5shot_seed42/best.pt` (SHA256: `1b635628dba70b6fe6ef5eacd0da46fc852c1efbde7f343c8497ccd008c99bd8`, Best Epoch: 4)
  - `seed43`: `outputs/cub_dn4_unified_v2/runs/M2a_dn4_local_baseline_5way_5shot_seed43/best.pt` (SHA256: `9f0bb98eb10be61e959de73ba55fd305732ce23d9a82ad08812210433b7f258b`, Best Epoch: 2)
  - `seed44`: `outputs/cub_dn4_unified_v2/runs/M2a_dn4_local_baseline_5way_5shot_seed44/best.pt` (SHA256: `91028c1d12a53deb1936606eedb2f1deead9f347fb767723ea76808d1d1209ee`, Best Epoch: 1)
- **M2d (`M2d_dn4_local_support_norm_gate`)**:
  - `seed42`: `outputs/cub_dn4_unified_v2/runs/M2d_dn4_local_support_norm_gate_5way_5shot_seed42/best.pt` (SHA256: `17fa96f70b542d1c4487c0dc8fa36a3cd0378801a1fda0abb6507902b15b9c6a`, Best Epoch: 2)
  - `seed43`: `outputs/cub_dn4_unified_v2/runs/M2d_dn4_local_support_norm_gate_5way_5shot_seed43/best.pt` (SHA256: `79d7974d31a07baf00fdc45144d6420e03bc1ac63a1b4b50d674621aef0343ef`, Best Epoch: 4)
  - `seed44`: `outputs/cub_dn4_unified_v2/runs/M2d_dn4_local_support_norm_gate_5way_5shot_seed44/best.pt` (SHA256: `74cf5b7dd1e17f9304b8ee8ad5df03c35a28f988a114897da2cf91c3f7e0aaf5`, Best Epoch: 2)
- **M3c (`M3c_fusion_support_norm_gate`)**:
  - `seed42`: `outputs/cub_dn4_unified_v2/runs/M3c_fusion_support_norm_gate_5way_5shot_seed42/best.pt` (SHA256: `fe850bfc36ca0c4532418513ac30b1f3e30dda527fb932b90f8abef78aa77488`, Best Epoch: 1)
  - `seed43`: `outputs/cub_dn4_unified_v2/runs/M3c_fusion_support_norm_gate_5way_5shot_seed43/best.pt` (SHA256: `e353dbcd184357dffe30e0b1ab3928e42998c15c01278f0c132d88ec37abe7b7`, Best Epoch: 1)
  - `seed44`: `outputs/cub_dn4_unified_v2/runs/M3c_fusion_support_norm_gate_5way_5shot_seed44/best.pt` (SHA256: `461da45d5def5ccad496d6b5ce618b3e82bec4a30506d74b5b39474cfe631b65`, Best Epoch: 1)

*(注：非候选模型 M2b, M2c, M3a, M3b 的对应检查点同样完整保留于 runs/ 目录下，备查备验。)*
