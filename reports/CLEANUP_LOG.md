# 项目冗余文件与临时缓存清理日志 (CLEANUP LOG)

**执行时间**: 2026-11-09\
**执行分支**: `feature-yhc`\
**执行策略**: 严格遵循开题报告及数据保全原则，先生成 `CLEANUP_CANDIDATES.md`，经确认安全后仅清除自动化测试临时输出与 Python 运行时编译缓存，完整保留全部实验权重、数据集文件、历史记录与科研代码。

---

## 一、清理前后工程统计对比

| 指标项 | 清理前状态 (`PROJECT_BEFORE_CLEANUP.md`) | 清理后状态 | 差值 / 释放容量 |
| :--- | :---: | :---: | :---: |
| **工程全量非 venv/git 文件数** | 12,797 | 12,656 | **-141 文件** (删除 142 个缓存，新增 1 个候选清单) |
| **工程总磁盘占用** | 8,272.46 MB | 8,186.52 MB | **释放 85.94 MB** |
| **核心 outputs 目录占用** | 6,719.07 MB | 6,719.07 MB | **0 MB (100% 完整保留)** |
| **核心 data 目录占用** | 1,442.07 MB | 1,442.07 MB | **0 MB (100% 完整保留)** |
| **Git 跟踪状态与修改** | 10 个修改文件 | 10 个修改文件 | **完全一致，无任何意外损伤** |

---

## 二、被清理的文件与目录清单

清理脚本精确删除了以下 11 个目录分类中的临时文件：

1. **`.pytest_tmp/`** (89 个文件，85.47 MB):
   - 由单元测试（如 `test_training_entry.py` 等）自动生成的临时 Mock 数据集及 Mock 权重。
   - 包含临时 Mock 检查点 `test_meta_baseline_checkpoint_0/.../best.pt` (42.7 MB) 和 `test_validation_only_training_0/.../best.pt` (42.7 MB)。
   - 确认无任何真实科研数据，已安全清除。
2. **`.pytest_cache/`** (5 个文件，0.01 MB):
   - PyTest 运行产生的步骤与结果缓存 (`v/cache/stepwise` 等)。已安全清除。
3. **`scripts/__pycache__/`** (11 个文件，0.09 MB):
   - 脚本运行产生的 Python 字节码缓存 (`.pyc`)。已安全清除。
4. **`tests/__pycache__/`** (22 个文件，0.20 MB):
   - 测试脚本运行产生的 Python 字节码缓存。已安全清除。
5. **`src/pattern_recognition_coursework/` 及其子包中的 `__pycache__/`** (15 个文件，0.17 MB):
   - `src/pattern_recognition_coursework/__pycache__/` (1 文件)
   - `src/pattern_recognition_coursework/analysis/__pycache__/` (3 文件)
   - `src/pattern_recognition_coursework/data/__pycache__/` (4 文件)
   - `src/pattern_recognition_coursework/engine/__pycache__/` (2 文件)
   - `src/pattern_recognition_coursework/models/__pycache__/` (1 文件)
   - `src/pattern_recognition_coursework/models/backbones/__pycache__/` (1 文件)
   - `src/pattern_recognition_coursework/models/metrics/__pycache__/` (3 文件)
   - 已全量安全清除。

**累计清理**: 142 个文件，释放 85.94 MB 磁盘空间。

---

## 三、严格保留的资产核实

清理后，系统再次校验了全部核心科研资产：

1. **CUB 原始数据与划分文件**:
   - `data/splits/train_images.txt` (5,890 图, SHA256: `8ae8741f...`)
   - `data/splits/val_images.txt` (2,947 图, SHA256: `8f5b47df...`)
   - `data/splits/test_images.txt` (2,951 图, 保持未触碰状态)
   - `data/manifests/cub_train_val_manifest_20261109.json` (完整记录 8,837 张图像的哈希、路径、类别及解码状态)
2. **预训练模型与缓存权重**:
   - `data/cache/torch/checkpoints/resnet18-f37072fd.pth` (ImageNet 官方 ResNet-18)
   - `data/cache/weights/checkpoint_100-resnet18-simclr-imagenet1k.ckpt`
   - `data/cache/weights/simclr_resnet18_backbone.pt`
3. **三个阶段实验全部产物**:
   - **Phase 1**: `outputs/cub_dn4_fusion_v1/` 与 `outputs/cub_study_v1/`（历史基线与演进记录）
   - **Phase 2**: `outputs/cub_dn4_diagnostics_v2/`（消融实验与诊断 CSV/JSON/PNG）
   - **Phase 3**: `outputs/cub_dn4_unified_v2/`（统一训练 8 类变体、48 个 `best.pt` 权重文件、全量 `metrics.json` 和汇总 CSV）
4. **代码与审计测试工具**:
   - `src/pattern_recognition_coursework/` 全部源码
   - `scripts/audit_cub_train_val.py` (CUB 数据集审计工具)
   - `scripts/audit_episode_overlap.py` (验证集划分独立性审计工具)
   - `scripts/audit_experiment_artifacts.py` (48 个模型检查点物理核验工具)
