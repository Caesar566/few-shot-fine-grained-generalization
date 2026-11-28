# 工程目录存储位置与 C 盘隔离专项审计报告 (DRIVE_LOCATION_AUDIT)

**审计时间**: 2026-11-09\
**最高优先级规约**: 严格限定在 D 盘工程目录操作，禁止在 C 盘创建任何项目工作文件、数据副本、模型权重或缓存。\
**审计状态**: **100% 合规通过。所有文件、缓存与环境严格收敛于 D 盘工程目录内部，C 盘零项目文件泄漏。**

---

## 一、工作区与运行环境位置审计

| 审计维度 | 物理绝对路径 | 所在驱动器 | 合规状态 |
| :--- | :--- | :---: | :---: |
| **当前工作区绝对路径 (Current Working Directory)** | `D:\YMU\class\project\few-shot-fine-grained-generalization` | **D 盘** | **严格合规** |
| **项目实际物理根目录 (Project Root)** | `D:\YMU\class\project\few-shot-fine-grained-generalization` | **D 盘** | **严格合规** |
| **活动 Python 解释器环境 (`sys.executable`)** | `D:\YMU\class\project\few-shot-fine-grained-generalization\.venv\Scripts\python.exe` | **D 盘** | **严格合规** |
| **Python 第三方依赖包库 (`site-packages`)** | `D:\YMU\class\project\few-shot-fine-grained-generalization\.venv\Lib\site-packages` | **D 盘** | **严格合规** |
| **PyTorch Hub 缓存目录 (`torch.hub.set_dir`)** | `D:\YMU\class\project\few-shot-fine-grained-generalization\data\cache\torch` | **D 盘** | **严格合规** |
| **官方预训练模型权重存储位置** | `D:\YMU\class\project\few-shot-fine-grained-generalization\data\cache\torch\checkpoints` | **D 盘** | **严格合规** |
| **自监督模型权重存储位置** | `D:\YMU\class\project\few-shot-fine-grained-generalization\data\cache\weights` | **D 盘** | **严格合规** |
| **Episode 方案缓存目录** | `D:\YMU\class\project\few-shot-fine-grained-generalization\data\cache\episodes` | **D 盘** | **严格合规** |
| **CUB-200-2011 原始数据集路径** | `D:\YMU\class\project\few-shot-fine-grained-generalization\data\raw\CUB_200_2011` | **D 盘** | **严格合规** |
| **正式数据清单与哈希文件** | `D:\YMU\class\project\few-shot-fine-grained-generalization\data\manifests` | **D 盘** | **严格合规** |
| **实验输出与 48 个检查点目录** | `D:\YMU\class\project\few-shot-fine-grained-generalization\outputs\cub_dn4_unified_v2` | **D 盘** | **严格合规** |

---

## 二、本轮修改文件清单 (共 10 项，全量位于 D 盘)

经 `git status` 核验，本轮所有修改的 Tracked 文件绝对路径如下：

1. `D:\YMU\class\project\few-shot-fine-grained-generalization\outputs\README.md`
2. `D:\YMU\class\project\few-shot-fine-grained-generalization\PROJECT_STATUS.md`
3. `D:\YMU\class\project\few-shot-fine-grained-generalization\README.md`
4. `D:\YMU\class\project\few-shot-fine-grained-generalization\reports\README.md`
5. `D:\YMU\class\project\few-shot-fine-grained-generalization\src\pattern_recognition_coursework\engine\evaluate.py`
6. `D:\YMU\class\project\few-shot-fine-grained-generalization\src\pattern_recognition_coursework\engine\experiment.py`
7. `D:\YMU\class\project\few-shot-fine-grained-generalization\src\pattern_recognition_coursework\models\few_shot.py`
8. `D:\YMU\class\project\few-shot-fine-grained-generalization\src\pattern_recognition_coursework\models\metrics\local.py`
9. `D:\YMU\class\project\few-shot-fine-grained-generalization\tests\test_advanced_models.py`
10. `D:\YMU\class\project\few-shot-fine-grained-generalization\tests\test_training_entry.py`

**D 盘合规率**: **10/10 (100%)**

---

## 三、本轮新建核心文件清单 (全量位于 D 盘)

### 1. 根目录终审报告与索引文件
- `D:\YMU\class\project\few-shot-fine-grained-generalization\FINAL_EXPERIMENT_INDEX.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\RESEARCH_STATUS_20261109_FINAL.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\MODEL_DEFINITION_AUDIT.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\EXPERIMENT_RESULT_RECONCILIATION.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\CLEANUP_CANDIDATES.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\PROJECT_BEFORE_CLEANUP.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\EXPERIMENT_INDEX.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\LOCAL_MATCH_DIAGNOSTICS.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\DN4_IMPROVEMENT_REPORT.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\DN4_FUSION_EXPERIMENT_REPORT.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\PROJECT_AUDIT.md`

### 2. 报告目录 (`reports/`)
- `D:\YMU\class\project\few-shot-fine-grained-generalization\reports\DATA_SPLIT_AUDIT.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\reports\CLEANUP_LOG.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\reports\EXPERIMENT_INDEX.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\reports\RESEARCH_STATUS_20261109.md`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\reports\DRIVE_LOCATION_AUDIT.md` (本文档)

### 3. 数据清单与结构化记录 (`data/manifests/` & `reports/records/`)
- `D:\YMU\class\project\few-shot-fine-grained-generalization\data\manifests\cub_train_val_manifest_20261109.json`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\reports\records\model_definition_audit_20261109.json`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\reports\records\episode_overlap_audit_20261109.json`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\reports\records\experiment_artifacts_audit_20261109.json`

### 4. 独立审计与验证工具 (`scripts/`)
- `D:\YMU\class\project\few-shot-fine-grained-generalization\scripts\audit_model_definitions.py`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\scripts\audit_cub_train_val.py`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\scripts\audit_episode_overlap.py`
- `D:\YMU\class\project\few-shot-fine-grained-generalization\scripts\audit_experiment_artifacts.py`

**D 盘合规率**: **100%（所有新建文件均保存在 D 盘工程目录中，未在 C 盘创建任何副本）**。

---

## 四、C 盘用户目录与缓存区安全排查

为彻底排除 Python 解释器、PyTorch 或临时文件在 Windows C 盘用户目录下产生隐蔽残留，对以下典型位置进行了专项全盘关键词检索：

- `C:\Users\13468\.cache\`
- `C:\Users\13468\Desktop\`
- `C:\Users\13468\Documents\`
- `C:\Users\13468\AppData\Local\Temp\`

### 检索排查结果
- 针对关键词 `few-shot`, `cub`, `dn4`, `protonet`, `nabirds` 进行遍历扫描；
- 扫描结果确认：**在上述 C 盘目录中不存在任何本项目生成的文件、模型、权重或缓存**（仅有系统其他运行时中命名的无关图标文件，如 `cuboid.js` 或时区 `Cuba`，与本项目无关）；
- PyTorch 预训练模型下载缓存严格通过工程代码中的 `torch.hub.set_dir("data/cache/torch")` 指向 D 盘，**未向 `C:\Users\13468\.cache\torch` 写入任何数据**。

---

## 五、最终验收确认声明

经系统化路径核验与磁盘物理审计，做出如下终审结论确认：

> [!IMPORTANT]
> **最终确认声明**：\
> **所有本轮新增的项目文件、审计报告、实验数据、缓存和模型输出均严格位于 `D:\YMU\class\project\few-shot-fine-grained-generalization` 内部，未在 C 盘创建任何项目副本或工作文件。项目工作目录、Python 虚拟环境与各类缓存重定向完全符合最高优先级工程规范。**
