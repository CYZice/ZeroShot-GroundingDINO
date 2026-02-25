# ZeroShot-GroundingDINO-Baseline (零样本目标检测基线)

本项目实现了基于 GroundingDINO 的零样本目标检测系统，并在 COCO 数据集的未见过类（Unseen Classes）上进行了评测。

## 1. 环境配置 (Environment Setup)

本项目推荐使用 Conda 环境。

```bash
# 创建并激活环境
conda create -n pytorch python=3.9
conda activate pytorch

# 安装依赖
pip install -r requirements.txt
```

**依赖列表**:
- torch, torchvision (CUDA 版本推荐)
- transformers
- pycocotools
- pillow, opencv-python

## 2. 数据集准备 (Dataset Preparation)

本项目使用 COCO 2014/2017 数据集。请确保 `coco_data` 目录结构如下：

```
coco_data/
  annotations/
    instances_val2017.json
  val2017/
    *.jpg
```

如果未准备好数据，请运行数据准备脚本（需联网）：
```bash
python prepare_dataset.py
```

## 3. 一键运行与评测 (Run & Evaluation)

运行以下命令即可复现所有实验（Baseline, Template, Description, Synonym Expansion）并生成结果：

```bash
# 运行完整评测流程（包含推理、评估、生成结果JSON）
python eval_coco.py
```

该脚本会依次执行：
1.  **Baseline**: 使用纯类名作为 Prompt。
2.  **Template**: 使用 "a photo of a {class}" 模板。
3.  **Description**: 使用细粒度描述。
4.  **Synonyms**: 使用同义词扩展策略。

运行结束后，会在根目录生成 `results_*.json` 文件，并打印每个实验的 mAP 指标。

## 4. 可视化与分析 (Visualization & Analysis)

如需生成可视化对比图和失败案例分析图，请添加 `--visualize` 参数：

```bash
python eval_coco.py --visualize
```

结果将保存在：
- `viz_comparison/`: 不同 Prompt 策略的检测效果对比图。
- `failure_cases/`: 典型失败案例（漏检、误检）。

## 5. 项目结构 (Project Structure)

- `baseline.py`: 基础推理脚本。
- `eval_coco.py`: 核心评测脚本，包含所有实验逻辑。
- `prepare_dataset.py`: 数据集下载与准备脚本。
- `local_model/`: 本地缓存的 GroundingDINO 模型权重。
- `研究报告.md`: 详细的实验报告与结果分析。

## 6. 交付物对照

本节按作业要求的交付物逐条列出本仓库对应文件/目录，便于验收。

### 6.1 代码仓库

1. 环境说明（conda/pip requirements）
   - `requirements.txt`
   - 本 README 的「1. 环境配置」

2. 推理脚本、评测脚本、一键运行说明
   - 一键运行入口（推理 + 评测 + 生成结果 JSON）：`eval_coco.py`
     - 默认会依次跑 4 组实验：Baseline / Template / Description / Synonyms
     - 可选生成可视化与失败案例：`python eval_coco.py --visualize`
   - 单图推理脚本（辅助）：`baseline.py`
   - 数据集准备脚本：`prepare_dataset.py`

### 6.2 实验报告（PDF/Markdown）

1. 方法简介、零样本设定、实验设计
2. 定量结果表格、可视化案例
3. 失败案例分析（至少 2 张图）

对应文件：
   - 实验报告（Markdown）：`研究报告.md`
   - 可视化对比图：`viz_comparison/`
   - 失败案例图：`failure_cases/`

### 6.3 结果文件

1. 检测结果（JSON/COCO 格式等）
   - `results_baseline.json`
   - `results_template.json`
   - `results_description.json`
   - `results_synonyms.json`

2. 关键日志（训练/推理参数、阈值等）
   - 关键运行参数来自 `eval_coco.py` 的命令行参数并会在控制台打印（如 device、Prompt 预览等）
   - 建议保存控制台输出作为日志（示例）：
     - `python eval_coco.py --limit 500 --box-threshold 0.25 --text-threshold 0.25 --nms-iou 0.5 > run_log.txt`
