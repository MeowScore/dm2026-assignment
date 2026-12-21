# 数据挖掘导论 2026 课程大作业

**作者：刘凯文　　学号：24371380　　学院：软件学院　　组队方式：单人成组**

> **代码仓库链接：** <https://github.com/MeowScore/dm2026-assignment>

本仓库完成课程大作业的**全部四个必做任务**，并选择**拓展一：跨模态异常检测**。报告 PDF、源码、实验结果和单人分工说明均可复现/查阅。

## 0. LaTeX 模板来源核验（已确认）

2026-12-21 收到用户提供的 Overleaf 项目导出包 `数据挖掘导论课程报告2026.zip`（SHA-256 `f9f86fb5fad6ea4c8595feeee791ed4685a3e644fb34ec847b59469ed060d2b8`）。核验结果：

- 导出包解压得到 **36 个模板文件**；与课程数据集内 `course-report-template.zip` 解压出的模板逐文件比较，**36/36 个文件的 SHA-256 完全一致**（0 个不同、0 个缺失）。两个 ZIP 容器本身的哈希不同，仅因压缩包元数据/生成方式不同，解压后的有效内容完全相同。
- 最终排版工程 `report/project/` 中，样式 `styles/course-report.sty`、`styles/acmart.cls`、latexmk、全部中英文字体及说明文档等 **34/36 个原模板文件保持字节级未改**；仅 `course-report.tex`（报告正文、图表与章节）和 `bib/course-report-references.bib`（本文实际引用的参考文献）按作业内容编辑，这是填写模板所必需的部分。
- 因此，最终报告 PDF 确实是使用你指定 Overleaf 项目所导出的同一版 LaTeX 模板排版生成。逐文件哈希与核验结论见 [`results/template_integrity.json`](results/template_integrity.json)。可复现命令：

```powershell
python scripts/verify_template.py "$HOME\Downloads\数据挖掘导论课程报告2026.zip"
```

说明：Overleaf 项目本身是需登录的私有项目 URL，直接匿名访问返回 HTTP 403；本次确认依据的是你提供的该项目导出包，而非直接访问在线项目。

## 1. 最终成果

| 任务 | 方法概述 | 独立测试结果 |
|---|---|---|
| 一、图像无监督聚类 | 冻结 DINOv2 ViT-S/14 的 CLS 特征，L2 归一化，$K=6$ 的 K-means；标签只用于评价 | ACC = NMI = ARI = **1.000**，Silhouette = **0.725** |
| 二、图像异常检测 | 冻结 Wide-ResNet50-2 的局部块特征（320×320）+ 256 维随机投影 + 正常记忆库最近邻；最大块距离；200 个五折折外正常分数校准 | 测试集 102 张：AUROC = AUPR = **1.000**，Accuracy = **0.990**，Precision = **0.968**，Recall = **1.000**，F1 = **0.984** |
| 三、CO₂ 时间序列预测 | 12×21 滑动窗口；仅训练段拟合标准化；LightGBM 预测相对上一时点的 CO₂ 增量，输入含全部历史水平、一阶差分与窗口统计 | Test RMSE = **3.174 ppm**，MAE = **1.744 ppm**，$R^2$ = **0.9803**；相对持续性基线 RMSE 降低 **6.23%** |
| 四、无监督疾病判断 | 仅正常训练：收缩协方差马氏距离、kNN、隔离森林、2 分量 GMM、稳健边际 z²；最终为隔离森林+GMM+稳健 z² 的秩证据等权融合，阈值取训练正常分数 99% 分位 | Test AUROC = **0.983**，AUPR = **0.870**；阈值下 Precision = **0.757**，Recall = **0.925**，F1 = **0.833**，Accuracy = **0.982** |
| 拓展一、跨模态异常检测 | 模态特定正常证据抽取 + 共享经验尾分数 + 正常留出校准的共形 p 值；分析分布偏移下的失效 | 同一共形层在图像与表格证据上运行；zipper 在 α=5% 时 FPR 达 25%，作为交换性失效的反例如实报告 |

完整实验数值（含验证集、消融、阈值敏感性、最差样本、误差分位）见 [`results/`](results/) 下的 JSON/CSV；报告正文对每个数值、公式与图表均有说明。最终 PDF：

- [`deliverables/数据挖掘导论2026课程大作业报告_24371380_刘凯文.pdf`](deliverables/数据挖掘导论2026课程大作业报告_24371380_刘凯文.pdf)
- [`deliverables/分工说明_24371380_刘凯文.pdf`](deliverables/分工说明_24371380_刘凯文.pdf)
- [`deliverables/24371380_刘凯文_数据挖掘导论2026课程大作业.zip`](deliverables/24371380_刘凯文_数据挖掘导论2026课程大作业.zip)（提交压缩包，见第 6 节）

## 2. 目录结构

```text
dm2026_assignment/
├── README.md
├── requirements.txt
├── scripts/
│   ├── extract_dataset.py       # 安全解压课程原始 ZIP，修正中文文件名
│   ├── task1_clustering.py      # 任务一：特征提取、聚类、评价
│   ├── task2_patchcore.py       # 任务二：PatchCore、OOF 校准、评价
│   ├── task3_forecasting.py     # 任务三：清洗、窗口、LGBM/岭回归/神经网络
│   ├── task4_thyroid.py         # 任务四：五种单模及秩证据融合
│   ├── extension_cross_modal.py # 拓展一：共形接口原型
│   ├── make_figures.py          # 由保存结果重绘全部报告图
│   ├── make_division_pdf.py     # 生成独立的分工说明 PDF
│   ├── verify_template.py       # 逐文件核验 Overleaf 导出包与最终模板
│   └── package_submission.py    # 组装最终提交 ZIP
├── results/                     # 指标 JSON、预测 CSV、逐图分数、调参记录
├── figures/                     # 报告用 PNG（300 dpi）
├── artifacts/                   # 轻量模型参数：LGBM txt、若干小型网络权重
├── report/
│   ├── template/                # 课程提供的原始模板（未修改）
│   └── project/                 # 可直接编译的最终 LaTeX 工程（自包含字体/图片）
└── deliverables/                # 最终报告 PDF、分工表 PDF、提交 ZIP
```

数据、预训练权重和本地依赖目录未纳入版本控制（见 `.gitignore`）。本机开发时依赖安装于 `.deps`，复现者按下一节正常使用虚拟环境即可，脚本不依赖 `.deps` 这一路径。

## 3. 环境配置

本项目在 Windows 11、Python 3.12、NVIDIA GeForce RTX 4060 Laptop GPU（8 GB，CUDA 12.6）上运行；树模型/表格实验使用 CPU 即可。任务二、三的默认训练流程依赖 CUDA GPU。

```powershell
# 在仓库根目录执行
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 先安装与本机 CUDA 12.6 匹配的 GPU 版 PyTorch（避免被后面的 pip 依赖解析覆盖成 CPU 版）
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1 torchvision==0.29.1
pip install -r requirements.txt

# 模型缓存放入仓库内，便于清理与复现
$env:TORCH_HOME = "$PWD\.cache\torch"
$env:HF_HOME = "$PWD\.cache\huggingface"
```

用到三个公开预训练骨干，首次运行自动下载，无需标签：ResNet-50（torchvision IMAGENET1K_V2）、Wide-ResNet50-2（IMAGENET1K_V2）、DINOv2 ViT-S/14（timm：`vit_small_patch14_dinov2.lvd142m`）。下载的权重仅位于本地 `.cache/`，不随提交包分发。

## 4. 数据准备

将课程的原始 `DM_2026_Dataset.zip` 放到任意本地路径，例如 `data/raw/DM_2026_Dataset.zip`，然后：

```powershell
python scripts/extract_dataset.py data/raw/DM_2026_Dataset.zip data/raw
python scripts/extract_dataset.py data/raw/DM_2026_Dataset/thyroid.zip data/extracted
python scripts/extract_dataset.py data/raw/DM_2026_Dataset/Cluster.zip data/extracted
python scripts/extract_dataset.py data/raw/DM_2026_Dataset/Image_Anomaly_Detection.zip data/extracted
```

脚本处理了 ZIP 中中文文件名的 GBK/CP437 编码，并拒绝任何越出目标目录的成员。天气文件保留在 `data/raw/DM_2026_Dataset/weather.csv`，其余三个嵌套数据集解压到 `data/extracted/`。报告 LaTeX 工程自包含模板字体与图片，不需要这些数据即可重新编译。

## 5. 一键按序复现实验

在已激活环境、仓库根目录下依次运行（任务一、二、三合计在单张 RTX 4060 Laptop 上约数分钟；特征缓存存在时更快）：

```powershell
python scripts/task1_clustering.py
python scripts/task2_patchcore.py --size 320 --dim 256
python scripts/task3_forecasting.py
python scripts/task4_thyroid.py
python scripts/extension_cross_modal.py

# 重绘报告全部图片，并重建独立分工说明 PDF
python scripts/make_figures.py
python scripts/make_division_pdf.py
```

说明：

- 固定种子：全局/随机划分 42；神经网络另报告种子 0、1、2。GPU cuDNN 运算可能存在末位浮点差异，JSON 记录的是本次运行结果。
- 任务一使用 `results/task1_features.npz` 缓存冻结特征；`--skip-extract` 可在缓存存在时跳过特征提取。若从零复现，不加该参数。
- 任务二使用 `.cache/task2_patch_features_{class}_320_256.npz` 缓存冻结骨干特征和 `.cache/task2_maps_*.npz` 供热图；删除 `.cache/` 后会重新提取。`--size 224` 为报告提到的低分辨率对照，未用于最终模型或图表。修改了设备自动选择：无 CUDA 时会回退 CPU，但速度显著变慢。
- 任务三会覆盖 `results/task3_*.json/csv` 和 `artifacts/task3_*`；`results/task3_lgbm_tuning.json` 是仅用验证集的 28 组随机搜索原始记录，最终脚本已写死最佳配置，无需重复调参。
- 任务四只使用 `train-set.csv` 的 1839 条正常样本拟合、定阈值。第 1933 条测试集的 `label` 仅在 `binary_metrics/roc_auc_score` 评价处读取。
- 拓展脚本需要先产生任务二的 `task2_validation_normal_*_320.csv`、`task2_scores_*_320.csv`。

预期关键输出：`results/task1_metrics.json`、`results/task2_patchcore_320.json`、`results/task3_metrics.json`、`results/task4_metrics.json`、`results/extension_cross_modal_metrics.json`。

## 6. 提交材料与压缩包

`deliverables/24371380_刘凯文_数据挖掘导论2026课程大作业.zip` 内部采用与压缩包同名的顶层文件夹，包含：

1. 实现报告 PDF（文件名含姓名学号）；
2. 代码仓库 README（含真实仓库链接）；
3. 小组分工明细 PDF（单人成组，姓名+100%）；
4. 便于评阅的源码（`scripts/`、`requirements.txt`）、结果表与图表。

提交 ZIP 是**精简评阅副本**：其中的 `README.md` 与 GitHub 仓库一致，仅省略了 `artifacts/`、`report/` 模板源工程、`results/` 下的大型 `.npz` 缓存，以及 `data/`、`.deps/`、`.cache/` 等无需评阅的内容。完整可复现仓库、模板工程和报告重新编译脚本均以上方 GitHub 链接为准；ZIP 内 PDF 已是编译好的最终版，无需再编译即可评阅。

作业要求的三项内容对应关系：报告 PDF、代码仓库链接（见本文件顶部）、独立分工说明 PDF。提交平台为课程通知中的北航云盘文件夹，截止时间以课程通知为准（2026-12-27 23:59，校历第 16 周周日）。

## 7. 报告重新编译

报告基于课程提供的 LaTeX 模板，`report/project/` 内保留 `fonts/`、`styles/`、`bib/`、图片与 `course-report.tex`，可直接作为 Overleaf 项目上传并以 **pdfLaTeX** 编译。Linux/macOS 可执行课程原始的 `bash build-course-report.sh`。在 Windows PowerShell 中，本仓库已测试通过的直接 `pdflatex + BibTeX` 脚本为 `build-report-windows.ps1`（已设置 MiKTeX 在 Windows 下需要的分号 `TEXINPUTS`，不依赖 `latexmk`）：

```powershell
cd report/project
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build-report-windows.ps1
```

脚本依次运行 pdfLaTeX、BibTeX 和两次交叉引用重编译并复制 PDF。若 MiKTeX 首次编译缺宏包，可在 PowerShell 临时执行 `initexmf --set-config-value="[MPM]AutoInstall=1"` 打开自动安装，完成后可用 `AutoInstall=2` 恢复询问；或直接用 Overleaf。本次最终编译为 14 页、0 个 overfull box、无未定义引用。最终编译好的 PDF 已另存至 `deliverables/`，不依赖本地 TeX 环境。

## 8. 方法诚实性与限制

- 任务一所有对照方法在该简单数据上都接近满分；报告明确指出颜色直方图的轮廓系数更高，并未夸大深度特征的优势。
- 任务二只把正常训练图用于记忆库；50 张带标异常仅做验证与工作点选择，测试标签只在最终评价读取。测试集 AUROC/AUPR=1 是该 102 张小样本的观测，不代表所有工业场景无误差。
- 任务三保留一个原始 100 分钟时钟缺口；34 个缺失目标仅插值作为滞后输入，不作为评分标签。仅做一个时间顺序留出集，极端尖峰使 RMSE 明显高于 MAE，报告单列误差厚尾与失效时间点。
- 任务四阈值 99% 分位是预先设定的正常误报预算近似；测试正常误报 28/1839=1.52%，无监督模型存在 7/94 漏诊，不能用于真实医疗诊断。拓展一的 zipper 共形过报警反例说明交换性假设不能被忽略。

## 9. 参考文献

报告引用 20 项可核查文献（含 DOI/arXiv 信息），BibTeX 位于 [`report/project/bib/course-report-references.bib`](report/project/bib/course-report-references.bib)，全部由报告正文引用。
