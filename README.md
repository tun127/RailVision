# RailVision 2.0 · 离线标注与视频检测

[2.0 操作与部署教程](docs/2.0工作台.md) · [架构变化、实测与局限](docs/2.0验收.md)

- **离线标注**　系统设置 → 创建钢轨或货运数据集 → 标注审核。支持矩形、多边形、关键点、整图分类和视频关键帧插值。已有模型可选批量检测。
- **视频监控**　批量检测 → 视频与设备 → 导出设备包。相同模型可以在工作台回放视频，也可以独立运行 edge.py。设备推理仅验证过本机钢轨 ONNX 检测，不提供安全联动。
- **铁路货运**　目前为未训练模板。车门状态、零部件和货物异常可先定义标注规范、建立数据版本。以下所有已有检测结果均为钢轨或通用模型实验。

首次安装请使用 Python 3.11，依次运行 install.bat、check-env.bat 和 打开RailVision.bat。使用现有图库前请备份 runtime/library。

本地快速验证可运行以下命令。脚本只使用仓库已有钢轨权重及演示图片，不下载货运模型。设备目录不能与已有目录重名。

~~~powershell
.\.venv\Scripts\python.exe package_edge.py models/rail_refined.pt runtime/devices/rail416
.\.venv\Scripts\python.exe verify20.py runtime/devices/rail416/model.onnx
~~~

## 保留的钢轨工作流

[Windows 安装](#如何运行) · [标注指南](docs/标注审核.md) · [RailGuard 接入与复测](docs/RailGuard.md) · [训练与部署实验](docs/1.4实验与验收.md)

RailVision 把批量检测、手动画框、人工审核和数据质检放在一个离线工作台中。所有入口共用一份 SQLite 图库。每个项目独立保存图片顺序、标注版本和上次查看的位置。

| 需要做什么 | 在哪里操作 |
| --- | --- |
| 让模型预标注 | 在「批量检测」填写项目名，选择图片或整个文件夹，点击「开始检测」。 |
| 自己画框 | 在「标注审核」新建手动标注项目。选类别后直接拖动画框，这批图片不参与默认批量预标注。 |
| 接着上次的工作 | 在「标注审核 → 我的项目」按项目名称和编号选择。手动项目与检测项目可交替操作。 |
| 质检或导出 | 在「数据管理」选择项目范围，检查未检出图片、质量问题和困难样本。只导出通过检查的已确认标注。 |
| 查看实验效果 | 到「模型评估」查看效果概览、误差分析或模型对比。 |

**保存方式**　按 Enter 确认，按 Ctrl+S 保存待复核。已保存的项目在关窗或重启后仍可打开。未提交的草稿只在当前浏览器标签页暂存。正式数据保存在 `runtime/library`，不会随源码提交。

**可选权重**　仓库自带双模型方案。[安装并校验 RailGuard](docs/RailGuard.md) 后，钢轨三类数据集会优先使用外部权重。可在「模型与参数」中切换。未安装外部模型也能直接完成整个工作流程。

**同图复测**　397 张公开测试图上，外部模型 mAP50 为 74.01%，自训模型为 69.18%。在置信度 0.30 下，外部模型多命中 45 个目标，也多出 42 个未匹配预测。相似图筛查标记了其中 387 张，结果仅描述该公开划分。[分项指标及数据局限](docs/RailGuard.md)

**模型没有画框，如何避免把漏检当成负样本？** 在 96 张含参考缺陷的验证图中，四视图融合阈值 0.30 下有 34 张没有候选。工作台会把这类记录送入未检出图片列表，由人工补框或确认无目标。未确认的空标签不会进入训练导出。

**历史预测回放**　展开「模型评估 → 模型对比 → 双模型如何选框」，可以回放未操作的内置样例，检查两个模型在原图和镜像上的投票。历史回放不运行模型。验证样例和实际推理结果分开标识。

![标注审核工作台，历史界面示例](docs/review13.png)

**连续审核**　点击画布后，按 W 画框，F 聚焦小目标，方向键按原图像素微调，按住 H 对照原图。Enter 确认后自动切图，Ctrl+S 留给下一轮复核。右侧可开启“跳过已确认图片”。[快捷键与草稿规则](docs/标注审核.md)

## 一张图，两个候选框，为什么留下分数较低的那个？

在 [val_0001.jpg](sample/images/val_0001.jpg) 上，双模型给出了两个 squat 候选。下方框融合分数约 0.554，与公开参考框不匹配。中部框得分约 0.316，与参考框的 IoU 约为 0.744。按这份参考标注审核，保留中部框，移除下方框。可在[逐图预测记录](experiment/strong/both.json)中搜索 val_0001.jpg，对照模型候选框和公开参考框。

融合分数表示四个视图对同一类别的支持程度，不能直接解释为缺陷概率。公开标注也可能有遗漏，所以系统把分歧列为待复查项，最终由人工判断。明确确认的空标签按负样本处理。

## 如何运行

仓库包含原有推理权重、20 张演示图、实验记录和测试。Windows 上安装 64 位 Python 3.11 和 Python 启动器后，执行以下命令。也可以下载 [源码 ZIP](https://github.com/tun127/RailVision/archive/refs/heads/upgrade/2.0.zip)，解压后依次双击两个批处理文件。

```powershell
git clone --branch upgrade/2.0 https://github.com/tun127/RailVision.git
cd RailVision
.\install.bat
.\start.bat
```

首次安装需要联网，安装器创建项目独立的 `.venv`。推理优先使用可用的 NVIDIA GPU，也支持 CPU。安装完成后可以离线使用。

- Windows 上双击 **打开RailVision.bat** 即可打开独立工作台。也可以运行 `start.bat` 在默认浏览器中打开。旧版 `demo.bat` 兼容同一工作区。
- 如需创建桌面快捷方式，目标程序选 Windows PowerShell，参数为 `-NoProfile -WindowStyle Hidden -File "项目目录\Open-RailVision.ps1"`，将项目目录替换为实际绝对路径。退出后后台服务会自动回收，已保存的项目保留。
- 第一次启动会载入 20 张公开样例，前 10 张用于预标注，后 10 张保留参考标注。导出含内置验证样例的批次时，整个包会标记为验证用途，避免数据泄漏。导入个人图片请创建独立项目。只加载可信模型文件。

## 原有模型的验证结果

固定 96 张验证图，每张含一个公开参考框，按同类、IoU ≥ 0.50 一对一匹配，汇总所有框计算微平均。双模型对 YOLOv8s 和继续微调的 YOLOv8n 分别运行原图及水平翻转，每张图共四次前向。

| 方案 | 分数阈值 | 命中 | 误报 | 漏检 | 精确率 | 召回率 | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [YOLOv8n 继续微调](experiment/refined/report.json) | 0.25 | 39 | 47 | 57 | 45.35% | 40.63% | 42.86% |
| [YOLOv8s](experiment/strong/report.json) | 0.25 | 48 | 60 | 48 | 44.44% | 50.00% | 47.06% |
| [双模型复核](experiment/strong/both.json) | 0.30 | 39 | 27 | 57 | 59.09% | 40.63% | 48.15% |
| 双模型复核 | 0.20 | 52 | 48 | 44 | 52.00% | 54.17% | 53.06% |

**阈值如何选？** 从 0.30 降到 0.20，额外命中 13 个参考目标，同时增加 21 个误报。优先减少待审框时可先试 0.30，优先找回更多候选时可试 0.20。这里没有测量标注员实际节约的时间。

**只给零预测图追加提示会怎样？** 仍以 0.30 生成正式候选，在 34 张零预测图中按需回看分数 ≥ 0.20 且 < 0.30 的融合组。23 张图可以给出 29 个提示，13 个与参考匹配，16 个未匹配。其余 11 张完全没有提示，仍要检查全图。[逐图统计](experiment/v14/clue_review.json)只评估提示覆盖情况，人工确认后才可导出。正式预测和标准指标保持不变。

YOLOv8s 在 2,864 张筛选后的训练图上微调 24 轮，单模型复验 mAP@0.5 为 43.31%，mAP@0.5:0.95 为 19.45%。这些 AP 数据只对应单模型。可查看[训练曲线数据](experiment/strong/results.csv)和[评估界面](docs/print/metrics12.png)。

1.4 补充了两组短续训。按 batch 8 同口径验证，原 s 模型用 416 输入的 mAP50 为 43.30%，续训 512 模型用 512 输入为 46.33%。两项都在同一验证集上测量。普通工作区可选择 `rail_s512.pt`，四视图依旧使用原来的两份权重。

**适用范围**　阈值在验证集上选择。公开测试集经保守相似性筛查后仅留 10 张，微调版 YOLOv8n 命中 8 个、误报 8 个，双模型 0.30 命中 6 个、误报 7 个。[留出样本结果](experiment/holdout/check.json)不足以证明双模型稳定优于单模型。项目用于预标注和复核研究，不能作为线路安全判定依据。

## 测试与复现

可选浏览器测试需要 Playwright 和本机 Edge。运行 `python tests/browser_manual.py` 检查手动标注、两个 AI 项目交替操作、草稿恢复、重开与按项目导出。`python tests/browser_smoke.py` 检查回放和未检出图片复核。安装外部权重后还可运行 `python tests/browser_railguard.py` 复测单张预标注。测试使用独立的临时目录。

只看历史结果可运行 `python train14.py`。运行 `python clues.py` 会用归档视图重算低分提示的验证统计。两项都不执行训练。复现 1.4 的六种方案、续训和 ONNX 评测，见[运行说明](docs/1.4实验与验收.md)。原验证实验保留在下方。

在项目根目录运行 `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`。测试覆盖真实推理、融合、标注读写、质检、报表数字和打印单等。部分断言绑定随仓库发布的模型与实验结果。

<details>
<summary>从公开数据重新训练</summary>

完整训练图片未打包。另取项目副本以保留原始结果，将 [RSD-YOLO v1.0 原包](https://github.com/camellia6497/RSD-YOLO-Dataset/releases/download/v1.0.0/RSD-YOLO-Dataset-v1.0.zip) 放到根目录。准备脚本会校验摘要，按固定种子抽样，再用感知哈希和局部特征过滤相似图片。训练需要 CUDA 环境，硬件和库版本会影响结果。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py prepare.py .\RSD-YOLO-Dataset-v1.0.zip
& $py prepare.py .\RSD-YOLO-Dataset-v1.0.zip --expanded
& $py train.py runs/rail
& $py evaluate.py runs/rail
& $py refine.py
& $py evaluate.py runs/refine --refined
& $py train_strong.py runs/strong
& $py evaluate.py runs/strong --strong
& $py consensus.py
& $py check_holdout.py
```

参见 [1.2 实验记录](docs/1.2实验与验收.md)。公开版将三个钢轨模型中的本机训练路径替换为相对路径，权重张量保持一致，文件摘要同步更新。另一个局部分类实验未作为默认方案，仓库保留脚本和记录，未打包该分类器。

</details>

## 数据与许可

钢轨数据来自 camellia6497 整理的 [RSD-YOLO Dataset](https://github.com/camellia6497/RSD-YOLO-Dataset)，按发布方标注的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 保留署名。项目对图片进行抽样、去重筛查和重命名，为审核演示分离部分标签，在界面截图上叠加检测结果。三类目标为 spalling、wheel burn、squat。

应用源码采用 [AGPL-3.0](LICENSE)。第三方数据、模型与依赖保留相应授权。详见[来源、变更与许可](docs/来源与许可.md)。
