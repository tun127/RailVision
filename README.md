# RailVision 1.4 · 钢轨表面缺陷检测与标注质检

[1.4 训练、消融与部署结果](docs/1.4实验与验收.md)　·　[逐图验证记录](experiment/v14/predictions.json)　·　[阈值与融合实现](study.py)

**模型没有画框，如何避免把漏检当成负样本？** 在 96 张含参考缺陷的验证图中，四视图融合阈值 0.30 下有 34 张没有候选。工作台会把这类记录送入零预测队列，由人工补框或确认无目标。未确认的空标签不会进入训练导出。

进入“演示模式”可以用单独的 20 张公开样例操作，支持恢复初始状态。点击“融合溯源”可逐框检查四个来源及投票；“阈值与误差”可调整工作点和匹配 IoU，并按类别定位误检、漏检。困难样本支持按七类因素评分、Top-K 去重与批量复核。

[检测界面](docs/print/detection12.png)　·　[审核操作指南](docs/标注审核.md)　·　[实验记录](docs/1.2实验与验收.md)　·　[架构与算法](docs/架构与算法.md)

RailVision 给标注员提供一条可追溯的工作流程。模型先在钢轨图像上提出候选框，人工修正后，系统把原始预测、最终标注和质检提示分别保存。审核者可以导出 YOLO 数据、筛出困难样本，也可以打印一页复核单，说明某个框为什么被保留或删掉。

![RailVision 1.3 标注审核工作台](docs/review13.png)

**连续审核**　点击画布后，按 W 画框，F 聚焦小目标，方向键按原图像素微调，按住 H 对照原图。Enter 确认后自动切图，Ctrl+S 留给下一轮复核。右侧可开启“跳过已确认图片”。[快捷键与草稿规则](docs/标注审核.md)

## 一张图，两个候选框，为什么留下分数较低的那个？

在 [val_0001.jpg](sample/images/val_0001.jpg) 上，双模型给出了两个 squat 候选。下方框融合分数约 0.554，与公开参考框不匹配。中部框得分约 0.316，与参考框的 IoU 约为 0.744。按这份参考标注审核，保留中部框，移除下方框。可在[逐图预测记录](experiment/strong/both.json)中搜索 val_0001.jpg，对照模型候选框和公开参考框。

融合分数表示四个视图对同一类别的支持程度，不能直接解释为缺陷概率。公开标注也可能有遗漏，所以系统把分歧列为待复查项，最终由人工判断。明确确认的空标签按负样本处理。

## 如何运行

仓库包含推理权重、20 张演示图、实验记录和测试。Windows 上安装 64 位 Python 3.11 和 Python 启动器后，执行以下命令。也可以下载 [源码 ZIP](https://github.com/tun127/RailVision/archive/refs/heads/main.zip)，解压后依次双击两个批处理文件。

```powershell
git clone https://github.com/tun127/RailVision.git
cd RailVision
.\install.bat
.\start.bat
```

首次安装需要联网，会创建项目独立的 `.venv`，默认安装 PyTorch 2.5.1 CUDA 12.1 版。推理优先使用可用的 NVIDIA GPU，也支持 CPU。装好后可离线启动，浏览器默认打开 http://127.0.0.1:18501 ，若端口已占用，以终端显示为准。仅在本机使用，只加载可信的模型文件。

1. 打开 **智能检测**，选“双模型复核”，输入尺寸 416、NMS IoU 0.50、融合分数 0.30。选择全部可读图片，执行推理。样例前 10 张留给模型做预标注，后 10 张带参考标签。
2. 在 **标注审核** 选 `val_0001.jpg`，打开公开参考层。可拖动、缩放、删框和改类别。启用“保存或确认后自动下一张”，按 Enter 确认。参考层仅供比对，不会写入工作标注。
3. 在 **数据集管理** 导出已确认的 YOLO 标签和 A4 复核单。打开下载的 HTML，按 Ctrl+P 打印。**数据质检** 可以定位到源图，检查重复图片、模糊、坐标错误、高重叠、疑似漏标和错标等问题。
4. 在困难样本页按分数查看优先复查项，导出图片与对应标注。演示图来自验证集，不能再放回本次实验训练集。个人记录保存在 `runtime/library`，重复推理会保留人工工作。

## 验证结果

固定 96 张验证图，每张含一个公开参考框，按同类、IoU ≥ 0.50 一对一匹配，汇总所有框计算微平均。双模型对 YOLOv8s 和继续微调的 YOLOv8n 分别运行原图及水平翻转，每张图共四次前向。

| 方案 | 分数阈值 | 命中 | 误报 | 漏检 | 精确率 | 召回率 | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [YOLOv8n 继续微调](experiment/refined/report.json) | 0.25 | 39 | 47 | 57 | 45.35% | 40.63% | 42.86% |
| [YOLOv8s](experiment/strong/report.json) | 0.25 | 48 | 60 | 48 | 44.44% | 50.00% | 47.06% |
| [双模型复核](experiment/strong/both.json) | 0.30 | 39 | 27 | 57 | 59.09% | 40.63% | 48.15% |
| 双模型复核 | 0.20 | 52 | 48 | 44 | 52.00% | 54.17% | 53.06% |

**阈值如何选？** 从 0.30 降到 0.20，额外命中 13 个参考目标，同时增加 21 个误报。优先减少待审框时可先试 0.30，优先找回更多候选时可试 0.20。这里没有测量标注员实际节约的时间。

YOLOv8s 在 2,864 张筛选后的训练图上微调 24 轮，单模型复验 mAP@0.5 为 43.31%，mAP@0.5:0.95 为 19.45%。这些 AP 数据只对应单模型。可查看[训练曲线数据](experiment/strong/results.csv)和[评估界面](docs/print/metrics12.png)。

**适用范围**　阈值在验证集上选择。公开测试集经保守相似性筛查后仅留 10 张，微调版 YOLOv8n 命中 8 个、误报 8 个，双模型 0.30 命中 6 个、误报 7 个。[留出样本结果](experiment/holdout/check.json)不足以证明双模型稳定优于单模型。项目用于预标注和复核研究，不能作为线路安全判定依据。

## 测试与复现

完整复现 1.4 的六种方案、续训和 ONNX 评测，见[运行说明](docs/1.4实验与验收.md)。原验证实验保留在下方。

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
