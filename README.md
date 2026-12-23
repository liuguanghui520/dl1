# dl1

东北大学 2026 年深度学习课程的六次作业。下表可下载各次作业的公开报告和空白模板，或查看原题、任务清单与实验工程。

第 1 至 5 次作业已完成分项核验。第 6 次已完成离线评测，两项外部大模型对照尚未实测，附件核验部分完成。详见[进度表](docs/coordination/PROGRESS.md)及[版本记录](docs/coordination/VERSIONS.md)。

| 作业 | 题目 | 计划与验收 | 实验工程 | Word 报告 |
| --- | --- | --- | --- | --- |
| HW01 | [神经网络基础](2026-东北大学-深度学习-第1次作业.md) | [第 1 次清单](assignments/HW01/STATUS.md) | 手推、代码纠错与 MNIST 对照 | **[公开报告](assignments/HW01/report/HW01.docx)** · [模板](assignments/HW01/report/template/HW01.dotx) · [填写版](assignments/HW01/report/template/HW01.docx) |
| HW02 | [神经网络的学习与正反向传播](2026-东北大学-深度学习-第2次作业.md) | [第 2 次清单](assignments/HW02/STATUS.md) | 手推、Affine 层纠错与梯度计时 | **[公开报告](assignments/HW02/report/HW02.docx)** · [模板](assignments/HW02/report/template/HW02.dotx) · [填写版](assignments/HW02/report/template/HW02.docx) |
| HW03 | [CIFAR-10 图像分类](2026-东北大学-深度学习-第3次作业.md) | [第 3 次清单](assignments/HW03/STATUS.md) | [实验指导书](图像分类/图像分类/docs/实验指导书.md) | **[公开报告](assignments/HW03/report/HW03-CIFAR10.docx)** · [模板](assignments/HW03/report/template/HW03.dotx) · [填写版](assignments/HW03/report/template/HW03.docx) |
| HW04 | [YOLO 目标检测](2026-东北大学-深度学习-第4次作业.md) | [第 4 次清单](assignments/HW04/STATUS.md) | [实验指导书](YOLO训练平台/YOLO训练平台/docs/实验指导书.md) | **[公开报告](assignments/HW04/report/HW04-目标检测实验报告.docx)** · [模板](assignments/HW04/report/template/HW04.dotx) · [填写版](assignments/HW04/report/template/HW04.docx) |
| HW05 | [中文文本分析](2026-东北大学-深度学习-第5次作业.md) | [第 5 次清单](assignments/HW05/STATUS.md) | [实验指导书](中文文本分析/中文文本分析/docs/实验指导书.md) | **[公开报告](assignments/HW05/report/HW05.docx)** · [模板](assignments/HW05/report/template/HW05.dotx) · [填写版](assignments/HW05/report/template/HW05.docx) |
| HW06 | [RAG 检索增强生成](2026-东北大学-深度学习-第6次作业.md) | [第 6 次清单](assignments/HW06/STATUS.md) | [实验说明](RAG/RAG/实验说明.md) | **[公开报告](assignments/HW06/report/HW06.docx)** · [模板](assignments/HW06/report/template/HW06.dotx) · [填写版](assignments/HW06/report/template/HW06.docx) |

双击 `.dotx` 新建报告，或复制 `.docx` 后填写。两版均已设置小四宋体、英文和数字 Times New Roman，以及独立的主标题和三级标题。[查看样式及填写说明](docs/coordination/STANDARDS.md#word-报告模板)。

## 实时作业看板

[打开本机看板](http://127.0.0.1:18726/) · [查看静态进度表](docs/coordination/PROGRESS.md)

- 顶部圆环按 P00–P06 统计已完成阶段。分项进度按六份清单的计划编号统计，仅整项验收后计入已验收。点击作业行查看最新进展、分项说明与状态。
- 近期修改列出本地 Git 最近三次提交，展开后共五次。点击版本标识查看对应的 GitHub 提交，尚未推送的提交暂时没有远端页面。待提交内容按作业和文件类型汇总。
- 页面可见时每 5 秒刷新，切回页面或点击右上角的刷新按钮也会更新。计数随主控保存的清单变化。页面不读取聊天或训练进程。项目进度和 Git 记录分别检查，清单暂时不完整时保留上次有效数据并提示。

看板仅监听本机，使用 Python 3.11 标准库及 Git，无需 Qt、机器学习依赖或前端构建。在仓库根目录的 PowerShell 中按需启动，已在运行时直接打开链接即可。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m tools.progress
```

也可用 `py -3.11 -B -X utf8 -m tools.progress`。前台运行可按 Ctrl+C 停止。系统重启后需要重新启动服务。看板的离线测试命令如下。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p 'test_progress*.py'
```

## 完成期限

六份作业须在 **2026 年 12 月 30 日 00:00 前**完成（北京时间）。[交付排期](docs/coordination/PROGRESS.md)将 12 月 27 日定为六份初稿齐备日，12 月 29 日 20:00 为终稿交付目标。[P02 非 Qt 自检](docs/coordination/P02.md)已通过，下一阶段为 P03。

## 当前作业范围

按 [M002 任务登记](docs/coordination/TASKS.md)执行。六次作业均免做 Qt 相关内容。拓展优先做两条。第 1 次无独立拓展，第 2 次选唯一的加分题，第 3 至 6 次各选两条。原题和教学工程保留原貌。

## 非 Qt 运行和测试

在仓库根目录用 Windows x64、Python 3.11 和 PowerShell 运行。脚本直接执行，无需构建。已有本项目环境时跳过创建步骤。全新环境可先用以下命令安装 uv 0.14.0 和依赖。首次准备需要联网，后续自检与单元测试离线运行。

```powershell
py -3.11 -m pip install uv==0.14.0
py -3.11 -m uv venv --python 3.11 .venv
py -3.11 -m uv pip install --python .venv/Scripts/python.exe pip setuptools -r requirements-p02.txt -c constraints-p02-win311.txt
.\.venv\Scripts\python.exe -X utf8 -m pip check
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

完整自检还需要 MNIST、本地中文嵌入模型和课程原包。将 `$rsod` 设为课程提供的 `rsod-original.zip` 路径。只检查一份时可单独准备对应资源，运行时加 `--hw HW03` 等参数。数据工具只补缺件，遇到校验冲突会停止。

```powershell
$rsod = '.\rsod-original.zip'
.\.venv\Scripts\python.exe -X utf8 tools\prepare_p02_data.py --mnist --bge --rsod-zip $rsod
.\.venv\Scripts\python.exe -X utf8 -u -m tools.check_p02
```

标准安装可用 CPU。[P02 检查记录](docs/coordination/P02.md)列出 CUDA 版安装方法、输入来源和结果。复核显卡时加 `--require-cuda`，设备不可用会以非零退出码结束。请勿用根目录 `setup_env.py` 安装本次环境，该脚本含已取消的 Qt 流程。

## 协作入口

- [主控交接](docs/coordination/MASTER.md)说明职责、通信与恢复流程。
- [任务登记](docs/coordination/TASKS.md)记录批次、编号和回执。
- [交付标准](docs/coordination/STANDARDS.md)列出截图、数据与报告检查项。
- [版本记录](docs/coordination/VERSIONS.md)说明如何定位 GitHub 上的阶段成果。

公开仓库只保留可分享的内容。带个人信息的课程提交件、聊天地址和凭据只在本地管理。
