# 深度学习作业协作约定

开始前读 [主控交接](docs/coordination/MASTER.md)、[进度表](docs/coordination/PROGRESS.md)和本次作业的 `assignments/HWnn/STATUS.md`。确认当前指令、工作目录和输入版本。计划表中的待办项需要另行派工。

## 当前范围

派工前先核对[任务登记](docs/coordination/TASKS.md)的最新阶段。六次作业都不做 Qt 相关工作，也不要求界面截图、相关思考题或打包。保留非 Qt 环境检查和实验过程取证。拓展优先选两条不同内容，只有一条可做时选一条，无独立拓展时不加项。同一个目标的实现与验证合计一条。不得因原题或指导书中仍列出其他内容就自动恢复或追加。

## 工作范围

- 统一主控维护共享文档、任务登记和 Git 版本。作业主控维护自己负责的清单，核验本作业的产物。
- 单次执行只处理指令中分配的一项任务，写入指定路径，结果交回对应作业主控。不横向派工，不操作共享的 Git 索引或远端。
- 保留原题、教学工程布局和原始数据。按需新建目录。新增可执行代码时补充可复现的运行方法与测试，遵循现有工程的布局。
- 文档使用 UTF-8、仓库相对路径和清晰的分节标题。嵌套列表缩进两格。

## Word 报告

各作业主控从 `assignments/HWnn/report/template/` 取对应模板。按[Word 报告模板](docs/coordination/STANDARDS.md#word-报告模板)套用原生样式，正文小四宋体，英文和数字用 Times New Roman，标题独立于正文。已有稿件保留原件，在副本中调整。含个人信息的文件只存入本次作业的 `private/`。

## 实时进度

- 作业主控在派工、回执、受阻、恢复、部分完成和验收时，立即更新本次 `STATUS.md` 的“最新进展”和对应计划行末列“状态”。统一主控维护 [PROGRESS.md](docs/coordination/PROGRESS.md) 的阶段表与日期。具体取值见[主控交接](docs/coordination/MASTER.md)。
- 开始协调工作时确认本机看板可用。服务未运行时，按 [README](README.md) 中的 `.\.venv\Scripts\python.exe -B -X utf8 -m tools.progress` 启动。保持侧栏实时刷新，避免重复启动或重复开页。单任务执行聊天不改看板、不操作服务。
- 看板测试使用 `.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p 'test_progress*.py'`。提交主题在唯一编号后用一句话概括实际修改。

## 环境与验证

- 按 [README](README.md) 在根目录创建 Python 3.11 的 `.venv`。依赖使用 `requirements-p02.txt` 和 Windows 版本约束。脚本直接运行，无构建步骤。
- `.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v` 运行离线测试。安装后用 `.\.venv\Scripts\python.exe -X utf8 -m pip check` 核对依赖。
- 数据准备和 GPU 版本见 [P02 记录](docs/coordination/P02.md)。运行 `.\.venv\Scripts\python.exe -X utf8 -u -m tools.check_p02`。可加 `--hw HW04` 等选项单独核查。要求显卡时附加 `--require-cuda`。
- 先为修复补充失败用例，再验证修复。测试放在 `tests/`。原档、模型、隔离库、缓存及本地配置不提交。

## 提交检查

从仓库根目录运行 `Get-ChildItem -Force` 和 `git status --short --branch`。仅按清单暂存，核对 `git diff --cached --name-status`、`git diff --cached --check` 及实际差异，排除个人信息、会话记录和不属于本次任务的改动。遵循[版本记录](docs/coordination/VERSIONS.md)中的编号和远端核验步骤。
