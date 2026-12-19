# 深度学习作业协作约定

开始前读 [主控交接](docs/coordination/MASTER.md)、[进度表](docs/coordination/PROGRESS.md)和本次作业的 `assignments/HWnn/STATUS.md`。确认当前指令、工作目录和输入版本。计划表中的待办项需要另行派工。

## 工作范围

- 统一主控维护共享文档、任务登记和 Git 版本。作业主控维护自己负责的清单，核验本作业的产物。
- 单次执行只处理指令中分配的一项任务，写入指定路径，结果交回对应作业主控。不横向派工，不操作共享的 Git 索引或远端。
- 保留原题、教学工程布局和原始数据。按需新建目录。新增可执行代码时补充可复现的运行方法与测试，遵循现有工程的布局。
- 文档使用 UTF-8、仓库相对路径和清晰的分节标题。嵌套列表缩进两格。

## 提交检查

从仓库根目录运行 `Get-ChildItem -Force` 和 `git status --short --branch`。仅按清单暂存，核对 `git diff --cached --name-status`、`git diff --cached --check` 及实际差异，排除个人信息、会话记录和不属于本次任务的改动。遵循[版本记录](docs/coordination/VERSIONS.md)中的编号和远端核验步骤。
