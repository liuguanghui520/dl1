# 版本记录

## 里程碑

| 标签 | 输入提交 | 保存范围 | 核验入口 |
| --- | --- | --- | --- |
| `DL26-PROJECT-M010` | [`467e229`](https://github.com/liuguanghui520/dl1/commit/467e2296905c2d3437feec697d07cd48c14af4c5) | 保存第 5 次语料划分和第 6 次文档解析的[首批实测结果](#首批实测结果) | [阶段文件](https://github.com/liuguanghui520/dl1/tree/DL26-PROJECT-M010) · [相对输入的变更](https://github.com/liuguanghui520/dl1/compare/DL26-PROJECT-M009...DL26-PROJECT-M010) |
| `DL26-PROJECT-M009` | [`b8f6dbb`](https://github.com/liuguanghui520/dl1/commit/b8f6dbb6227a48ae6eeff0e917d5059d257732b4) | 启动第 5、6 次作业，登记本地实验安排与待确认的外部调用 | [阶段文件](https://github.com/liuguanghui520/dl1/tree/DL26-PROJECT-M009) · [相对输入的变更](https://github.com/liuguanghui520/dl1/compare/DL26-PROJECT-M008...DL26-PROJECT-M009) |
| `DL26-PROJECT-M008` | [`13fc1e7`](https://github.com/liuguanghui520/dl1/commit/13fc1e7eee3d33f978f782fef289c5624ee5106b) | 登记第 3、4 次作业开工与取证指令，同步 P04 看板状态 | [阶段文件](https://github.com/liuguanghui520/dl1/tree/DL26-PROJECT-M008) · [相对输入的变更](https://github.com/liuguanghui520/dl1/compare/DL26-PROJECT-M007...DL26-PROJECT-M008) |
| `DL26-PROJECT-M007` | [`1a6bcfb`](https://github.com/liuguanghui520/dl1/commit/1a6bcfbc69f348a0dde789361244f6fe651ade18) | 为六份 Word 报告配置正文与独立标题样式，提供模板和填写版 | [阶段文件](https://github.com/liuguanghui520/dl1/tree/DL26-PROJECT-M007) · [相对输入的变更](https://github.com/liuguanghui520/dl1/compare/DL26-PROJECT-M006...DL26-PROJECT-M007) |
| `DL26-PROJECT-M006` | [`038110b`](https://github.com/liuguanghui520/dl1/commit/038110b8a05a81e76f2dea16ea0ffaa8c68d61af) | 交接前两次作业，预留首项并接通看板开工状态 | [阶段文件](https://github.com/liuguanghui520/dl1/tree/DL26-PROJECT-M006) · [相对输入的变更](https://github.com/liuguanghui520/dl1/compare/DL26-PROJECT-M005...DL26-PROJECT-M006) |
| `DL26-PROJECT-M005` | [`52458ff`](https://github.com/liuguanghui520/dl1/commit/52458ff0302fc35eb9229f9ec4532990c3fff9a8) | 增加实时作业看板、分项状态和近期修改时间线 | [阶段文件](https://github.com/liuguanghui520/dl1/tree/DL26-PROJECT-M005) · [相对输入的变更](https://github.com/liuguanghui520/dl1/compare/DL26-PROJECT-M004...DL26-PROJECT-M005) |
| `DL26-PROJECT-M004` | [`1d50fdc`](https://github.com/liuguanghui520/dl1/commit/1d50fdcc814f19efc395360259372416bcbb1da8) | P02 六份作业的非 Qt 运行环境、数据准备、离线验证与证据 | [阶段文件](https://github.com/liuguanghui520/dl1/tree/DL26-PROJECT-M004) · [相对输入的变更](https://github.com/liuguanghui520/dl1/compare/DL26-PROJECT-M003...DL26-PROJECT-M004) |
| `DL26-PROJECT-M003` | [`9062a57`](https://github.com/liuguanghui520/dl1/commit/9062a576ca9ff791abed7d33f301748a57fb0a13) | 统一六份作业完成期限和倒排计划，P02 等待通知 | [阶段文件](https://github.com/liuguanghui520/dl1/tree/DL26-PROJECT-M003) · [相对输入的变更](https://github.com/liuguanghui520/dl1/compare/DL26-PROJECT-M002...DL26-PROJECT-M003) |
| `DL26-PROJECT-M002` | [`fce77c7`](https://github.com/liuguanghui520/dl1/commit/fce77c720ddacb3916b0c554a8b88461934577b5) | P01 范围修订。移除 Qt 任务并确定九条拓展，未启动实验 | [阶段文件](https://github.com/liuguanghui520/dl1/tree/DL26-PROJECT-M002) · [相对输入的变更](https://github.com/liuguanghui520/dl1/compare/DL26-PROJECT-M001...DL26-PROJECT-M002) |
| `DL26-PROJECT-M001` | [`f9a731b`](https://github.com/liuguanghui520/dl1/commit/f9a731baffc74569d847754685d0afd35897f0f1) | P00 协作规则、P01 六份任务清单和验收记录，不含实验成果 | [阶段文件](https://github.com/liuguanghui520/dl1/tree/DL26-PROJECT-M001) · [相对输入的变更](https://github.com/liuguanghui520/dl1/compare/f9a731baffc74569d847754685d0afd35897f0f1...DL26-PROJECT-M001) |

用唯一标签定位保存版本。标签指向的完整提交 SHA 在提交生成后由 Git 解析，另存于本机核验记录。即使后续 `main` 前进，仍可按以下命令还原该里程碑的版本信息。

```powershell
git rev-parse 'DL26-PROJECT-M010^{commit}'
git show --stat --oneline DL26-PROJECT-M010
git ls-remote origin refs/tags/DL26-PROJECT-M010 'refs/tags/DL26-PROJECT-M010^{}'
```

带注释标签的第一项是标签对象，末尾带 `^{}` 的一项才是目标提交。

## 首批实测结果

M010 归档第 5、6 次作业的首批结果。两份作业均从 M008 开始，任务编号见 [M009 登记](TASKS.md)。本次仅保存已核对的两份数据文件和两张实测日志截图，实验脚本和报告仍由各作业主控维护。

- **HW05 · `DL26-H05-E01-T01-R01`**　`assignments/HW05/code/split.py` 采用种子 42。600 条记录含 574 个不同标题。原测试集有 12 条记录的标题也出现在训练集，涉及 11 个不同标题。交换 12 对同类记录后，训练集和测试集仍为 480 和 120 条。复核[划分清单](../../assignments/HW05/results/split.json)中的全部行号，每条记录恰好出现一次，两集各类计数保持不变，清洗后的标题交集为空。[查看划分截图](../../assignments/HW05/evidence/01_split.png)。
- **HW06 · `DL26-H06-E01-T01-R01`**　`assignments/HW06/code/run_local.py load R01` 离线调用 `RAG/RAG/steps/step1_load.py`，使用 CPU 双线程。[解析统计](../../assignments/HW06/results/R01/load/output/steps/step1_load/load_report.csv)中的文件名与输入目录逐一相符，6 种格式的 10 份文档均为 OK，提取字数合计 12,856。[查看解析截图](../../assignments/HW06/evidence/R01/load.png)。

## 保存步骤

1. 统一主控为项目分配 `DL26-PROJECT-Mnnn`，为单次作业分配 `DL26-Hnn-Mnnn`。定稿使用 `DL26-Hnn-FINAL-Vn`。先查本地和远端，已用标签不可移动或覆盖。
2. 记录本次任务编号、输入 SHA 和交付清单。实验另记实际运行代码、必要配置和输出依据。公开仓库不新增未脱敏报告、密钥、聊天记录、原始大数据或训练权重。
3. 仅暂存本次通过检查的文件。运行 `git diff --cached --name-status`、`git diff --cached --check`，复查差异后，以方括号包围的任务或里程碑编号作为提交前缀。
4. 给该提交创建带注释的标签。将目标分支与指定标签一同原子推送。遇到远程分歧先复核，不强推。
5. 核对远程分支和标签解引用后的提交 SHA，记录推送结果与时间。如连接中断，先查询远端，再决定是否补推，避免重复提交。
