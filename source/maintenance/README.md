# Maintenance 维护规则

这里仅保存跨章节、长期有效的治理规则。普通学习者不需要阅读；贡献流程、测试命令和提交要求以仓库根目录的 [`CONTRIBUTING.md`](../../CONTRIBUTING.md) 为准。

## 权威文件

| 文件 | 负责的问题 |
| --- | --- |
| [tutorial_positioning.md](./tutorial_positioning.md) | 教程定位、范围、章节职责和结构调整条件 |
| [tutorial_writing_guidelines.md](./tutorial_writing_guidelines.md) | 导读、正文、代码 README、算法镜像、框架对照和图片规则 |
| [code_quality_guidelines.md](./code_quality_guidelines.md) | C++/CUDA 质量要求、审核顺序、证据和问题等级 |

阶段计划、迁移过程、单章审核、终端输出和当前优先级不进入本目录。此类内容保存在被 Git 忽略的交接文档或本地归档；其中形成跨章节稳定结论后，再提炼到上表对应文件。

## 使用顺序

修改教程范围或章节分工时先看定位；修改学习者页面或教学资产时看写作规则；新增模型、执行策略或修改实现、测试、公共接口时看代码质量与准入规则。`CONTRIBUTING.md` 只摘要贡献者必须执行的要求，不复制完整维护规则。

## 维护门禁

维护文档不复制各章运行命令。全局修改按范围执行下面的检查；真实模型、CUDA、网络 transport 和性能实验仍使用对应模块入口单独验证。

| 目的 | 命令 |
| --- | --- |
| 修改范围与空白 | `git status --short`、`git diff --check`、`git diff --stat` |
| 文档结构与站点 | `npm run docs:check-structure`、`npm run docs:check-reference`、`npm run docs:check-links` |
| 跨章脚本目录或入口 | `npm run test:check-script-catalog`、`npm run test:regression` |
| 默认无外部依赖回归 | `npm run test:regression` |
| 测试 owner 与发布验收 | `npm run test:check-contracts`、`npm run test:release-contracts` |

跨章脚本的目录职责、分级和依赖记录在 [`scripts/README.md`](../../scripts/README.md)。个人扫描和主观文风审核放在被 Git 忽略的 `scripts/local/`，不进入 CI；只有输入输出稳定、结论可重复的检查才进入共享门禁。

新增维护文件前先判断内容能否合入现有三类规则。没有新的长期职责时，不为一次任务、一个章节或一轮审核创建永久文件。

## 网站发布

网站正文由 `source/` 经 `docs/` 的符号链接交给 VitePress，发布产物为 `docs/.vitepress/dist/`。基础路径在 `docs/.vitepress/site.mjs` 定义，构建配置与链接检查器共同使用。

管理员或维护者首次在仓库 `Settings → Pages → Source` 选择 **GitHub Actions**，并将 `github-pages` 环境的部署来源限制为 `main`。现有 CI 对 PR 只验证；对 main 的推送或 main 上的手动运行，在文档检查、CPU 回归和发布契约全部成功后上传静态产物，再由独立部署任务发布。只有部署任务具有 Pages 写权限，无需提交构建目录或维护 gh-pages 分支。

默认目标地址为 `https://datawhalechina.github.io/cpp-llm-engine/`；首次发布后核对 Actions 环境输出的实际 URL，访问首页、章节深层页、图片和源码链接，再将在线入口加入根 README。修改组织名、仓库名或自定义域名时同步核对基础路径。

本地执行 `npm run docs:check-links` 和 `npm run docs:preview`，访问终端地址下的 `/cpp-llm-engine/`。发布失败时先区分验证失败与部署失败；前者查看对应测试，后者检查 Pages 来源、Actions 权限、环境保护规则和部署日志。配置修复后可在 main 手动重跑工作流；需要恢复旧内容时，通过回退内容的 PR 重新验证并发布。
