# 维护规则

本目录保存教程范围、写作和代码质量的长期规则。贡献流程、验证命令与提交要求见[贡献指南](../../CONTRIBUTING.md)。

## 定位与结构调整

教程以中文和 C++ 为主线，帮助学习者构建可替换组件、可验证改动的单机推理服务。CPU 完成完整主线，单卡 CUDA 扩展执行后端，多模态扩展输入路径；扩展继续复用生成、缓存、调度和服务接口。Python 用于算法说明或测试数据，保持一套 C++ 运行时。

训练与生产集群运维不属于主线；多 GPU、分布式等扩展随独立、可复现的实验建设。模型与策略的当前能力见[模型支持说明](../reference/model_support.md)，对象关系和章节分工见[系统架构](../reference/architecture.md)。

新增算法、后端或输入模态先归入已有章节与模块；只有出现新的稳定依赖阶段和独立验收产物时，才新增或拆分章节。调整后同步核对导读、代码 README、测试归属、导航与资产索引。新增框架对照更新[生态索引](../reference/ecosystem/README.md)。

## 规则入口

| 文件 | 职责 |
| --- | --- |
| [教程写作规则](./tutorial_writing_guidelines.md) | 页面模板、原理说明、术语、框架对照与图片 |
| [代码质量规则](./code_quality_guidelines.md) | 接口、实现、独立测试、模型准入与两轮验收 |

新规则优先合入现有文件。单章问题清单、阶段计划、审核过程、终端输出和当前优先级留在被 Git 忽略的交接文档或本地归档；长期有效的结论再提炼为共享规则。

## 验证与记录

按[修改范围选择验证命令](../../CONTRIBUTING.md#选择验证命令)，局部测试与真实模型、CUDA、网络、性能实验使用对应代码 README 的入口。记录实际运行、跳过或受阻的项目，能力声明以已通过的测试和实验为依据。

CI 只接入输入输出稳定、失败条件明确、结论可重复的检查。个人扫描和主观文风审核放在被 Git 忽略的 `scripts/local/`；脚本职责与分级见[脚本说明](../../scripts/README.md)。

## 网站发布

中文正文由 `source/` 经 `docs/` 的符号链接交给 VitePress；独立首页为 `docs/index.md`，产物为 `docs/.vitepress/dist/`。基础路径由 `docs/.vitepress/site.mjs` 统一定义，构建产物由工作流上传，仓库保存源文件。

网站布局、配色与正文阅读样式统一在 `docs/.vitepress/theme/styles.css` 维护。

1. 首次在仓库 `Settings → Pages → Source` 选择 **GitHub Actions**，将 `github-pages` 环境的部署来源限制为 `main`。
2. PR 只验证；`main` 的推送或在 `main` 手动运行工作流时，文档检查、CPU 回归和发布验收全部成功后才部署。只有部署任务具有 Pages 写权限，配置见[CI 工作流](../../.github/workflows/ci.yml)。
3. 发布后核对 Actions 输出的网址，检查首页、章节深层页、图片、源码和旧小节跳转。默认地址为 `https://datawhalechina.github.io/cpp-llm-engine/`；组织、仓库或域名变化时同步核对基础路径。

本地运行 `npm run docs:check-links` 和 `npm run docs:preview`，访问终端地址下的 `/cpp-llm-engine/`。验证失败查看相应测试；部署失败检查 Pages 来源、Actions 权限、环境保护规则与部署日志。修复后在 `main` 重跑工作流；恢复旧内容也通过 PR 验证后发布。
