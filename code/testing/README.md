# 公共测试基础设施

本目录为各章提供统一测试断言、CMake 注册规则和测试资产登记。章节测试仍放在各自 `tests/` 目录；这里不集中保存业务测试，也不替代每章的 `run.sh`。

## 代码架构

| 资产 | 职责 |
| --- | --- |
| `include/cpp_llm_engine/testing/test.h` | 提供不受 `NDEBUG` 影响的命名检查、前置条件和异常断言 |
| `include/cpp_llm_engine/testing/fault_injector.h` | 按命名故障点和调用次数触发一次性或持续失败 |
| `include/cpp_llm_engine/testing/logits_comparison.h` | 检查形状、有限值与非零范数，计算 Decoder 数值指标并稳定排序候选 |
| `cmake/CppLlmTesting.cmake` | 为测试目标接入公共头文件，并登记 owner、证据层级和迁移状态标签 |
| `chapter_test_contracts.json` | 记录测试源码、CMake target、所属章节、依赖章节和证据层级 |
| `tests/testing_self_test.cpp` | 验证公共断言自身在 Release 构建中仍然工作 |

`CHECK` 记录失败后继续当前用例，`REQUIRE` 在前置条件失败时停止当前用例，避免后续索引或解引用掩盖最初错误。CTest label 用于筛选证据范围，不作为测试是否通过的替代条件。

`compare_logits()` 沿用完整量化 Decoder 的数值门槛，不适合作为任意算子的统一误差预算。`passed` 仅表示该数值检查通过，排名与自由序列仍需单独检查。基础设施自检覆盖近分翻转、整体指标掩盖局部排名错误、明显数值错误、NaN/Inf、空输入和词表长度不匹配；通过 Release 验收进入 CI。

## 故障注入边界

`FaultInjector` 只由测试夹具持有。生产代码继续返回原有状态或错误信息，测试执行器、缓存适配器和 Transport writer 在指定交接点调用 `hit()`。故障点使用 `对象.阶段` 命名，例如 `executor.prefill_chunk`、`paged_kv.after_write`、`paged_payload.clear` 和 `transport.write`。

一次性模式用于验证某一步失败后的回滚，持续模式用于验证重复故障下的资源守恒。测试还应断言命中次数、请求终态和资源计数，不能只检查函数返回失败。并发测试可以共享一个注入器；内部计数受互斥锁保护。

## 新增测试的顺序

1. 在所属章节 `tests/` 中增加正常、边界和失败路径。
2. 在章节 CMake 中创建 target、调用 `cpp_llm_prepare_test()` 并注册 CTest。
3. 使用 `cpp_llm_set_test_contract()` 标记 owner、level 和 active 状态。
4. 在 `chapter_test_contracts.json` 登记源码、target 和跨章依赖。
5. 先运行章节 `run.sh`，再运行资产检查和全局回归。

| 证据层级 | 适用范围 |
| --- | --- |
| `unit` | 单个函数、算法或局部状态 |
| `component` | 同一章多个对象协作 |
| `contract` | 接口、不变量和错误行为 |
| `integration` | 两章或多个模块的真实交接 |
| `real_model` | 需要本地模型文件的权重、logits 或词元证据 |
| `e2e` | 从入口到最终输出的完整路径 |

## 验证入口

```bash
npm run test:check-assets
npm run test:check-contracts
npm run test:fault-injection
npm run test:regression
npm run test:release-contracts
```

日常修改先运行所属章节入口；默认回归不下载模型、不访问网络、不要求 GPU。真实 GGUF、CUDA、Socket 和性能实验按 [`USAGE.md`](../../USAGE.md) 的专项入口执行，提交要求见 [`CONTRIBUTING.md`](../../CONTRIBUTING.md)。

CPU 局部质量检查指定模块目录与 CTest 筛选表达式，例如：

```bash
npm run test:cpp-quality -- code/chapter04_attention \
  '^(chapter04_attention_test|chapter02_tensor_attention_integration_test)$'
```

该脚本分别执行严格警告构建和 UBSan 测试；环境支持时可设置 `CPP_LLM_ENABLE_ASAN=1`，同时检查地址错误。

`test:fault-injection` 对公共注入器、Chapter08 缓存事务和 Chapter10 终态释放执行严格警告与 UBSan。需要同时检查地址错误时设置 `CPP_LLM_ENABLE_ASAN=1`；该专项门禁会重复构建三个最小测试范围，适合修改失败恢复或所有权代码后运行。
