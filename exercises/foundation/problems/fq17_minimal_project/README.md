# FQ17：最小引擎工程

补两处工程连接：`CMakeLists.txt` 中让 `engine_demo`、`engine_test` 链接 `foundation_engine`；`src/engine.cpp` 中补全 `EngineStep::run()`，返回工作区中暂存的输入值加1。

`Workspace` 的独占存储、移动与边界检查已提供。长度0抛 `std::invalid_argument`，越界访问抛 `std::out_of_range`；输入 `INT_MAX` 时的溢出保护也已提供。阅读头文件声明、源文件定义和库的公开包含路径，观察它们如何连接两个程序。

```bash
bash exercises/foundation/solve.sh fq17
```

按输出路径打开答案工程，补完 TODO 后重复同一命令。演示程序输出 `result: 42`；独立用例检查其他输入、连续调用、移动、边界和失败恢复。

## 选做：可替换后端

1. 定义 `Backend` 接口，提供 `virtual ~Backend() = default` 和 `virtual int run(int input) = 0`。
2. 用 `CpuBackend` 实现输入加1。
3. 用 `make_backend("cpu")` 返回 `std::unique_ptr<Backend>`，未知名称抛出异常。
4. 让 `EngineStep` 通过构造函数接收后端。
5. 注入返回固定值的测试后端，验证引擎依赖接口。

选做在答案副本中进行，默认验收保持当前接口。对应 [F09 最小项目](/foundation/09_minimal_cpp_cuda_project)。
