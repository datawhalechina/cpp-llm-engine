# F05 面向对象与设计基础

推理引擎的类设计应直接表达对象的职责、状态和资源关系。类越大，越难单独测试；接口越宽，后续章节越容易互相依赖。

## 状态、资源与最小接口

| 设计问题 | 建议 | 主线对象 |
| --- | --- | --- |
| 谁拥有数据 | 在类型中明确所有者 | `Tensor`、`Workspace` |
| 谁改变状态 | 让动作集中在状态拥有者 | `Request`、`Scheduler` |
| 接口暴露多少 | 只暴露下一步需要的能力 | `Operator`、`Backend` |
| 如何组合功能 | 优先组合小对象 | `DecoderLayer`、生成运行时 |
| 何时继承 | 只有替换关系稳定时使用 | 后端接口 |

## 对象职责

| 对象 | 持有 | 提供 | 交给其他对象的工作 |
| --- | --- | --- | --- |
| `Tensor` | 存储、形状、数据类型 | 索引和视图 | 请求调度由调度器处理 |
| `Operator` | 算子参数 | `run` 或 `forward` | 生成状态由运行时管理 |
| `Request` | 输入、状态、输出 | 状态迁移 | GPU 缓冲区由后端管理 |
| `Scheduler` | 请求队列和预算 | 选择下一步 | 矩阵乘法由算子后端实现 |

## 接口、后端与工厂

![对象组合、接口替换与工厂](../assets/diagrams/foundation-object-interfaces.svg)

教程使用三个角色隔离“调用什么”和“怎样实现”：

| 角色 | 负责 | 示例 |
| --- | --- | --- |
| 接口 | 定义调用者可依赖的最小操作 | `Backend::run(input)` |
| 后端 | 在 CPU、CUDA 或测试环境实现接口 | `CpuBackend`、`CudaBackend`、`FakeBackend` |
| 工厂 | 根据模型元数据和运行参数创建合适实现 | `make_backend(config)` |

工厂模式指“把对象选择和创建集中在一个入口”。算子执行由后端负责，请求状态由调用者持有。调用者依赖接口后，测试可以注入 `FakeBackend`，运行时则由工厂选择 CPU 或 CUDA 后端。存在多个稳定实现或创建过程需要共享资源时使用工厂；单一实现可以直接构造。

## 接口语法与内部实现

`virtual` 允许通过基类接口调用派生类实现，`override` 让编译器核对是否真正重写接口，`final` 表示类或虚函数不再继续被派生或重写。基类用于多态删除时需要虚析构，使派生对象的资源也能正确清理：

```cpp
class Backend {
 public:
  virtual ~Backend() = default;
  virtual int run(int input) const = 0;
};

class CpuBackend final : public Backend {
 public:
  int run(int input) const override { return input; }
};
```

这里的 `run` 只演示调用关系。真实模型接口还要约定形状、错误和资源状态，不能从“能够通过虚函数调用”推导出“不同实现可以安全互换”。FQ17 的选做层用同一组测试验证后端替换。

`dynamic_cast<Derived*>(base)` 在运行时检查多态对象能否转换为指定派生类型，指针转换不匹配时返回空指针。组批适配器据此确认执行器确实拥有所需的 CUDA Context；检查类型通过后，还要检查请求 ID、位置和缓存状态。它与按编译期类型转换的模板、以及不进行这种运行期检查的指针强制转换不同。

组合把依赖放进成员中；依赖注入则把依赖从构造参数或调用参数交给对象。测试可以传入小型假实现，真实入口传入模型执行器，调用者沿用同一个接口。

部分类通过 `struct Impl; std::unique_ptr<Impl> impl_;` 隐藏私有实现，这种写法称为 PImpl。头文件声明内部类型，`.cpp` 定义它；拥有该指针的类通常在 `.cpp` 中定义析构函数，让删除动作发生在 `Impl` 已完整定义的位置。源码中的 `Impl` 是普通类，`unique_ptr<Impl>` 才是标准库类模板实例。

## 最小示例

```cpp
class Linear {
 public:
  Linear(Tensor weights, Tensor bias)
      : weights_(std::move(weights)), bias_(std::move(bias)) {}

  Tensor run(const Tensor& input) const;

 private:
  Tensor weights_;
  Tensor bias_;
};
```

权重属于 `Linear`，输入是借用的视图；请求队列、模型文件和 CUDA 流由外层组件管理。

## 验证与练习

检查每个类：字段属于谁？状态由谁改变？接口能否单独测试？是否能用组合替代继承？对应练习见 [Foundation 正文与练习映射](./exercise_map.md)，完成 `FQ01`、`FQ08`，再用 `FQ17` 验证工程组合；FQ17 的选做层继续练习后端接口、工厂（Factory）和测试替身（Fake）。
