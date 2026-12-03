# F01 C++ 基础

本节集中讲主线反复使用的对象语义：所有权、生命周期、移动、智能指针和模板。读完后应能说明 `Tensor`、`Workspace` 和 `Request` 的资源关系，并区分普通类、类模板和成员函数模板。

## 所有权、生命周期与容器

![对象、所有权与模板的局部关系](../assets/diagrams/foundation-ownership-templates.svg)

| 读完后 | 在主线中的用途 |
| --- | --- |
| 能区分拥有资源和借用资源 | `Tensor` storage、workspace 和 view |
| 能解释构造、析构、移动的结果 | 避免 buffer 重复释放和隐式复制 |
| 能按访问方式选择容器 | 参数表、连续数据和请求队列 |

## 阅读常见写法

| 写法 | 怎样理解 | 阅读时检查什么 |
| --- | --- | --- |
| `T value`、`T&`、`const T&`、`T*` | 值对象、可修改借用、只读借用、可能为空的借用 | 是否复制，借用期间所有者是否存活 |
| `auto value = source` 与 `auto& value = source` | 推导类型与绑定引用是两件事 | 前者可能复制，后者引用已有对象 |
| `const` 成员函数 | 通过该对象接口读取状态 | 所指外部对象及共享数据仍需各自的同步规则 |
| `enum class` | 有作用域的枚举类型 | 状态和路径用命名值表达，避免无含义的整数 |
| `using TokenId = int` | 为已有类型起名称 | 别名本身不产生新的独立类型 |
| 构造函数后的 `: member_(value)` | 在构造主体之前初始化成员 | 参数是否按值接收、引用借用或移动交接 |
| `explicit` | 限制构造函数被用于隐式类型转换 | 调用处是否明确表达对象创建 |
| `=delete`、`=default` | 禁止操作、请求编译器生成操作 | 资源对象通常禁止复制，按需要支持移动 |
| `std::move(value)` | 把表达式转为可供移动的形式 | 真正转移由接收类型的移动操作完成；之后按该类型约定使用源对象 |
| `noexcept` | 声明函数不向外抛出异常 | 移动和清理操作的异常约定；异常逃出时程序会终止 |

对象通常在离开作用域时析构；返回的借用若指向局部对象，就会在调用者使用前失效。智能指针与视图也是对象，阅读时仍要分别判断“句柄的生命周期”和“底层数据的生命周期”。

## 核心语义

| 语义 | 默认做法 | 推理引擎中的例子 |
| --- | --- | --- |
| 单一所有权 | RAII、`std::unique_ptr` | buffer、workspace |
| 借用数据 | 引用、指针或 view，不释放底层 storage | Tensor slice |
| 大对象转移 | 删除复制，支持移动 | 返回 Tensor、交接 request |
| 连续数值数据 | `std::vector` 或专用 buffer | Tensor payload |
| 名称到对象 | `std::unordered_map<std::string, T>` | 权重和 metadata 查找 |

## 最小示例

```cpp
class Buffer {
 public:
  explicit Buffer(std::size_t n) : data_(std::make_unique<float[]>(n)), size_(n) {}
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&&) noexcept = default;

 private:
  std::unique_ptr<float[]> data_;
  std::size_t size_;
};
```

复制被禁止，移动表示所有权转移；析构自动释放。裸指针 view 借用这块数据，使用期间 Buffer 必须仍然存活；共享存储的 Tensor view 则使用下面的 `shared_ptr` 延长存储生命周期。

## 智能指针怎样表达所有权

智能指针是管理对象生命周期的标准库类模板。它把释放动作放在析构中，让所有权跟随 C++ 对象转移或共享。

| 写法 | 表达什么 | 本教程中的用途 |
| --- | --- | --- |
| `std::unique_ptr<T>` | 一个对象独占所指资源，转移用 `std::move` | 请求 Context、执行器和内部实现对象 |
| `std::unique_ptr<T[]>` | 独占数组，析构时释放整个数组 | FQ01 的 Buffer、FQ12 的工作区 |
| `std::shared_ptr<T>` | 多个所有者共享资源，最后一个所有者销毁时释放 | Chapter01–02 的 Tensor storage 与共享视图 |
| `T*`、`T&` | 借用对象，不负责释放 | 给算子传入已有 Context 或张量 |

FQ08 的根张量和切片各持有同一块 storage 的 `shared_ptr`。销毁根张量后，切片仍可使用这块内存；复制的是共享句柄，而非全部数值。`shared_ptr` 管理生命周期，不自动保护所指数据的并发读写，互斥与同步继续在 [F10](./10_concurrency_basics.md) 学习。

普通对象优先用 `std::make_unique<T>`、`std::make_shared<T>` 创建，独占数组用 `std::make_unique<T[]>`；C++17 共享数组的创建方式见 FQ08。`ptr.get()` 只借出指针；把同一裸指针分别交给两个独立智能指针管理会造成重复释放。存在循环所有权时再学习 `std::weak_ptr`：它观察共享对象，访问前用 `lock()` 临时取得共享所有权。

先做 [FQ01 移动缓冲区](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq01_move_buffer/README.md)，再做 [FQ08 Mini Tensor](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq08_mini_tensor/README.md)。两题分别验证独占资源转移与共享视图生命周期。

## 类模板与函数模板

类模板把同一对象结构用于不同类型；`std::vector<float>`、`std::vector<int>` 是同一个类模板的不同实例。下面是一个最小示例：

```cpp
template <typename T>
class ValueBox {
 public:
  explicit ValueBox(T value) : value_(value) {}
  const T& get() const { return value_; }

 private:
  T value_;
};

ValueBox<float> weight(1.5F);
ValueBox<int> token(7);
```

`ValueBox` 是类模板，`ValueBox<float>` 是一个具体类型；这是语法示例，主线业务对象不需要全部改成模板。

| 代码写法 | 属于哪种机制 | 在仓库中怎样阅读 |
| --- | --- | --- |
| `std::shared_ptr<Storage>` | 标准库类模板实例 | 指针管理 `Storage` 的生命周期 |
| `Tensor::from_vector<float>(...)` | 普通类的成员函数模板 | Chapter01 的 `Tensor` 仍是普通类，只有构造入口按元素类型实例化 |
| `template <typename T> ...` | 类型参数模板 | 用 `T` 表示编译时确定的元素或参数类型 |
| `template <WeightFormat Format, std::size_t BatchTile>` | 非类型参数模板 | CUDA 量化内核按格式和行分块编译出具体版本 |
| `Backend` 的虚函数接口 | 运行时多态 | 通过接口调用已经创建的 CPU/CUDA 实现 |

模板在编译时生成具体代码；命令行的 `--language-gemv` 则在运行时选择已经编译好的内核版本。模板与工厂可以共同使用：前者生成实现，后者选择和创建对象。继续学习对象替换与工厂时阅读 [F05](./05_oop_and_design_basics.md)。

## 从语法找到工程代码

统一的[语法与工程知识地图](./knowledge_map.md)按“写法 → 原理 → 练习或验证 → 源码”组织入口。阅读 Tensor 时先看本节的所有权与模板；遇到接口替换进入 F05，遇到并发捕获与同步进入 F10。自定义类模板可在 FQ08 选做层练习，默认验收仍保留 Float32 版本。

## 编译期检查与运行期选择

`constexpr` 常量可用于编译期数值配置；`if constexpr` 根据编译期条件保留适合当前类型的分支。Chapter01 的 `deduce_dtype<T>()` 使用 `std::is_same_v<T, float>` 等类型特征，把 C++ 元素类型映射到 Tensor 的数据类型。`static_assert` 在编译期间检查条件，例如量化块的 `sizeof` 是否符合文件格式。

`std::variant` 保存若干候选类型中的一个值。GGUF 元数据可能是字符串、整数或浮点数，因此解析后要先检查当前类型，再读取值；`std::get_if<T>(&value)` 返回匹配值的指针，不匹配时返回空指针。它解决的是运行期数据类型选择，与生成多份计算实现的模板参数不同。

## 数值与字节访问

`std::size_t` 常用于元素数和字节数，属于无符号整数。加法和乘法前先检查范围，例如确认 `count <= max / element_bytes` 再计算总字节数；无符号溢出会回绕，不能靠结果“大于零”判断安全。

| 写法 | 用途 | 需要满足的条件 |
| --- | --- | --- |
| `static_cast<T>(value)` | 显式数值或已知关系的类型转换 | 转换范围和精度满足预期 |
| `reinterpret_cast<T*>(pointer)` | 把地址按另一种指针类型表达 | 对齐、对象生命周期和合法访问规则仍需由调用者保证 |
| `sizeof(T)`、`std::byte` | 表达对象大小和原始字节 | 文件布局与内存布局分别验证 |
| 移位、掩码、按位或 | 从 packed 量化载荷提取数值 | 固定整数宽度、位数与符号解释 |

Chapter05 在这些操作之上解释具体量化格式；基础页先帮助你区分“转换类型”“读取字节”和“验证布局”三件事。

## 验证与练习

验证时回答三个问题：资源由谁释放？移动后源对象是什么状态？返回大对象是否需要手写 `new/delete`？

对应练习见 [Foundation 正文与练习映射](./exercise_map.md)：`FQ01` 验证所有权，`FQ17` 验证完整最小工程。
