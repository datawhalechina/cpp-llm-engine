# F00 C++ 就绪自测

一个 C++ 程序通过函数组织计算，用类型描述数据。下面的短程序包含对象、容器、只读引用和循环。

## 最小程序

阅读下面的程序，尝试在不运行的情况下说出输出，并解释 `const&` 为什么没有复制 `values`：

```cpp
#include <iostream>
#include <string>
#include <vector>

struct Request {
  int id = 0;
  std::string prompt;
};

int sum(const std::vector<int>& values) {
  int result = 0;
  for (const int value : values) {
    result += value;
  }
  return result;
}

int main() {
  const Request request{7, "hello"};
  const std::vector<int> tokens{1, 2, 3};
  std::cout << request.id << ' ' << sum(tokens) << '\n';
}
```

输出是 `7 6`：`request.id` 为 7，`sum(tokens)` 把三个元素相加得到 6。

## 程序中的概念

| 写法 | 含义 |
| --- | --- |
| `struct Request` | 定义包含编号和文本的类型，`request` 是该类型的对象 |
| `std::vector<int>` | 按顺序保存整数，示例中持有三个词元编号 |
| `const std::vector<int>&` | 借用调用者的容器，通过此引用只读访问，省去整份复制 |
| `for (const int value : values)` | 依次取出元素，在局部变量 `result` 中累加 |
| `return result` | 将计算结果交给调用者 |
| 局部对象 | 函数或代码块结束时自动析构，释放容器持有的资源 |

`sum` 借用的 `tokens` 在整个调用期间都存活；函数返回整数结果，不把局部变量的地址交给调用者。值、引用和对象生命周期的区别，是后续理解张量视图与资源所有权的基础。
