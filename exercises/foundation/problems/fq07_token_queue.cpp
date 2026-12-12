/*
FQ07：词元队列

补全 push(token) 和 pop()，按先入先出的顺序保存、取出整数词元。
pop() 返回并移除最早加入的词元；空队列抛 std::out_of_range。
重复值、0 和负数均为有效数据。底层 deque 与 size() 已提供。
示例：依次加入 11、12，两次 pop() 返回 11、12，队列长度变为0。
作答：bash exercises/foundation/solve.sh fq07
*/

#include <cstddef>
#include <deque>
#include <iostream>
#include <stdexcept>

class TokenQueue {
 public:
  void push(int token) {
    (void)token;
    // TODO: fq07-push
    throw std::logic_error("请完成 TokenQueue::push()");
  }
  int pop() {
    // TODO: fq07-pop
    throw std::logic_error("请完成 TokenQueue::pop()");
  }
  std::size_t size() const { return tokens_.size(); }

 private:
  std::deque<int> tokens_;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
    TokenQueue queue;
    queue.push(11);
    queue.push(12);
    if (queue.size() != 2 || queue.pop() != 11 || queue.pop() != 12 || queue.size() != 0) {
      std::cerr << "队列自测失败：检查先入先出顺序与移除操作。\n";
      return 1;
    }
    try { (void)queue.pop(); }
    catch (const std::out_of_range&) {
      std::cout << "先入先出与空队列基本自测通过。\n";
      return 0;
    }
    std::cerr << "队列自测失败：空队列应抛出 std::out_of_range。\n";
  } catch (const std::exception& error) {
    std::cerr << "队列自测失败：" << error.what() << '\n';
  }
  return 1;
}
#endif
