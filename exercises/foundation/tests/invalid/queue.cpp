#include <cstddef>
#include <deque>
#include <stdexcept>

class TokenQueue {
 public:
  void push(int token) { tokens_.push_back(token); }
  int pop() {
    if (tokens_.empty()) throw std::out_of_range("empty");
    const int token = tokens_.back();
    tokens_.pop_back();
    return token;
  }
  std::size_t size() const { return tokens_.size(); }

 private:
  std::deque<int> tokens_;
};
