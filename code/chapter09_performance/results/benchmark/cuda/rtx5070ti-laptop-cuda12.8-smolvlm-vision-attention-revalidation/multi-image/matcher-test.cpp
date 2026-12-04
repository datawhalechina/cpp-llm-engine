// 多模态验收辅助测试：检查视觉与 SSE 匹配器。
// 职责：拒绝图片错配、非有限数值及错误流式事件。
// 验证：独立编译并运行，九项正反例检查。
#include "smolvlm_http_validation.h"
#include <limits>
#include <iostream>

int main() {
    const float first[]{1.0F, 2.0F}, close[]{1.0001F, 2.0F}, second[]{3.0F, 4.0F};
    const float nan[]{std::numeric_limits<float>::quiet_NaN(), 2.0F};
    const float infinity[]{std::numeric_limits<float>::infinity(), 2.0F};
    if (!smolvlm_visual_matches(first, first, 2) ||
        !smolvlm_visual_matches(first, close, 2) ||
        smolvlm_visual_matches(first, second, 2) ||
        smolvlm_visual_matches(first, nan, 2) ||
        smolvlm_visual_matches(infinity, infinity, 2)) return 1;
    const std::string events = "data: {\"token\":1,\"step\":0}\n\ndata: {\"token\":2,\"step\":1}\n\n";
    if (!smolvlm_http_sse_matches(events, {1, 2}) ||
        smolvlm_http_sse_matches(events, {2, 1}) ||
        smolvlm_http_sse_matches(events + events, {1, 2}) ||
        smolvlm_http_sse_matches(events, {1, 3})) return 2;
    std::cout << "visual/SSE matcher: 9 positive and negative checks passed\n";
}
