// 测试支持自检：Release 构建中 NDEBUG 必须被公共 CMake 配置撤销。
// 职责：验证命名用例、检查计数和非零失败返回值所依赖的基础入口。
// 验证入口：以 Release 模式构建 code/testing 并运行 CTest。
#include "cpp_llm_engine/testing/test.h"
#include "cpp_llm_engine/testing/fault_injector.h"
#include "cpp_llm_engine/testing/logits_comparison.h"

#include <limits>
#include <stdexcept>

#ifdef NDEBUG
#error "cpp_llm_prepare_test must keep assertions enabled in Release builds"
#endif

int main() {
    cpp_llm_engine::testing::TestSuite suite("testing_self_test");
    suite.run("logits metrics do not conflate numerical and ranking agreement", [&] {
        using cpp_llm_engine::testing::compare_logits;
        const std::vector<float> reference{2.0F, 1.99999F, 1.0F, 0.5F, 0.1F};
        const auto exact = compare_logits(reference, reference);
        CPP_LLM_CHECK(suite, exact.valid && exact.passed);
        CPP_LLM_CHECK_EQ(suite, exact.max_abs_error, 0.0);
        const auto flipped = compare_logits({1.99998F, 2.0F, 1.0F, 0.5F, 0.1F}, reference);
        CPP_LLM_CHECK(suite, flipped.passed);
        CPP_LLM_CHECK(suite, flipped.actual_top.front().first != flipped.reference_top.front().first);
        CPP_LLM_CHECK_EQ(suite, flipped.top_overlap, 5U);
        const auto wrong = compare_logits({-2.0F, 3.0F, 1.0F, 0.5F, 0.1F}, reference);
        CPP_LLM_CHECK(suite, wrong.valid && !wrong.passed);
        // 整体指标可以掩盖局部排名错误，测试锁定这一事实而非豁免序列。
        std::vector<float> dense_reference(10000, 1.0F);
        dense_reference[0] = 2.0F;
        dense_reference[1] = 1.5F;
        auto dense_actual = dense_reference;
        std::swap(dense_actual[0], dense_actual[1]);
        const auto local_error = compare_logits(dense_actual, dense_reference);
        CPP_LLM_CHECK(suite, local_error.passed);
        CPP_LLM_CHECK(suite, local_error.actual_top.front().first != local_error.reference_top.front().first);
    });
    suite.run("invalid logits are rejected before ranking", [&] {
        using cpp_llm_engine::testing::compare_logits;
        CPP_LLM_CHECK(suite, !compare_logits({}, {}).valid);
        CPP_LLM_CHECK(suite, !compare_logits({1.0F}, {1.0F, 2.0F}).valid);
        CPP_LLM_CHECK(suite, !compare_logits({0.0F}, {0.0F}).valid);
        for (float value : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity()}) {
            CPP_LLM_CHECK(suite, !compare_logits({value}, {1.0F}).valid);
            CPP_LLM_CHECK(suite, !compare_logits({1.0F}, {value}).valid);
        }
        const auto tie = cpp_llm_engine::testing::rank_logits({1.0F, 1.0F});
        CPP_LLM_CHECK_EQ(suite, tie.front().first, 0U);
    });
    suite.run("release checks and equality diagnostics remain active", [&] {
        CPP_LLM_REQUIRE(suite, true);
        CPP_LLM_CHECK_EQ(suite, 2 + 2, 4);
    });
    suite.run("expected exception is recognized", [&] {
        CPP_LLM_CHECK_THROWS(
            suite,
            std::runtime_error,
            throw std::runtime_error("expected"));
    });
    suite.run("one-shot fault fails only at the selected call", [&] {
        cpp_llm_engine::testing::FaultInjector faults;
        faults.arm("executor.prefill", 2);
        CPP_LLM_CHECK(suite, faults.armed("executor.prefill"));
        CPP_LLM_CHECK(suite, !faults.hit("executor.prefill"));
        CPP_LLM_CHECK(suite, faults.hit("executor.prefill"));
        CPP_LLM_CHECK(suite, !faults.hit("executor.prefill"));
        CPP_LLM_CHECK_EQ(suite, faults.calls("executor.prefill"), 3U);
        CPP_LLM_CHECK_EQ(suite, faults.failures("executor.prefill"), 1U);
    });
    suite.run("persistent fault fails from the selected call", [&] {
        cpp_llm_engine::testing::FaultInjector faults;
        faults.arm(
            "transport.write",
            2,
            cpp_llm_engine::testing::FaultMode::persistent);
        CPP_LLM_CHECK(suite, !faults.hit("transport.write"));
        CPP_LLM_CHECK(suite, faults.hit("transport.write"));
        CPP_LLM_CHECK(suite, faults.hit("transport.write"));
        CPP_LLM_CHECK_EQ(suite, faults.failures("transport.write"), 2U);
        faults.clear();
        CPP_LLM_CHECK(suite, !faults.armed("transport.write"));
    });
    suite.run("invalid fault configuration is rejected", [&] {
        cpp_llm_engine::testing::FaultInjector faults;
        CPP_LLM_CHECK_THROWS(suite, std::invalid_argument, faults.arm(""));
        CPP_LLM_CHECK_THROWS(
            suite, std::invalid_argument, faults.arm("executor.decode", 0));
    });
    return suite.finish();
}
