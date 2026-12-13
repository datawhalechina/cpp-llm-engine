import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { defineConfig } from 'vitepress'
import { foundationSidebar } from './foundation-sidebar.mjs'
import {
  legacyAnchorRedirects,
  legacyPageRedirects,
  renderAnchorRedirectScript,
  renderRedirectPage,
} from './redirects.mjs'
import { siteBase } from './site.mjs'

export default defineConfig({
  base: siteBase,
  title: '从零构建 C++ LLM 推理引擎',
  description: '从 GGUF、Tensor、Decoder 到 KV Cache、调度与推理服务',
  lang: 'zh-CN',
  cleanUrls: false,
  srcExclude: ['maintenance/**/*.md'],
  lastUpdated: true,
  markdown: {
    config(md) {
      md.renderer.rules.table_open = (tokens, index, options, env, renderer) => {
        tokens[index].attrSet('tabindex', '0')
        tokens[index].attrSet('aria-label', env.relativePath?.startsWith('en/')
          ? 'Table, scroll horizontally'
          : '表格，可横向滚动')
        return renderer.renderToken(tokens, index, options)
      }
    },
  },
  transformHead({ pageData }) {
    const from = pageData.relativePath.replace(/\.md$/, '.html')
    if (legacyPageRedirects[from] || !legacyAnchorRedirects[from]) return []
    return [['script', { 'data-legacy-anchor-redirect': from }, renderAnchorRedirectScript(from, siteBase)]]
  },
  async buildEnd(siteConfig) {
    for (const from of Object.keys(legacyPageRedirects)) {
      const output = join(siteConfig.outDir, from)
      await mkdir(dirname(output), { recursive: true })
      await writeFile(output, renderRedirectPage(from, siteBase))
    }
  },
  vite: {
    publicDir: '.vitepress/public',
    resolve: {
      preserveSymlinks: true,
    },
  },
  locales: {
    root: {
      lang: 'zh-CN',
      label: '中文',
      title: '从零构建 C++ LLM 推理引擎',
      description: '从 GGUF、Tensor、Decoder 到 KV Cache、调度与推理服务',
      themeConfig: {
        outline: { label: '本页目录' },
        docFooter: { prev: '上一页', next: '下一页' },
        sidebarMenuLabel: '章节菜单',
        returnToTopLabel: '返回顶部',
        langMenuLabel: '切换语言',
        darkModeSwitchLabel: '外观',
        skipToContentLabel: '跳到正文',
      },
    },
    en: {
      lang: 'en-US',
      label: 'English',
      title: 'C++ LLM Inference Engine Tutorial',
      description: 'Build an LLM inference engine from scratch',
      themeConfig: {
        siteTitle: 'C++ LLM Engine',
        nav: [
          { text: 'Home', link: '/en/' },
          { text: 'Start Learning', link: '/en/chapter00_quickstart/intro' },
          { text: 'Reading Guide', link: '/en/guide' },
          {
            text: 'Resources',
            items: [
              { text: 'Foundation', link: '/en/foundation/intro' },
              { text: 'Learning Plans', link: '/en/guides/README' },
              { text: 'Reference', link: '/en/reference/README' },
            ],
          },
        ],
        sidebar: createEnglishSidebar(),
      },
    },
  },
  themeConfig: {
    // Untranslated pages have no matching route; switch to the chosen homepage.
    i18nRouting: false,
    socialLinks: [
      {
        icon: 'github',
        link: 'https://github.com/datawhalechina/cpp-llm-engine',
        ariaLabel: 'GitHub: cpp-llm-engine',
      },
    ],
    sidebar: createSidebar(),
    nav: [
      { text: '首页', link: '/' },
      { text: '开始学习', link: '/chapter00_quickstart/README' },
      {
        text: '学习路线',
        items: [
          { text: 'CPU 学习计划', link: '/guides/cpu_learning_plan' },
          { text: 'CUDA 学习计划', link: '/guides/gpu_learning_plan' },
          { text: '多模态学习计划', link: '/guides/multimodal_learning_plan' },
          { text: 'Foundation 基础准备', link: '/foundation/intro' },
          { text: 'Foundation 题库', link: '/exercises/foundation/README' },
          { text: '全部学习指南', link: '/guides/README' },
        ],
      },
      {
        text: '查阅资料',
        items: [
          { text: '使用说明', link: 'https://github.com/datawhalechina/cpp-llm-engine/blob/main/USAGE.md' },
          { text: '设计参考', link: '/reference/README' },
          { text: '代码索引', link: '/code/README' },
        ],
      },
      { text: '英文入口', link: '/en/' },
    ],
  },
})

type SidebarItem = {
  text: string
  link?: string
  collapsed?: boolean
  items?: SidebarItem[]
}

function numberedText(index: string | number, text: string) {
  return `${index} ${text}`
}

function chapterGroup(chapterCode: string, text: string, base: string, pages: Array<{ text: string; file: string; section?: boolean }>) {
  return {
    text,
    collapsed: true,
    items: [
      { text: numberedText(`${chapterCode}.0`, '本章导读'), link: `${base}/README` },
      ...pages.map((page) => {
        const pageNumber = page.file.match(/^(\d+)_/)?.[1]
        return {
          text: page.section || !pageNumber
            ? page.text
            : numberedText(`${chapterCode}.${Number.parseInt(pageNumber, 10)}`, page.text),
          link: `${base}/${page.file.replace(/\.md$/, '')}`,
        }
      }),
    ],
  }
}

function createEnglishSidebar() {
  return {
    '/en/': [
      {
        text: 'Start Here',
        collapsed: false,
        items: [
          { text: 'Home', link: '/en/' },
          { text: 'Reading Guide', link: '/en/guide' },
          { text: 'Learning Guides', link: '/en/guides/README' },
          { text: 'Design References', link: '/en/reference/README' },
        ],
      },
      {
        text: 'Foundation',
        collapsed: true,
        items: [
          { text: 'Overview', link: '/en/foundation/intro' },
          { text: 'F01 C++ Basics', link: '/en/foundation/01_cxx_basics' },
          { text: 'F02 CMake and Build Basics', link: '/en/foundation/02_cmake_build_basics' },
          { text: 'F03 CUDA Environment', link: '/en/foundation/03_cuda_environment_basics' },
          { text: 'F04 Debugging and Testing', link: '/en/foundation/04_debugging_testing_basics' },
          { text: 'F05 OOP and Design', link: '/en/foundation/05_oop_and_design_basics' },
          { text: 'F06 Data Structures and Algorithms', link: '/en/foundation/06_data_structure_algorithm_basics' },
          { text: 'F07 CUDA Libraries', link: '/en/foundation/07_cuda_common_libraries' },
          { text: 'F08 PyTorch to C++', link: '/en/foundation/08_pytorch_to_cpp_bridge' },
          { text: 'F09 Minimal C++/CUDA Project', link: '/en/foundation/09_minimal_cpp_cuda_project' },
        ],
      },
      {
        text: 'Chapters',
        collapsed: false,
        items: [
          { text: '00 Real Inference Baseline', link: '/en/chapter00_quickstart/intro' },
          { text: '00.1 Environment and Build', link: '/en/chapter00_quickstart/01_environment_and_build' },
          { text: '00.2 Model Preparation', link: '/en/chapter00_quickstart/02_model_preparation' },
          { text: '00.3 First Inference and Troubleshooting', link: '/en/chapter00_quickstart/03_first_inference' },
          { text: '01 Model Loading and Tokenization', link: '/en/chapter01_tensor_loader/intro' },
          { text: '02 Tensor Views and Shared Storage', link: '/en/chapter02_tensor_ops/intro' },
          { text: '03 MatMul and Compute Backends', link: '/en/chapter03_matmul/intro' },
          { text: '04 Decoder Blocks and Attention', link: '/en/chapter04_attention/intro' },
          { text: '05 Weight Quantization', link: '/en/chapter05_quantization/intro' },
          { text: '06 Single-Request Generation', link: '/en/chapter06_generation/intro' },
        ],
      },
      {
        text: 'Continue in Chinese',
        collapsed: true,
        items: [
          { text: '07 K/V Cache (Chinese)', link: '/chapter07_kv_cache/README' },
          { text: '08 Scheduling (Chinese)', link: '/chapter08_scheduling/README' },
          { text: '09 Performance (Chinese)', link: '/chapter09_performance/README' },
          { text: '10 Serving (Chinese)', link: '/chapter10_serving/README' },
        ],
      },
    ],
  }
}

function createSidebar() {
  return {
    '/': [
      {
        text: '开始这里',
        collapsed: false,
        items: [
          { text: '教程首页', link: '/' },
          { text: '使用说明', link: 'https://github.com/datawhalechina/cpp-llm-engine/blob/main/USAGE.md' },
          { text: 'CPU 六任务学习计划', link: '/guides/cpu_learning_plan' },
          { text: 'GPU 六任务学习计划', link: '/guides/gpu_learning_plan' },
          { text: '多模态六任务学习计划', link: '/guides/multimodal_learning_plan' },
          chapterGroup('00', '第 00 章 起跑线', '/chapter00_quickstart', [
            { text: '环境与构建', file: '01_environment_and_build.md' },
            { text: '模型准备', file: '02_model_preparation.md' },
            { text: '首次推理与排错', file: '03_first_inference.md' },
          ]),
        ],
      },
      foundationSidebar,
      {
        text: '引擎主线',
        collapsed: false,
        items: [
          chapterGroup('01', '第 01 章 模型权重与 Tensor 对象', '/chapter01_tensor_loader', [
            { text: 'Tensor 对象', file: '01_tensor_object.md' },
            { text: '选读：教学权重格式', file: '02_teaching_weight_format.md' },
            { text: '教学文件的加载与校验', file: '03_model_loader_validation.md' },
            { text: '输入要求与 Tokenizer', file: '04_input_contract_and_tokenizer.md' },
            { text: '模型元数据与 GGUF', file: '05_model_metadata_and_gguf.md' },
            { text: '进阶：Loader 框架对照', file: '06_framework_loader_comparison.md' },
          ]),
          chapterGroup('02', '第 02 章 Tensor 视图与共享存储', '/chapter02_tensor_ops', [
            { text: '共享存储', file: '01_shared_ptr_memory.md' },
            { text: 'reshape', file: '02_reshape.md' },
            { text: '切片与偏移', file: '03_slice.md' },
            { text: '执行布局与内存复用', file: '04_memory_layout_and_reuse.md' },
            { text: '张量视图测试', file: '05_unit_tests.md' },
            { text: 'Tensor 与 View 框架对照', file: '06_framework_tensor_comparison.md' },
          ]),
          chapterGroup('03', '第 03 章 MatMul 与计算后端', '/chapter03_matmul', [
            { text: '算子、后端与内核', file: '01_operator_base.md' },
            { text: '形状、布局与写回', file: '02_matmul_design.md' },
            { text: 'CPU 实现与验证', file: '03_cpu_reference.md' },
            { text: 'GEMV、GEMM 与推理负载', file: '04_gemv_gemm.md' },
            { text: '选读：cuBLAS 实现', file: '05_cublas_implement.md' },
            { text: '算子融合', file: '06_operator_fusion.md' },
            { text: '成熟框架算子分层', file: '07_runtime_backend_bridge.md' },
          ]),
          chapterGroup('04', '第 04 章 Decoder 结构与 Attention', '/chapter04_attention', [
            { text: '多头注意力', file: '01_multihead_attention.md' },
            { text: 'LayerNorm 和激活', file: '02_layernorm_and_activation.md' },
            { text: '前馈网络', file: '03_feedforward.md' },
            { text: 'DecoderLayer', file: '04_decoder_layer.md' },
            { text: '真实模型接入', file: '05_real_model_integration.md' },
            { text: '分块注意力与 FlashAttention', file: '06_tiled_attention.md' },
            { text: 'MLA 与权重吸收', file: '07_mla_and_weight_absorption.md' },
            { text: '解码器框架对照', file: '08_framework_comparison.md' },
          ]),
          chapterGroup('05', '第 05 章 量化', '/chapter05_quantization', [
            { text: '量化基础', file: '01_quantization_basics.md' },
            { text: '表达量化数据', file: '02_extend_tensor.md' },
            { text: '接收量化权重', file: '03_load_quantized_weights.md' },
            { text: '反量化算子', file: '04_dequantize_op.md' },
            { text: '量化线性层', file: '05_linear_with_quant.md' },
            { text: '精度验证', file: '06_accuracy_validation.md' },
            { text: '量化成熟框架对照', file: '07_tensorrt_gemma_vllm_comparison.md' },
            { text: '量化在生成运行时中的位置', file: '08_quantization_in_serving_runtime.md' },
          ]),
          chapterGroup('06', '第 06 章 生成运行时', '/chapter06_generation', [
            { text: '请求状态与模型调用', file: '01_request_contract.md' },
            { text: '预填充与逐词元解码', file: '02_prefill_decode.md' },
            { text: '单请求生成循环', file: '03_single_request_loop.md' },
            { text: '请求生命周期', file: '04_request_lifecycle.md' },
            { text: '采样与停止', file: '05_sampling_stop.md' },
            { text: '单请求 K/V 语义', file: '06_single_request_kv_semantics.md' },
            { text: '流式输出与错误', file: '07_streaming_errors.md' },
            { text: '真实模型生成', file: '08_real_tinyllama_generation.md' },
            { text: '框架对照', file: '09_framework_comparison.md' },
          ]),
        ],
      },
      {
        text: '验证与优化',
        collapsed: false,
        items: [
          chapterGroup('07', '第 07 章 K/V 缓存与内存管理', '/chapter07_kv_cache', [
            { text: 'K/V 形状与连续缓存', file: '01_kv_baseline.md' },
            { text: '块表与物理内存', file: '02_block_mapping.md' },
            { text: '分页 K/V 事务', file: '03_paged_transaction.md' },
            { text: '分页 Attention', file: '04_paged_attention.md' },
            { text: '真实模型迁移', file: '05_real_model_migration.md' },
            { text: '生产扩展', file: '06_production_extensions.md' },
          ]),
          chapterGroup('08', '第 08 章 调度与批处理', '/chapter08_scheduling', [
            { text: '调度基线', file: '01_scheduler_baseline.md' },
            { text: '单步计划与连续批处理', file: '02_step_batching.md' },
            { text: '长输入、优先级与公平性', file: '03_chunked_priority.md' },
            { text: '真实批量执行', file: '04_tensor_batch.md' },
            { text: '重叠计划校验', file: '05_overlap_scheduling.md' },
            { text: '框架对照', file: '06_framework_comparison.md' },
          ]),
          chapterGroup('09', '第 09 章 性能证据与优化', '/chapter09_performance', [
            { text: '正确性与负载', file: '01_correctness_workload.md' },
            { text: '实验入口', file: '02_benchmark_setup.md' },
            { text: '指标与统计', file: '03_metrics.md' },
            { text: '性能剖析工具', file: '04_profiling_tools.md' },
            { text: '热点归因', file: '05_hotspot_attribution.md' },
            { text: '流水线优化', file: '06_pipeline_optimization.md' },
            { text: 'A/B 与决策', file: '07_ab_decision.md' },
            { text: '框架对照', file: '08_framework_comparison.md' },
          ]),
          chapterGroup('10', '第 10 章 推理服务', '/chapter10_serving', [
            { text: '服务核心与准入', file: '01_service_core.md' },
            { text: '终态释放', file: '02_terminal_release.md' },
            { text: '输入准备与完整响应', file: '03_transport_completion.md' },
            { text: 'SSE 与断连', file: '04_sse_disconnect.md' },
            { text: '并发与组批', file: '05_concurrency_batching.md' },
            { text: '可观测性', file: '06_observability.md' },
            { text: '真实模型验证', file: '07_real_model_validation.md' },
            { text: '框架对照', file: '08_framework_comparison.md' },
          ]),
        ],
      },
      {
        text: '多模态扩展',
        collapsed: true,
        items: [
          { text: '扩展导读', link: '/extensions/multimodal/intro' },
          { text: '图片预算与动态切图', link: '/extensions/multimodal/01_image_preprocessing' },
          { text: 'mmproj 与视觉编码器', link: '/extensions/multimodal/02_vision_encoder' },
          { text: '投影层与运行时交接', link: '/extensions/multimodal/03_runtime_handoff' },
          { text: 'Python 与生产框架对照', link: '/extensions/multimodal/04_framework_comparison' },
        ],
      },
      {
        text: '查阅与扩展',
        collapsed: true,
        items: [
          { text: '学习与复现指南', link: '/guides/README' },
          { text: 'CUDA 安装与配置', link: '/guides/setup_cuda' },
          { text: '参考资料总入口', link: '/reference/README' },
          { text: '实验与验证资产', link: '/reference/experiment_assets' },
          { text: '系统与执行架构', link: '/reference/architecture' },
          { text: '模型基线与扩展顺序', link: '/reference/model_support' },
          { text: '公式索引', link: '/reference/formulas' },
          { text: '术语表', link: '/reference/glossary' },
          { text: '继续学习', link: '/reference/ecosystem/README#完成主线后怎样继续' },
          { text: '生态对照', link: '/reference/ecosystem/README' },
        ],
      },
    ],
    '/code/': [
      {
        text: '代码索引',
        collapsed: false,
        items: [
          { text: '总览', link: '/code/README' },
        ],
      },
    ],
  }
}
