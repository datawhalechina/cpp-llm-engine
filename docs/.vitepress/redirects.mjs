// Published routes are fixed here so future pages do not gain unused aliases.
const relocatedChapters = {
  "chapter06_generation": [
    "01_request_contract",
    "02_prefill_decode",
    "03_single_request_loop",
    "04_request_lifecycle",
    "05_sampling_stop",
    "06_single_request_kv_semantics",
    "07_streaming_errors",
    "08_real_tinyllama_generation",
    "09_framework_comparison"
  ],
  "chapter07_kv_cache": [
    "01_kv_baseline",
    "02_block_mapping",
    "03_paged_transaction",
    "04_paged_attention",
    "05_real_model_migration",
    "06_production_extensions"
  ],
  "chapter08_scheduling": [
    "01_scheduler_baseline",
    "02_step_batching",
    "03_chunked_priority",
    "04_tensor_batch",
    "05_overlap_scheduling",
    "06_framework_comparison"
  ],
  "chapter09_performance": [
    "01_correctness_workload",
    "02_benchmark_setup",
    "03_metrics",
    "04_profiling_tools",
    "05_hotspot_attribution",
    "06_pipeline_optimization",
    "07_ab_decision",
    "08_framework_comparison"
  ],
  "chapter10_serving": [
    "01_service_core",
    "02_terminal_release",
    "03_transport_completion",
    "04_sse_disconnect",
    "05_concurrency_batching",
    "06_observability",
    "07_real_model_validation",
    "08_framework_comparison"
  ]
}

const chapterRedirects = Object.fromEntries(
  Object.entries(relocatedChapters).flatMap(([chapter, pages]) => [
    [chapter + '/next/intro.html', chapter + '/README.html'],
    ...pages.map((page) => [chapter + '/next/' + page + '.html', chapter + '/' + page + '.html']),
  ]),
)

const englishSummaryChapters = [
  'chapter00_quickstart',
  'chapter01_tensor_loader',
  'chapter02_tensor_ops',
  'chapter03_matmul',
  'chapter04_attention',
  'chapter05_quantization',
  'chapter06_generation',
]

export const legacyPageRedirects = Object.freeze({
  'en/README.html': 'en/index.html',
  ...Object.fromEntries(englishSummaryChapters.map((chapter) => [
    `en/${chapter}/summary.html`, `en/${chapter}/intro.html`,
  ])),
  'chapter00_quickstart/intro.html': 'chapter00_quickstart/README.html',
  'chapter01_tensor_loader/intro.html': 'chapter01_tensor_loader/README.html',
  'chapter02_tensor_ops/intro.html': 'chapter02_tensor_ops/README.html',
  'chapter03_matmul/intro.html': 'chapter03_matmul/README.html',
  'chapter04_attention/intro.html': 'chapter04_attention/README.html',
  'chapter05_quantization/intro.html': 'chapter05_quantization/README.html',
  'chapter04_attention/05_load_first_layer.html': 'chapter04_attention/05_real_model_integration.html',
  'chapter04_attention/06_real_tinyllama_decoder.html': 'chapter04_attention/05_real_model_integration.html#从首层到完整模型',
  'chapter04_attention/07_framework_comparison.html': 'chapter04_attention/08_framework_comparison.html',
  'chapter00_quickstart/01_environment_setup.html': 'chapter00_quickstart/01_environment_and_build.html',
  'chapter00_quickstart/02_clone_and_build_llamacpp.html': 'chapter00_quickstart/01_environment_and_build.html#构建-llama-cpp',
  'chapter00_quickstart/03_download_tinyllama.html': 'chapter00_quickstart/02_model_preparation.html',
  'chapter00_quickstart/04_first_inference.html': 'chapter00_quickstart/03_first_inference.html',
  'chapter00_quickstart/05_troubleshooting.html': 'chapter00_quickstart/03_first_inference.html#排查问题',
  ...chapterRedirects,
})

const anchorRedirects = Object.fromEntries(
  Object.keys(relocatedChapters).map((chapter) => [
    chapter + '/next/intro.html',
    {
      '本章导读': chapter + '/README.html',
      '开始学习': chapter + '/README.html#正文目录',
      '验证与下一步': chapter + '/README.html#正文目录',
    },
  ]),
)
anchorRedirects['en/README.html'] = {
  'roles': 'en/index.html#about-the-tutorial',
  'engine-layer': 'en/index.html#about-the-tutorial',
  'start-here': 'en/guide.html#start-here',
  'coverage-status': 'en/index.html#about-the-tutorial',
  'main-line': 'en/guide.html#start-here',
  'notes': 'en/index.html#about-the-tutorial',
  'daily-checks': 'en/guide.html#code-and-checks',
}
for (const [index, chapter] of englishSummaryChapters.entries()) {
  const target = `en/${chapter}/intro.html`
  anchorRedirects[`en/${chapter}/summary.html`] = {
    'what-this-chapter-closed': target,
    'what-you-should-remember': `${target}#${index === 0 ? 'chapter-pages' : 'topics'}`,
    'next-step': target,
    ...(index >= 3 ? { 'related-reading': target } : {}),
  }
}
anchorRedirects['chapter06_generation/next/intro.html']['跨章协作'] =
  'chapter06_generation/01_request_contract.html#跨章协作'
anchorRedirects['chapter07_kv_cache/next/intro.html']['当前缓存分成哪些层次'] =
  'chapter07_kv_cache/01_kv_baseline.html#缓存系统怎样分层'
anchorRedirects['chapter08_scheduling/next/intro.html']['调度分成哪些层次'] =
  'chapter08_scheduling/01_scheduler_baseline.html#调度相关工作怎样分层'
anchorRedirects['chapter04_attention/05_load_first_layer.html'] = {
  '验证与衔接': 'chapter04_attention/05_real_model_integration.html#验证',
}
anchorRedirects['chapter04_attention/06_real_tinyllama_decoder.html'] = {
  '全模型架构对比': 'chapter04_attention/05_real_model_integration.html#从首层到完整模型',
  '从权重布局到多层解码器': 'chapter04_attention/05_real_model_integration.html#从首层到完整模型',
  '完成-chapter05-后的跨章数值证据': 'chapter04_attention/05_real_model_integration.html#怎样核对模型执行',
  '数值通过但首个词元不同-怎样定位': 'chapter04_attention/05_real_model_integration.html#数值通过但首个词元不同怎样定位',
  '数值通过但首个词元不同怎样定位': 'chapter04_attention/05_real_model_integration.html#数值通过但首个词元不同怎样定位',
  '验证与衔接': 'chapter04_attention/05_real_model_integration.html#验证',
}
anchorRedirects['chapter04_attention/01_multihead_attention.html'] = {
  '用双词元证明-attention-确实读取历史': 'chapter04_attention/01_multihead_attention.html#从单次-attention-进入-kv-cache',
  '分块在线-softmax-怎样合并状态': 'chapter04_attention/06_tiled_attention.html#分块在线-softmax-怎样合并状态',
  '从在线-softmax-到-flashattention': 'chapter04_attention/06_tiled_attention.html#从在线-softmax-到-flashattention',
  'mla-为什么保存低秩-k-v': 'chapter04_attention/07_mla_and_weight_absorption.html#压缩缓存怎样保存历史',
}
anchorRedirects['guides/gpu_learning_plan.html'] = {
  '总体顺序': 'guides/gpu_learning_plan.html#六个阶段',
  '模型学习范围': 'guides/gpu_learning_plan.html#按需补充与进阶',
  '共通验收记录': 'chapter09_performance/02_benchmark_setup.html',
  '任务-1-固定-cuda-环境': 'guides/setup_cuda.html',
  '任务-2-掌握设备资源与执行上下文': 'foundation/12_cuda_resource_lifecycle.html',
  '任务-3-迁移核心算子': 'guides/gpu_learning_plan.html#六个阶段',
  '任务-4-运行真实-gpu-解码器': 'chapter04_attention/05_real_model_integration.html',
  '任务-5-接入生成、批次与分页-k-v': 'guides/gpu_learning_plan.html#六个阶段',
  '任务-6-接入服务并建立性能证据': 'guides/gpu_learning_plan.html#六个阶段',
}
anchorRedirects['guides/multimodal_learning_plan.html'] = {
  '总体顺序': 'guides/multimodal_learning_plan.html#六个阶段',
  '与主线章节的交接': 'extensions/multimodal/intro.html#与主线共享什么',
  'cpu-首轮': 'guides/multimodal_learning_plan.html#六个阶段',
  'gpu-进阶': 'guides/multimodal_learning_plan.html#按需补充与进阶',
  '完成标准': 'guides/multimodal_learning_plan.html#六个阶段',
}
anchorRedirects['guides/README.html'] = {
  '内容范围': 'guides/README.html',
  '怎么用': 'guides/README.html',
}
anchorRedirects['guides/setup_cuda.html'] = {
  'cpu-与-gpu-环境分别支持什么': 'guides/setup_cuda.html#准备环境',
  '驱动、toolkit-与-runtime': 'foundation/03_cuda_environment_basics.html#驱动、工具链与设备',
  'linux-配置顺序': 'guides/setup_cuda.html#选择版本',
  '运行仓库验收': 'guides/setup_cuda.html#设备验收',
}
anchorRedirects['guides/vllm_service_quickstart.html'] = {
  '发送同步请求': 'guides/vllm_service_quickstart.html#请求与输出',
  '观察流式输出': 'guides/vllm_service_quickstart.html#请求与输出',
  '与教程章节的关系': 'chapter10_serving/README.html#正文目录',
}

export const legacyAnchorRedirects = Object.freeze(anchorRedirects)

export function renderAnchorRedirectScript(from, base) {
  const anchors = legacyAnchorRedirects[from]
  if (!anchors) throw new Error('Unknown legacy documentation anchors: ' + from)
  const configuration = JSON.stringify({ base, anchors })
  return [
    '(function () {',
    '  const route = ' + configuration,
    '  let anchor = location.hash.slice(1)',
    '  try { anchor = decodeURIComponent(anchor) } catch {}',
    '  if (!Object.prototype.hasOwnProperty.call(route.anchors, anchor)) return',
    '  const url = new URL(route.base + route.anchors[anchor], location.href)',
    '  url.search = location.search',
    '  location.replace(url.href)',
    '})()',
  ].join('\n')
}

export function renderRedirectPage(from, base) {
  const target = legacyPageRedirects[from]
  if (!target) throw new Error('Unknown legacy documentation route: ' + from)
  const destination = base + target
  const english = from.startsWith('en/')
  const configuration = JSON.stringify({
    base,
    destination,
    anchors: legacyAnchorRedirects[from] ?? {},
  })

  return [
    '<!doctype html>',
    `<html lang="${english ? 'en-US' : 'zh-CN'}"><head><meta charset="utf-8">`,
    '<link rel="canonical" href="' + destination.split('#')[0] + '">',
    '<noscript><meta http-equiv="refresh" content="0; url=' + destination + '"></noscript>',
    `<title>${english ? 'Tutorial page moved' : '教程页面已移动'}</title>`,
    '<script>',
    '(function () {',
    '  const route = ' + configuration,
    '  let anchor = location.hash.slice(1)',
    '  try { anchor = decodeURIComponent(anchor) } catch {}',
    '  const mapped = Object.prototype.hasOwnProperty.call(route.anchors, anchor)',
    '  const url = new URL(mapped ? route.base + route.anchors[anchor] : route.destination, location.href)',
    '  if (!mapped && !url.hash) url.hash = location.hash',
    '  url.search = location.search',
    '  location.replace(url.href)',
    '})()',
    '</script></head>',
    '<body><a href="' + destination + '">' + (english ? 'Open the tutorial page' : '打开教程页面') + '</a></body></html>',
    '',
  ].join('\n')
}
