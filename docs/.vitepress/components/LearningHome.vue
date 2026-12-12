<script setup>
import { withBase } from 'vitepress'
import overview from '../../../source/assets/diagrams/tutorial-concept-map.svg'

const page = (path) => withBase(`${path}.html`)
const repository = 'https://github.com/datawhalechina/cpp-llm-engine/blob/main/'
const routes = [
  ['完整主线', '先用 CPU 看懂推理', '沿 TinyLlama 学习模型加载、解码器、缓存、调度与服务。', '/guides/cpu_learning_plan', '进入 CPU 学习计划'],
  ['执行后端扩展', '用单卡 CUDA 学习加速', '把已验证的计算迁移到 GPU，学习设备内存、算子与批处理，并比较性能。', '/guides/gpu_learning_plan', '进入 CUDA 学习计划'],
  ['输入路径扩展', '用 SmolVLM 学习图文推理', '学习图片预处理、视觉编码和图文嵌入，复用已有生成与服务。', '/guides/multimodal_learning_plan', '进入多模态学习计划'],
]
const groups = [
  ['基础与真实基线', '准备工具，观察一次完整推理。', [
    ['Foundation', 'C++ 与工程基础', 'foundation/intro', 'exercises/foundation'],
    ['Chapter00', '环境与真实模型基线', 'chapter00_quickstart/README'],
  ]],
  ['模型与计算', '从权重和张量，走到可运行的解码器。', [
    ['Chapter01', '模型加载与分词器', 'chapter01_tensor_loader/README'],
    ['Chapter02', '张量视图与内存', 'chapter02_tensor_ops/README'],
    ['Chapter03', '算子与计算后端', 'chapter03_matmul/README'],
    ['Chapter04', '注意力与解码器', 'chapter04_attention/README'],
    ['Chapter05', '量化与反量化计算', 'chapter05_quantization/README'],
  ]],
  ['生成与缓存', '推进请求状态，管理每个请求的历史。', [
    ['Chapter06', '生成运行时', 'chapter06_generation/README'],
    ['Chapter07', '分页缓存与共享前缀', 'chapter07_kv_cache/README'],
  ]],
  ['调度、性能与服务', '组织多个请求，用证据验证系统行为。', [
    ['Chapter08', '调度与批处理', 'chapter08_scheduling/README'],
    ['Chapter09', '性能测量与优化验证', 'chapter09_performance/README'],
    ['Chapter10', 'HTTP/SSE 推理服务', 'chapter10_serving/README'],
  ]],
]
const resources = [
  ['参考资料', '架构、模型支持、术语与公式', page('/reference/README')],
  ['代码索引', '组件结构与运行入口', page('/code/README')],
  ['参与贡献', '从问题反馈、文档与测试开始', `${repository}CONTRIBUTING.md`],
  ['English', 'English introduction and navigation', page('/en/README')],
]
const codeLink = (chapter) => `${repository}${chapter[3] || `code/${chapter[2].split('/')[0]}`}/README.md`
const chapterLink = (chapter) => page(`/${chapter[2]}`)
</script>

<template>
<div class="learning-home">
  <section id="learning-routes" aria-labelledby="routes-title">
    <div class="section-heading">
      <span class="eyebrow">一条主线，两种扩展</span>
      <h2 id="routes-title">选择学习路线</h2>
      <p>第一次学习从 CPU 主线开始，CUDA 和多模态按需加入。</p>
    </div>
    <div class="route-grid">
      <a v-for="(route, index) in routes" :key="route[3]" class="route-card" :href="page(route[3])">
        <div class="route-top"><span>{{ route[0] }}</span><span class="route-number" aria-hidden="true">0{{ index + 1 }}</span></div>
        <h3>{{ route[1] }}</h3><p>{{ route[2] }}</p>
        <span class="route-action">{{ route[4] }} <span aria-hidden="true">→</span></span>
      </a>
    </div>
  </section>
  <section aria-labelledby="chapters-title">
    <div class="section-heading">
      <span class="eyebrow">阅读原理，动手实践</span>
      <h2 id="chapters-title">按章节学习</h2>
      <p>先读正文，再查看代码与运行方法。C++ 基础薄弱时，从 Foundation 按需补充。</p>
    </div>
    <div class="chapter-grid">
      <section v-for="(group, index) in groups" :key="group[0]" class="chapter-group" :aria-labelledby="`stage-${index}`">
        <header><span class="stage-number" aria-hidden="true">0{{ index + 1 }}</span><div><h3 :id="`stage-${index}`">{{ group[0] }}</h3><p>{{ group[1] }}</p></div></header>
        <ul>
          <li v-for="chapter in group[2]" :key="chapter[0]">
            <span class="chapter-label">{{ chapter[0] }}</span><h4>{{ chapter[1] }}</h4>
            <div class="chapter-links">
              <a :href="chapterLink(chapter)">阅读正文 <span aria-hidden="true">→</span></a>
              <a :href="codeLink(chapter)">{{ chapter[0] === 'Foundation' ? '练习与运行' : '代码与运行' }} <span aria-hidden="true">↗</span><span class="sr-only">（GitHub）</span></a>
            </div>
          </li>
        </ul>
      </section>
    </div>
  </section>
  <section aria-labelledby="overview-title">
    <div class="section-heading">
      <span class="eyebrow">按需查阅与继续扩展</span>
      <h2 id="overview-title">架构与参考资料</h2>
    </div>
    <nav class="resource-grid" aria-label="查阅与贡献">
      <a v-for="[title, text, href] in resources" :key="title" :href="href"><strong>{{ title }} <span aria-hidden="true">↗</span></strong><span>{{ text }}</span></a>
    </nav>
    <details class="architecture-summary">
      <summary>展开教程主图</summary>
      <a class="architecture-link" :href="page('/reference/architecture')">
        <img :src="overview" alt="教程架构：模型加载、张量、解码器、生成、缓存、调度与服务，以及 CUDA 和多模态扩展" width="1280" height="760" loading="lazy" decoding="async">
        <span>查看系统架构与组件关系 <span aria-hidden="true">↗</span></span>
      </a>
    </details>
  </section>
</div>
</template>

<style scoped>
.learning-home { --home-accent: #176b82; --home-surface: #f5f8fa; --home-line: #d9e4e9; max-width: 1280px; margin: 0 auto; padding: 0 24px 72px; color: var(--vp-c-text-1); }
:global(.dark .learning-home) { --home-accent: #81d3d4; --home-surface: #202a30; --home-line: #3a4b54; }
.learning-home > section { margin-bottom: 64px; scroll-margin-top: 96px; }
.section-heading { max-width: 720px; margin-bottom: 26px; }
.eyebrow { color: var(--home-accent); font-size: 13px; font-weight: 700; letter-spacing: .08em; }
.learning-home h2 { margin: 10px 0 14px; padding: 0; border: 0; font-size: clamp(24px, 3vw, 32px); line-height: 1.4; letter-spacing: -.025em; font-weight: 700; }
.section-heading p, .route-card p { color: var(--vp-c-text-2); line-height: 1.8; font-size: 15px; }
.learning-home a.route-card, .learning-home a.architecture-link, .learning-home .resource-grid a, .learning-home .chapter-links a { text-decoration: none; color: inherit; }
.learning-home a h3 { color: var(--vp-c-text-1); }
.learning-home .chapter-links a { color: var(--home-accent); }
a:focus-visible, summary:focus-visible { outline: 3px solid var(--home-accent); outline-offset: 5px; border-radius: 6px; }
.architecture-summary { margin-top: 24px; border: 1px solid var(--home-line); border-radius: 16px; padding: 20px; }
.architecture-summary summary { color: var(--home-accent); font-size: 15px; font-weight: 600; cursor: pointer; }
.architecture-summary[open] summary { margin-bottom: 20px; }
.architecture-link { display: block; border: 1px solid var(--home-line); border-radius: 20px; overflow: hidden; background: var(--home-surface); }
.architecture-link img { display: block; width: 100%; height: auto; }
.architecture-link > span { display: flex; justify-content: space-between; padding: 15px 22px; font-size: 14px; font-weight: 600; color: var(--home-accent); }
.route-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px; }
.route-card { display: flex; flex-direction: column; border: 1px solid var(--home-line); border-top: 3px solid var(--home-accent); border-radius: 16px; padding: 26px; background: linear-gradient(145deg, var(--home-surface), var(--vp-c-bg)); }
.route-card:nth-child(2) { border-top-color: #43816c; }
.route-card:nth-child(3) { border-top-color: #b48239; }
.route-top { display: flex; justify-content: space-between; align-items: center; font-size: 12px; color: var(--vp-c-text-2); font-weight: 600; }
.route-number { font: 26px/1 Georgia, serif; color: var(--home-accent); }
.route-card h3 { margin: 22px 0 12px; font-size: 20px; font-weight: 700; line-height: 1.5; }
.learning-home .route-card p { margin: 0 0 24px; }
.route-action { margin-top: auto; color: var(--home-accent); font-size: 14px; font-weight: 600; }
.route-card:hover, .resource-grid a:hover { border-color: var(--home-accent); }
.chapter-grid { display: grid; gap: 20px; }
.chapter-group { display: grid; grid-template-columns: 240px minmax(0, 1fr); border: 1px solid var(--home-line); border-radius: 16px; overflow: hidden; }
.chapter-group header { display: flex; align-items: center; gap: 16px; padding: 24px; background: var(--home-surface); }
.stage-number { font: 30px/1 Georgia, serif; color: var(--home-accent); }
.chapter-group h3 { font-size: 18px; font-weight: 700; }
.chapter-group header p { margin-top: 5px; font-size: 13px; line-height: 1.6; color: var(--vp-c-text-2); }
.learning-home ul { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); list-style: none; padding: 0 24px; margin: 0; column-gap: 20px; }
li { padding: 20px 0; }
li:nth-child(n + 3) { border-top: 1px solid var(--home-line); }
.chapter-label { color: var(--vp-c-text-2); font-size: 12px; letter-spacing: .03em; }
.learning-home h4 { font-size: 17px; font-weight: 600; margin: 4px 0 10px; }
.chapter-links { display: flex; flex-wrap: wrap; gap: 12px 24px; }
.chapter-links a { font-size: 14px; color: var(--home-accent); padding: 4px 0; }
.chapter-links a:hover { text-decoration: underline; text-underline-offset: 4px; }
.resource-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; }
.resource-grid a { display: flex; flex-direction: column; gap: 8px; padding: 18px; border: 1px solid var(--home-line); border-radius: 12px; }
.resource-grid strong { font-size: 15px; color: var(--home-accent); }
.resource-grid a > span { font-size: 13px; line-height: 1.6; color: var(--vp-c-text-2); }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
:global(.VPHome:has(.learning-home) .VPHero) { background: radial-gradient(ellipse at 85% 20%, #35adbd15, transparent 60%); padding-bottom: 56px; }
:global(.VPHome:has(.learning-home) .VPHero .name) { font-size: clamp(28px, 4vw, 42px); color: #176b82; }
:global(.VPHome:has(.learning-home) .VPHero .name .clip) { background: none; -webkit-text-fill-color: currentColor; }
:global(.dark .VPHome:has(.learning-home) .VPHero .name) { color: #81d3d4; }
:global(.VPHome:has(.learning-home) .VPHero .text) { max-width: 780px; font-size: clamp(32px, 5vw, 56px); line-height: 1.25; }
:global(.VPHome:has(.learning-home) .VPHero .tagline) { max-width: 700px; font-size: 18px; line-height: 1.8; }
:global(.VPHome:has(.learning-home) .VPButton.brand) { background: #176b82; border-color: #176b82; color: #fff; }
@media (min-width: 640px) { .learning-home { padding-left: 48px; padding-right: 48px; } }
@media (min-width: 960px) { .learning-home { padding-left: 64px; padding-right: 64px; } }
@media (max-width: 760px) {
  .route-grid, .chapter-group { grid-template-columns: 1fr; }
  .resource-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .learning-home { padding-bottom: 48px; }
  .learning-home > section { margin-bottom: 44px; }
  .route-card { padding: 22px; }
}
@media (max-width: 480px) {
  .learning-home ul { grid-template-columns: 1fr; }
  li + li { border-top: 1px solid var(--home-line); }
}
@media (max-width: 380px) { .resource-grid { grid-template-columns: 1fr; } }
</style>
