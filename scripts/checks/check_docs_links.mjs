#!/usr/bin/env node

import { spawnSync } from 'node:child_process'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import {
  existsSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
} from 'node:fs'
import { dirname, extname, join, relative, resolve } from 'node:path'
import { runInNewContext } from 'node:vm'
import {
  legacyAnchorRedirects,
  legacyPageRedirects,
  renderAnchorRedirectScript,
  renderRedirectPage,
} from '../../docs/.vitepress/redirects.mjs'
import { siteBase } from '../../docs/.vitepress/site.mjs'
import { translationSources } from '../../docs/.vitepress/translation-sources.mjs'

const distDir = 'docs/.vitepress/dist'
rmSync(distDir, { recursive: true, force: true })

const result = spawnSync('npm', ['run', 'docs:build'], {
  stdio: 'inherit',
})

if (result.error) {
  console.error(result.error.message)
  process.exit(1)
}

if ((result.status ?? 1) !== 0) {
  process.exit(result.status ?? 1)
}

const htmlFiles = []

function walk(dir) {
  for (const entry of readdirSync(dir)) {
    const path = join(dir, entry)
    if (statSync(path).isDirectory()) {
      walk(path)
    } else if (path.endsWith('.html')) {
      htmlFiles.push(path)
    }
  }
}

function walkMarkdown(dir, output) {
  for (const entry of readdirSync(dir)) {
    const path = join(dir, entry)
    if (statSync(path).isDirectory()) {
      walkMarkdown(path, output)
    } else if (path.endsWith('.md')) {
      output.push(path)
    }
  }
}

const sourceMarkdownFiles = []
walkMarkdown('source', sourceMarkdownFiles)

const codeIndexMarkdownFiles = []
walkMarkdown('docs/code', codeIndexMarkdownFiles)

const repositoryMarkdownFiles = [...sourceMarkdownFiles, ...codeIndexMarkdownFiles]
walkMarkdown('code', repositoryMarkdownFiles)
walkMarkdown('exercises', repositoryMarkdownFiles)
walkMarkdown('docs/en', repositoryMarkdownFiles)
for (const file of [
  'README.md',
  'USAGE.md',
  'CONTRIBUTING.md',
  'SESSION_HANDOFF.md',
  'docs/index.md',
]) {
  if (existsSync(file)) repositoryMarkdownFiles.push(file)
}

const linkMissing = []
const linkedTargets = new Set()
const markdownImagePattern = /!\[[^\]]*\]\(([^)\s]+)(?:\s+[^)]*)?\)/g
const markdownLinkPattern = /(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+[^)]*)?\)/g
const legacyCodeLinkPattern =
  /href="(?:\.\.\/)+_code\/|href="\/_code\//
const repositoryLinkPattern =
  /https:\/\/github\.com\/datawhalechina\/cpp-llm-engine\/(?:blob|tree)\/main\/([^\s)"'<>#?]+)(?:[?#][^\s)"'<>]*)?/g

function translationFindings(source, translated, sourceHash, svg = false) {
  const findings = []
  if (createHash('sha256').update(source).digest('hex') !== sourceHash) {
    findings.push('source changed; review the translation before updating its source digest')
  }
  if (!svg) {
    const commands = (text) => [...text.matchAll(/^```(?:bash|powershell)\r?\n[\s\S]*?^```[ \t]*$/gm)].map((match) => match[0])
    if (JSON.stringify(commands(source)) !== JSON.stringify(commands(translated))) {
      findings.push('translated command blocks must match the source exactly')
    }
    return findings
  }

  const viewBox = (text) => text.match(/\bviewBox="([^"]+)"/)?.[1]
  const paths = (text) => [...text.matchAll(/<path\b[^>]*\bd="([^"]+)"/g)].map((match) => match[1])
  const textNodes = (text) => [...text.matchAll(/<text\b[^>]*>([\s\S]*?)<\/text>/g)]
  if (!viewBox(source) || viewBox(source) !== viewBox(translated)
      || JSON.stringify(paths(source)) !== JSON.stringify(paths(translated))) {
    findings.push('translated SVG must preserve the source canvas and connectors')
  }
  if (textNodes(source).length !== textNodes(translated).length) {
    findings.push('translated SVG must retain every text node')
  }
  if (!/<title\b/.test(translated) || !/<desc\b/.test(translated)
      || /[\u3400-\u9fff]/.test(translated)) {
    findings.push('translated SVG needs English labels, title, and description')
  }
  return findings
}

const translationFixture = '# Source\n```bash\nbash code/chapter00_quickstart/run.sh\n```\n'
const translationFixtureHash = createHash('sha256').update(translationFixture).digest('hex')
const translatedFixture = translationFixture.replace('# Source', '# Translation')
assert.deepEqual(translationFindings(translationFixture, translatedFixture, translationFixtureHash), [])
assert.ok(translationFindings(translationFixture + '\n', translatedFixture, translationFixtureHash)
  .some((message) => message.includes('source changed')))
assert.ok(translationFindings(translationFixture, translatedFixture.replace('run.sh', 'other.sh'), translationFixtureHash)
  .some((message) => message.includes('command blocks')))
const svgFixture = '<svg viewBox="0 0 100 100"><title>标题</title><desc>说明</desc><path d="M0 0L10 10"/><text>输入</text></svg>'
const svgFixtureHash = createHash('sha256').update(svgFixture).digest('hex')
const translatedSvgFixture = svgFixture.replace('标题', 'Title').replace('说明', 'Description').replace('输入', 'Input')
assert.deepEqual(translationFindings(svgFixture, translatedSvgFixture, svgFixtureHash, true), [])
assert.ok(translationFindings(svgFixture, translatedSvgFixture.replace('M0 0L10 10', 'M0 0L20 20'), svgFixtureHash, true)
  .some((message) => message.includes('connectors')))
assert.ok(translationFindings(svgFixture, translatedSvgFixture.replace('<text>Input</text>', ''), svgFixtureHash, true)
  .some((message) => message.includes('text node')))
assert.ok(translationFindings(svgFixture, translatedSvgFixture.replace('Input', '输入'), svgFixtureHash, true)
  .some((message) => message.includes('English labels')))

for (const { source, target, sha256 } of translationSources) {
  linkedTargets.add(source)
  linkedTargets.add(target)
  if (!existsSync(source) || !existsSync(target)) {
    linkMissing.push(`${target}: translation source or target is missing (${source})`)
    continue
  }
  for (const finding of translationFindings(readFileSync(source, 'utf8'), readFileSync(target, 'utf8'), sha256, source.endsWith('.svg'))) {
    linkMissing.push(`${target}: ${finding}`)
  }
}

function localLinkTarget(file, link) {
  const [rawPath] = link.split(/[?#]/)
  if (!rawPath) return null

  const normalized = decodeURIComponent(
    rawPath.startsWith('<') && rawPath.endsWith('>')
      ? rawPath.slice(1, -1)
      : rawPath,
  )
  const target = resolve(dirname(realpathSync(file)), normalized)
  const candidates = [target]
  if (!extname(target)) {
    candidates.push(`${target}.md`, join(target, 'README.md'), join(target, 'index.md'))
  }
  return candidates.find((candidate) => existsSync(candidate)) ?? target
}

let checkedLocalLinks = 0
let checkedRepositoryLinks = 0
for (const file of repositoryMarkdownFiles) {
  const markdown = readFileSync(file, 'utf8')
  if (legacyCodeLinkPattern.test(markdown)) {
    linkMissing.push(
      `${file}: legacy _code link cannot be opened from GitHub source view`,
    )
  }
  for (const match of markdown.matchAll(markdownImagePattern)) {
    const image = match[1]
    if (/^(https?:|data:)/.test(image)) continue

    const target = localLinkTarget(file, image)
    if (target) linkedTargets.add(relative(process.cwd(), target))
    if (!existsSync(target)) {
      linkMissing.push(`${file}: image ${image} -> ${target}`)
    }
  }
  for (const match of markdown.matchAll(markdownLinkPattern)) {
    const link = match[1]
    if (/^(https?:|mailto:|tel:|data:|javascript:|#|\/)/.test(link)) continue

    checkedLocalLinks += 1
    const target = localLinkTarget(file, link)
    if (target) linkedTargets.add(relative(process.cwd(), target))
    if (!existsSync(target)) {
      linkMissing.push(`${file}: Markdown ${link} -> ${target}`)
    }
  }
  for (const match of markdown.matchAll(repositoryLinkPattern)) {
    checkedRepositoryLinks += 1
    const linkedPath = decodeURIComponent(match[1])
    const target = resolve(linkedPath)
    linkedTargets.add(relative(process.cwd(), target))
    if (!existsSync(target)) {
      linkMissing.push(`${file}: repository ${linkedPath} -> ${target}`)
    }
  }
}

// A local ignored asset can exist while remaining absent from a fresh checkout.
if (linkedTargets.size > 0) {
  const ignored = spawnSync('git', ['check-ignore', '-z', '--stdin'], {
    input: `${[...linkedTargets].join('\0')}\0`,
    encoding: 'utf8',
    timeout: 10000,
  })
  if (ignored.error || ![0, 1].includes(ignored.status)) {
    console.error(`Cannot check ignored documentation targets: ${ignored.error?.message ?? ignored.stderr}`)
    process.exit(1)
  }
  for (const target of ignored.stdout.split('\0').filter(Boolean)) {
    linkMissing.push(`Git-ignored link target: ${target}; publish the asset before linking it`)
  }
}

if (linkMissing.length > 0) {
  console.error('\nBroken repository documentation links:')
  for (const item of linkMissing) {
    console.error(`- ${item}`)
  }
  process.exit(1)
}

function hrefToFile(href, fromFile) {
  if (!href || href.startsWith('#')) return null
  if (/^(https?:|mailto:|tel:|data:|\/\/)/.test(href)) return null

  const [rawPath] = href.split('#')
  if (!rawPath || rawPath.startsWith('javascript:')) return null

  let normalized = decodeURIComponent(rawPath.split('?')[0])
  if (normalized.startsWith('/')) {
    if (!normalized.startsWith(siteBase)) {
      throw new Error(`${fromFile}: link '${href}' is outside site base '${siteBase}'`)
    }
    normalized = `/${normalized.slice(siteBase.length)}`
  }

  const basePath = normalized.startsWith('/')
    ? join(distDir, normalized.slice(1))
    : resolve(dirname(fromFile), normalized)

  if (normalized === '/') return join(distDir, 'index.html')
  if (normalized.endsWith('/')) return join(basePath, 'index.html')
  if (extname(basePath)) return basePath
  return `${basePath}.html`
}

walk(distDir)

const missing = []
const hrefPattern = /\bhref="([^"]+)"/g
const imagePattern = /\bsrc="([^"]+)"/g

function linkEntries(html) {
  return [...html.matchAll(/<a\b([^>]*)>([\s\S]*?)<\/a>/g)].flatMap((match) => {
    const href = match[1].match(/\bhref="([^"]+)"/)?.[1]
    return href ? [{ href, label: match[2].replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim() }] : []
  })
}

function checkSiteLocale(file, html) {
  const path = relative(distDir, file).replaceAll('\\', '/')
  const english = path.startsWith('en/')
  const findings = []
  const lang = html.match(/<html\b[^>]*\blang="([^"]+)"/)?.[1]
  if (lang !== (english ? 'en-US' : 'zh-CN')) {
    findings.push(`${file}: html lang must match the page language`)
  }
  if (legacyPageRedirects[path] || path === '404.html') return findings

  const header = html.match(/<header\b[\s\S]*?<\/header>/)?.[0] ?? ''
  const navigation = linkEntries(header)
  const labels = new Set(navigation.map((link) => link.label))
  for (const label of english ? ['Home', 'Start Learning', 'Reading Guide'] : ['首页', '开始学习', '英文入口']) {
    if (!labels.has(label)) findings.push(`${file}: missing localized navigation entry ${label}`)
  }
  const languageLabel = english ? '中文' : 'English'
  const languageTarget = english ? siteBase : `${siteBase}en/`
  if (!navigation.some((link) => link.label === languageLabel && link.href === languageTarget)) {
    findings.push(`${file}: language switch must open the selected language homepage`)
  }
  if (!navigation.some((link) => link.href === 'https://github.com/datawhalechina/cpp-llm-engine')) {
    findings.push(`${file}: GitHub repository navigation entry is missing`)
  }
  if (!english) return findings

  const headerText = header.replace(/<[^>]*>/g, '').replaceAll('中文', '')
  if (/[\u3400-\u9fff]/.test(headerText)) {
    findings.push(`${file}: English header contains Chinese navigation text`)
  }
  const sidebar = html.match(/<aside\b[^>]*class="[^"]*VPSidebar[^"]*"[\s\S]*?<\/aside>/)?.[0]
  if (sidebar && !sidebar.includes('Start Here')) {
    findings.push(`${file}: English sidebar is missing`)
  }
  for (const { href, label } of linkEntries(html)) {
    if (!href.startsWith(siteBase) || href.startsWith(`${siteBase}en/`)) continue
    if (href === siteBase && label === '中文') continue
    if (!/\(Chinese\)|中文/i.test(label)) {
      findings.push(`${file}: Chinese destination ${href} needs a visible (Chinese) label`)
    }
  }
  for (const table of html.matchAll(/<table\b[^>]*>/g)) {
    if (!table[0].includes('aria-label="Table, scroll horizontally"')) {
      findings.push(`${file}: English table needs an English accessibility label`)
    }
  }
  return findings
}

for (const file of htmlFiles) {
  const html = readFileSync(file, 'utf8')
  missing.push(...checkSiteLocale(file, html))
  for (const match of html.matchAll(hrefPattern)) {
    const target = hrefToFile(match[1], file)
    if (target && !existsSync(target)) {
      missing.push(`${file}: ${match[1]} -> ${target}`)
    }
  }
  for (const match of html.matchAll(imagePattern)) {
    const target = hrefToFile(match[1], file)
    if (target && !existsSync(target)) {
      missing.push(`${file}: image ${match[1]} -> ${target}`)
    }
  }
}

// Exercise the language gate itself so valid destinations alone cannot hide regressions.
const englishSampleFile = join(distDir, 'en/language-gate-fixture.html')
const englishSample = `<html lang="en-US"><body><header>
  <a href="${siteBase}en/">Home</a>
  <a href="${siteBase}en/chapter00_quickstart/intro.html">Start Learning</a>
  <a href="${siteBase}en/guide.html">Reading Guide</a>
  <a href="${siteBase}">中文</a>
  <a href="https://github.com/datawhalechina/cpp-llm-engine">GitHub</a>
  </header><aside class="VPSidebar">Start Here</aside>
  <table aria-label="Table, scroll horizontally"></table></body></html>`
assert.deepEqual(checkSiteLocale(englishSampleFile, englishSample), [])
assert.ok(checkSiteLocale(englishSampleFile, englishSample.replace('lang="en-US"', 'lang="zh-CN"'))
  .some((message) => message.includes('html lang')))
assert.ok(checkSiteLocale(englishSampleFile, englishSample.replace('</header>', '首页</header>'))
  .some((message) => message.includes('Chinese navigation text')))
assert.ok(checkSiteLocale(englishSampleFile, englishSample.replaceAll(`href="${siteBase}"`, 'href="/missing-language/"'))
  .some((message) => message.includes('language switch')))
assert.ok(checkSiteLocale(englishSampleFile, englishSample.replaceAll('Start Here', '开始这里'))
  .some((message) => message.includes('English sidebar')))
assert.ok(checkSiteLocale(englishSampleFile, englishSample.replace('Table, scroll horizontally', '表格，可横向滚动'))
  .some((message) => message.includes('English accessibility label')))
const chineseLink = `<a href="${siteBase}chapter07_kv_cache/README.html">Chapter07</a>`
assert.ok(checkSiteLocale(englishSampleFile, englishSample.replace('</body>', `${chineseLink}</body>`))
  .some((message) => message.includes('visible (Chinese) label')))
assert.deepEqual(checkSiteLocale(englishSampleFile, englishSample.replace('</body>',
  `${chineseLink.replace('>Chapter07<', '>Chapter07 (Chinese)<')}</body>`)), [])

const homepageFile = join(distDir, 'index.html')
const homepage = readFileSync(homepageFile, 'utf8')
const homepageStart = homepage.indexOf('class="learning-home"')
const homepageContent = homepageStart < 0 ? '' : homepage.slice(homepageStart)
if (homepageStart < 0) missing.push(`${homepageFile}: independent learning homepage is missing`)
const homepageLinks = new Set([...homepageContent.matchAll(hrefPattern)].map((match) => match[1]))
const chapterDirectories = readdirSync('source', { withFileTypes: true })
  .filter((entry) => entry.isDirectory() && /^chapter\d{2}_/.test(entry.name))
  .map((entry) => entry.name)
const repositoryBase = 'https://github.com/datawhalechina/cpp-llm-engine/blob/main/'
const requiredHomepageLinks = [
  ...['cpu', 'gpu', 'multimodal'].map((route) => `${siteBase}guides/${route}_learning_plan.html`),
  `${siteBase}foundation/intro.html`,
  `${repositoryBase}exercises/foundation/README.md`,
  ...chapterDirectories.flatMap((chapter) => [
    `${siteBase}${chapter}/README.html`,
    `${repositoryBase}code/${chapter}/README.md`,
  ]),
]
for (const href of requiredHomepageLinks) {
  if (!homepageLinks.has(href)) {
    missing.push(`${homepageFile}: required learning entry ${href} is missing`)
  }
}
const homepageSections = ['learning-routes', 'chapters-title', 'overview-title']
let previousSection = -1
for (const id of homepageSections) {
  const position = homepageContent.indexOf(`id="${id}"`)
  if (position < 0 || position <= previousSection) {
    missing.push(`${homepageFile}: learning routes and chapters must precede architecture references (${id})`)
  }
  previousSection = position
}

function checkRedirectTarget(file, target) {
  const [path, anchor] = target.split('#')
  const destination = join(distDir, path)
  if (!existsSync(destination)) {
    missing.push(`${file}: redirect target ${target} is missing`)
  } else if (anchor && !readFileSync(destination, 'utf8').includes(`id="${anchor}"`)) {
    missing.push(`${file}: redirect anchor ${target} is missing`)
  }
}

let checkedRedirects = 0
for (const [from, to] of Object.entries(legacyPageRedirects)) {
  const file = join(distDir, from)
  if (!existsSync(file)) {
    missing.push(`${file}: published redirect page is missing`)
    continue
  }
  const published = readFileSync(file, 'utf8')
  const mappings = legacyAnchorRedirects[from] ?? {}
  for (const target of [to, ...Object.values(mappings)]) {
    checkRedirectTarget(file, target)
  }

  // Execute only our generated redirect script, never tutorial or remote scripts.
  const hashes = ['', '#preserved-section', '#%E6%B5%8B%E8%AF%95', '#%invalid',
    ...Object.keys(mappings).flatMap((anchor) => [`#${anchor}`, `#${encodeURIComponent(anchor)}`])]
  for (const base of new Set([siteBase, '/', '/cpp-llm-engine/'])) {
    const html = base === siteBase ? published : renderRedirectPage(from, base)
    const script = html.match(/<script>([\s\S]*?)<\/script>/)?.[1]
    if (!script) {
      missing.push(`${file}: redirect script is missing`)
      continue
    }
    for (const hash of hashes) {
      const source = new URL(base + from + '?source=legacy' + hash, 'https://docs.example')
      let redirected
      const location = {
        href: source.href,
        hash: source.hash,
        search: source.search,
        replace: (url) => { redirected = url },
      }
      let anchor = source.hash.slice(1)
      try { anchor = decodeURIComponent(anchor) } catch {}
      const mapped = Object.prototype.hasOwnProperty.call(mappings, anchor)
      const expected = new URL(base + (mapped ? mappings[anchor] : to), source)
      if (!mapped && !expected.hash) expected.hash = source.hash
      expected.search = source.search
      try {
        runInNewContext(script, { location, URL }, { timeout: 1000 })
        if (redirected !== expected.href) {
          missing.push(`${file}: ${base}${hash} redirects to ${redirected}, expected ${expected.href}`)
        }
      } catch (error) {
        missing.push(`${file}: redirect failed: ${error.message}`)
      }
    }
  }
  checkedRedirects += 1
}

let checkedAnchorPages = 0
for (const [from, mappings] of Object.entries(legacyAnchorRedirects)) {
  if (legacyPageRedirects[from]) continue
  const file = join(distDir, from)
  if (!existsSync(file)) {
    missing.push(`${file}: page with relocated sections is missing`)
    continue
  }
  for (const target of Object.values(mappings)) checkRedirectTarget(file, target)

  const published = readFileSync(file, 'utf8')
  const script = published.match(/<script\b[^>]*data-legacy-anchor-redirect[^>]*>([\s\S]*?)<\/script>/)?.[1]
  if (!script) {
    missing.push(`${file}: relocated-section redirect script is missing`)
    continue
  }
  const hashes = ['', '#preserved-section', '#%invalid',
    ...Object.keys(mappings).flatMap((anchor) => [`#${anchor}`, `#${encodeURIComponent(anchor)}`])]
  for (const base of new Set([siteBase, '/', '/cpp-llm-engine/'])) {
    const candidate = base === siteBase ? script : renderAnchorRedirectScript(from, base)
    for (const hash of hashes) {
      const source = new URL(base + from + '?source=legacy' + hash, 'https://docs.example')
      let redirected
      const location = {
        href: source.href,
        hash: source.hash,
        search: source.search,
        replace: (url) => { redirected = url },
      }
      let anchor = source.hash.slice(1)
      try { anchor = decodeURIComponent(anchor) } catch {}
      const target = mappings[anchor]
      let expected
      if (target) {
        const url = new URL(base + target, source)
        url.search = source.search
        expected = url.href
      }
      try {
        runInNewContext(candidate, { location, URL }, { timeout: 1000 })
        if (redirected !== expected) {
          missing.push(`${file}: ${base}${hash} redirects to ${redirected}, expected ${expected ?? 'no redirect'}`)
        }
      } catch (error) {
        missing.push(`${file}: relocated-section redirect failed: ${error.message}`)
      }
    }
  }
  checkedAnchorPages += 1
}

if (missing.length > 0) {
  console.error('\nBroken generated internal links:')
  for (const item of missing) {
    console.error(`- ${item}`)
  }
  process.exit(1)
}

console.log(`Homepage navigation check passed: ${requiredHomepageLinks.length} learning entries and section order checked.`)
console.log(`Site language check passed: ${htmlFiles.length} pages and language-gate regression cases checked.`)
console.log(`Translation sync check passed: ${translationSources.length} source/translation pairs and translation-gate regression cases checked.`)
console.log(
  `Checked ${repositoryMarkdownFiles.length} Markdown files, ${checkedLocalLinks} local links, ${checkedRepositoryLinks} repository links, ${htmlFiles.length} generated HTML files, ${checkedRedirects} legacy redirects, and ${checkedAnchorPages} pages with relocated-section redirects.`,
)
