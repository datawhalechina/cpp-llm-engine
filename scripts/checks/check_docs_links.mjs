#!/usr/bin/env node

import { spawnSync } from 'node:child_process'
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

for (const file of htmlFiles) {
  const html = readFileSync(file, 'utf8')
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
console.log(
  `Checked ${repositoryMarkdownFiles.length} Markdown files, ${checkedLocalLinks} local links, ${checkedRepositoryLinks} repository links, ${htmlFiles.length} generated HTML files, ${checkedRedirects} legacy redirects, and ${checkedAnchorPages} pages with relocated-section redirects.`,
)
