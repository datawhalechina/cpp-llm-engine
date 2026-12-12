#!/usr/bin/env node

import { existsSync, lstatSync, readdirSync, readFileSync } from 'node:fs'
import { basename, extname, join } from 'node:path'
import { foundationSidebar } from '../../docs/.vitepress/foundation-sidebar.mjs'

const roots = ['README.md', 'docs', 'source', 'exercises']
const skippedDirectories = new Set(['.vitepress', 'build', 'node_modules'])
const tableSeparator = /^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$/
const numberedLearningTask = /(?:\btask\s*\d+\b|任务\s*[0-9一二三四五六七八九十]+)/i
const chapterSource = /^source\/chapter\d{2}_[^/]+\/.+\.md$/
const maintainerOnlyLink = /(?:source\/maintenance\/|(?:^|[.]{0,2}\/+)maintenance\/)/
const maintainerOnlyStatus = /(?:当前就绪度|后续补强顺序|审核结论与补强顺序|English coverage status)/i
const sidebarConfig = readFileSync('docs/.vitepress/config.mts', 'utf8')
const codeIndexPath = 'docs/code/README.md'
const codeIndex = readFileSync(codeIndexPath, 'utf8')

function isMaintainerFile(file) {
  return file.startsWith('source/maintenance/')
}

function markdownFiles(path) {
  if (!existsSync(path)) return []

  const entry = lstatSync(path)
  if (entry.isSymbolicLink()) return []
  if (entry.isFile()) return extname(path) === '.md' ? [path] : []

  const files = []
  for (const child of readdirSync(path, { withFileTypes: true })) {
    if (child.isDirectory() && skippedDirectories.has(child.name)) continue
    files.push(...markdownFiles(join(path, child.name)))
  }
  return files
}

const findings = []
let checkedFiles = 0

for (const root of roots) {
  for (const file of markdownFiles(root)) {
    checkedFiles += 1
    const lines = readFileSync(file, 'utf8').split(/\r?\n/)
    for (let index = 0; index < lines.length; index += 1) {
      if (chapterSource.test(file) && numberedLearningTask.test(lines[index])) {
        findings.push(`${file}:${index + 1}: chapter content must not depend on a numbered learning task`)
      }
      if (!isMaintainerFile(file) && maintainerOnlyLink.test(lines[index])) {
        findings.push(`${file}:${index + 1}: learner content must not link to maintainer-only documentation`)
      }
      if (!isMaintainerFile(file) && maintainerOnlyStatus.test(lines[index])) {
        findings.push(`${file}:${index + 1}: project maintenance status must not appear in learner content`)
      }

      if (!tableSeparator.test(lines[index])) continue

      const header = lines[index - 1] ?? ''
      const firstRow = lines[index + 1] ?? ''
      if (!header.trimStart().startsWith('|')) {
        findings.push(`${file}:${index + 1}: table separator has no header row`)
      }
      if (!firstRow.trimStart().startsWith('|')) {
        findings.push(`${file}:${index + 2}: table body must immediately follow its separator`)
      }
    }
  }
}

const chapterDirectories = readdirSync('source', { withFileTypes: true })
  .filter((entry) => entry.isDirectory() && /^chapter\d{2}_/.test(entry.name))
  .map((entry) => entry.name)
  .sort()

const foundationPages = readdirSync('source/foundation')
  .filter((page) => page.endsWith('.md'))
  .sort()
const foundationRoutes = new Set()
for (const item of foundationSidebar.items) {
  if (foundationRoutes.has(item.link)) {
    findings.push(`Foundation sidebar: duplicate route ${item.link}`)
  }
  foundationRoutes.add(item.link)
  if (!item.link.startsWith('/foundation/')) continue

  const file = `source${item.link}.md`
  if (!existsSync(file)) {
    findings.push(`Foundation sidebar: missing page ${file}`)
    continue
  }
  const heading = readFileSync(file, 'utf8').split(/\r?\n/, 1)[0].replace(/^# /, '')
  const expectedText = item.link === '/foundation/intro' ? '导读' : heading
  if (item.text !== expectedText) {
    findings.push(`${file}: sidebar title must match "${expectedText}"`)
  }
}
for (const page of foundationPages) {
  const route = `/foundation/${page.replace(/\.md$/, '')}`
  if (!foundationRoutes.has(route)) {
    findings.push(`source/foundation/${page}: page is missing from the Foundation sidebar`)
  }
}
const foundationLessons = foundationSidebar.items
  .map((item) => item.link)
  .filter((link) => /^\/foundation\/\d{2}_/.test(link))
const expectedFoundationLessons = foundationPages
  .filter((page) => /^\d{2}_/.test(page))
  .map((page) => `/foundation/${page.replace(/\.md$/, '')}`)
if (JSON.stringify(foundationLessons) !== JSON.stringify(expectedFoundationLessons)) {
  findings.push('Foundation sidebar: numbered lessons must follow their source-page order')
}
if (!foundationRoutes.has('/exercises/foundation/README')) {
  findings.push('Foundation sidebar: exercise index is missing')
}

for (const chapterDirectory of chapterDirectories) {
  const chapterCode = chapterDirectory.match(/^chapter(\d{2})_/)?.[1]
  if (!chapterCode) continue

  const chapterRoot = join('source', chapterDirectory)
  const landingPage = join(chapterRoot, 'README.md')
  for (const legacy of ['intro.md', 'next']) {
    if (existsSync(join(chapterRoot, legacy))) {
      findings.push(`${chapterRoot}/${legacy}: chapter pages must live beside the canonical README.md`)
    }
  }
  if (!existsSync(landingPage)) {
    findings.push(`${chapterRoot}: canonical chapter README.md is missing`)
    continue
  }
  const chapterPath = chapterRoot
  const landingContent = readFileSync(landingPage, 'utf8')
  const landingHeading = landingContent.split(/\r?\n/, 1)[0]
  if (!landingHeading.startsWith(`# ${chapterCode}.0 `)) {
    findings.push(`${landingPage}: H1 must start with "# ${chapterCode}.0 "`)
  }
  if (!/^## 正文目录$/m.test(landingContent)) {
    findings.push(`${landingPage}: chapter introduction must include its body-page index`)
  }
  const pages = readdirSync(chapterPath)
    .filter((file) => file.endsWith('.md'))
    .sort()

  for (const page of pages) {
    if (page === basename(landingPage)) continue

    if (!sidebarConfig.includes(`file: '${page}'`)) {
      findings.push(`${chapterPath}/${page}: chapter page is missing from the Chinese sidebar`)
    }

    const numberedPage = page.match(/^(\d+)_/)
    if (!numberedPage) continue

    if (!landingContent.includes(`](./${page})`)) {
      findings.push(`${landingPage}: body-page index is missing ${page}`)
    }

    const firstLine = readFileSync(join(chapterPath, page), 'utf8').split(/\r?\n/, 1)[0]
    const expectedNumber = Number.parseInt(numberedPage[1], 10)
    if (!firstLine.startsWith(`# ${chapterCode}.${expectedNumber} `)) {
      findings.push(`${chapterPath}/${page}: H1 must start with "# ${chapterCode}.${expectedNumber} "`)
    }
  }

  const codeReadme = join('code', chapterDirectory, 'README.md')
  if (!existsSync(codeReadme)) {
    findings.push(`${codeReadme}: chapter code README is missing`)
  } else {
    const expectedReturnLink = `../../${landingPage}`
    if (!readFileSync(codeReadme, 'utf8').includes(expectedReturnLink)) {
      findings.push(`${codeReadme}: missing return link to ${expectedReturnLink}`)
    }
  }

  if (!codeIndex.includes(codeReadme)) {
    findings.push(`${codeIndexPath}: missing canonical code README link for ${codeReadme}`)
  }
}

for (const moduleName of ['model', 'engine', 'cuda', 'multimodal']) {
  const codeReadme = join('code', moduleName, 'README.md')
  if (!existsSync(codeReadme)) {
    findings.push(`${codeReadme}: shared module code README is missing`)
  } else if (!codeIndex.includes(codeReadme)) {
    findings.push(`${codeIndexPath}: missing canonical code README link for ${codeReadme}`)
  }
}

const extensionsRoot = 'source/extensions'
if (existsSync(extensionsRoot)) {
  for (const extension of readdirSync(extensionsRoot, { withFileTypes: true })) {
    if (!extension.isDirectory()) continue

    const extensionPath = join(extensionsRoot, extension.name)
    for (const page of readdirSync(extensionPath).filter((file) => file.endsWith('.md'))) {
      const route = `/extensions/${extension.name}/${page.replace(/\.md$/, '')}`
      if (!sidebarConfig.includes(`link: '${route}'`)) {
        findings.push(`${extensionPath}/${page}: extension page is missing from the Chinese sidebar`)
      }
    }
  }
}

if (findings.length > 0) {
  console.error('Documentation structure check failed:')
  for (const finding of findings) console.error(`- ${finding}`)
  process.exit(1)
}

console.log(`Documentation structure check passed: ${checkedFiles} Markdown files checked.`)
