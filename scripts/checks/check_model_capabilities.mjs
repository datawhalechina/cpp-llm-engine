#!/usr/bin/env node
// Ensure every declared model capability has a valid state and inspectable evidence.
import fs from 'node:fs'
import path from 'node:path'

const repoRoot = process.cwd()
const manifestPath = path.join(repoRoot, 'code/testing/model_capabilities.json')
const docsPath = path.join(repoRoot, 'source/reference/model_support.md')
const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'))
const modelSupport = fs.readFileSync(docsPath, 'utf8')
const findings = []
const modelIds = new Set()
const states = new Set(manifest.allowed_states ?? [])
const capabilities = manifest.capability_order ?? []
const stateLabels = {
  verified: '已验证',
  partial: '部分完成',
  planned: '规划',
  not_applicable: '不适用',
}
const capabilityLabels = {
  external_baseline: '外部基线',
  loader: '加载',
  cpu_model_generation: 'CPU 生成',
  cpu_batch_serving: 'CPU 批处理与服务',
  cuda_model_generation: 'CUDA 生成',
  cuda_batch_serving: 'CUDA 批处理与服务',
}
const supportRows = modelSupport.split(/\r?\n/)
  .filter((line) => line.trim().startsWith('|'))
  .map((line) => line.trim().split('|').slice(1, -1).map((cell) => cell.trim()))

if (manifest.schema_version !== 1) findings.push('unsupported schema_version')
if (states.size === 0) findings.push('allowed_states must be non-empty')
if (capabilities.length === 0) findings.push('capability_order must be non-empty')
const expectedHeader = ['模型', ...capabilities.map((name) => capabilityLabels[name])]
if (supportRows.filter((row) => JSON.stringify(row) === JSON.stringify(expectedHeader)).length !== 1) {
  findings.push('documentation capability header must match capability_order')
}

for (const model of manifest.models ?? []) {
  if (!model.id || !model.name || !model.family) {
    findings.push(`${model.id ?? '<unknown>'}: id, name, and family are required`)
    continue
  }
  if (modelIds.has(model.id)) findings.push(`${model.id}: duplicate model id`)
  modelIds.add(model.id)
  if (!modelSupport.includes(model.name)) {
    findings.push(`${model.id}: name is missing from source/reference/model_support.md`)
  }
  const rowMarker = `<a id="model-${model.id}"></a>`
  const matchingRows = supportRows.filter((row) => row[0].startsWith(rowMarker))
  const supportRow = matchingRows[0]
  if (matchingRows.length !== 1 || supportRow.length !== capabilities.length + 1) {
    findings.push(`${model.id}: documentation requires one six-stage row with anchor '${rowMarker}'`)
  }

  for (const capability of capabilities) {
    const entry = model.capabilities?.[capability]
    if (!entry) {
      findings.push(`${model.id}: missing capability '${capability}'`)
      continue
    }
    if (!states.has(entry.state)) {
      findings.push(`${model.id}/${capability}: unknown state '${entry.state}'`)
    }
    const column = capabilities.indexOf(capability) + 1
    if (supportRow && supportRow[column] !== stateLabels[entry.state]) {
      findings.push(`${model.id}/${capability}: documentation state '${supportRow[column]}' differs from manifest '${entry.state}'`)
    }
    if (!Array.isArray(entry.evidence)) {
      findings.push(`${model.id}/${capability}: evidence must be an array`)
      continue
    }
    if (['verified', 'partial'].includes(entry.state) && entry.evidence.length === 0) {
      findings.push(`${model.id}/${capability}: ${entry.state} requires evidence`)
    }
    if (['partial', 'planned'].includes(entry.state) && !entry.gap) {
      findings.push(`${model.id}/${capability}: ${entry.state} requires a gap description`)
    }
    for (const evidence of entry.evidence) {
      if (path.isAbsolute(evidence) || evidence.includes('..')) {
        findings.push(`${model.id}/${capability}: invalid evidence path '${evidence}'`)
      } else if (!fs.existsSync(path.join(repoRoot, evidence))) {
        findings.push(`${model.id}/${capability}: evidence does not exist '${evidence}'`)
      }
    }
  }

  for (const capability of Object.keys(model.capabilities ?? {})) {
    if (!capabilities.includes(capability)) {
      findings.push(`${model.id}: undeclared capability '${capability}'`)
    }
  }
}

if (findings.length > 0) {
  console.error('Model capability check failed:')
  for (const finding of findings) console.error(`- ${finding}`)
  process.exit(1)
}

console.log(
  `Model capability check passed: ${modelIds.size} models, ` +
  `${capabilities.length} capability stages`,
)
