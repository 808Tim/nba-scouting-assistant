import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import type { Fact } from '../../api/types'

/** A player named in the answer; `id` is null for historical players (draft analogs). */
export type Person = { name: string; id: number | null }

type Tone = 'good' | 'bad'

// Verdict words, coloured by what they mean for the team asking. Longest phrases first, so
// "DON'T TAKE" wins over "TAKE" and "not justified" over "justified".
const VERDICTS: [string, Tone][] = [
  ["don['’]t take", 'bad'],
  ['not worth (?:the|his) (?:pick|money|contract|deal)', 'bad'],
  ['not justified', 'bad'],
  ['unjustified', 'bad'],
  ['overpaid', 'bad'],
  ['above (?:his )?fair(?: salary| value)?', 'bad'],
  ['below replacement(?: level)?', 'bad'],
  ['worth (?:the|his) (?:pick|money|contract|deal)', 'good'],
  ['justified', 'good'],
  ['underpaid', 'good'],
  ['below (?:his )?fair(?: salary| value)?', 'good'],
  ['bargain', 'good'],
  ['take', 'good'],
]
const VERDICT_RX = VERDICTS.map(([p]) => p).join('|')
const toneOf = (word: string): Tone => VERDICTS.find(([p]) => new RegExp(`^(?:${p})$`, 'i').test(word))![1]

/** The answer with every checked number marked (hover: the fact it came from, which is how the
 *  verifier becomes visible), players' names bold and linked, and verdict words coloured. */
export default function AnswerText({ text, facts, people = [] }: { text: string; facts: Fact[]; people?: Person[] }) {
  const body = text
    .split('\n')
    .filter((l) => !l.startsWith('Understood:'))
    .map((l) => l.trim())
    .filter(Boolean)

  const byDisplay = new Map<string, Fact[]>()
  for (const f of facts) {
    if (f.unit === 'text' || !/\d/.test(f.display)) continue
    byDisplay.set(f.display, [...(byDisplay.get(f.display) ?? []), f])
  }
  const byName = new Map<string, number | null>()
  for (const p of people) if (p.name && !(byName.get(p.name) != null)) byName.set(p.name, p.id)

  const longestFirst = (xs: string[]) => xs.sort((a, b) => b.length - a.length).map(escape).join('|')
  const parts = [
    byName.size ? `(?<name>\\b(?:${longestFirst([...byName.keys()])})(?![\\w]))` : '',
    // a verdict word only in capitals when it is "TAKE" (the simulator's call), any case otherwise
    `(?<verdict>\\b(?:DON['’]T TAKE|TAKE|${VERDICT_RX.replace(/\|?take$/, '')})\\b)`,
    byDisplay.size ? `(?<num>(?<![\\d.])(?:${longestFirst([...byDisplay.keys()])})(?![\\d]))` : '',
  ].filter(Boolean)
  const rx = new RegExp(parts.join('|'), 'gi')

  const mark = (line: string): ReactNode[] => {
    const out: ReactNode[] = []
    let last = 0
    for (const m of line.matchAll(rx)) {
      const i = m.index ?? 0
      const g = m.groups ?? {}
      const hit = m[0]
      let node: ReactNode = null
      if (g.num && byDisplay.has(hit)) node = <Checked key={i} display={hit} facts={byDisplay.get(hit)!} />
      else if (g.name && byName.has(hit)) node = <Name key={i} name={hit} id={byName.get(hit) ?? null} />
      else if (g.verdict && (hit.toLowerCase() !== 'take' || hit === 'TAKE')) node = <Verdict key={i} word={hit} tone={toneOf(hit)} />
      if (!node) continue // case-insensitive near-miss (a lower-case "take", another number): leave as text
      if (i > last) out.push(line.slice(last, i))
      out.push(node)
      last = i + hit.length
    }
    if (last < line.length) out.push(line.slice(last))
    return out
  }

  const items: ReactNode[] = []
  let list: ReactNode[] = []
  let ordered = false
  const flush = () => {
    if (!list.length) return
    const cls = 'my-3 space-y-1.5 pl-5 marker:text-muted'
    items.push(ordered ? <ol key={items.length} className={`${cls} list-decimal`}>{list}</ol> : <ul key={items.length} className={`${cls} list-disc`}>{list}</ul>)
    list = []
  }
  body.forEach((line, i) => {
    const num = line.match(/^\d+\.\s+(.*)$/)
    const dash = line.match(/^[-•]\s+(.*)$/)
    if (num || dash) {
      if (list.length && ordered !== Boolean(num)) flush()
      ordered = Boolean(num)
      list.push(<li key={i}>{mark((num ?? dash)![1])}</li>)
    } else {
      flush()
      items.push(<p key={i} className="my-2">{mark(line)}</p>)
    }
  })
  flush()

  return <div className="max-w-[68ch] text-[15px] leading-relaxed text-ink/95">{items}</div>
}

function Name({ name, id }: { name: string; id: number | null }) {
  if (id == null) return <span className="font-semibold text-ink">{name}</span>
  return (
    <Link to={`/player/${id}`} className="font-semibold text-ink underline decoration-fg/20 underline-offset-[3px] transition-colors hover:text-ball hover:decoration-ball">
      {name}
    </Link>
  )
}

function Verdict({ word, tone }: { word: string; tone: Tone }) {
  return (
    <span className={`rounded-[5px] px-1 py-px font-semibold ${tone === 'good' ? 'bg-good/12 text-good' : 'bg-bad/12 text-bad'}`}>{word}</span>
  )
}

function Checked({ display, facts }: { display: string; facts: Fact[] }) {
  const f = facts[0]
  const label = f ? `${f.player ? `${f.player}: ` : ''}${f.label}` : 'checked number'
  return (
    <span className="group relative inline-block">
      <span tabIndex={0} className="cursor-help rounded-sm border-b border-dotted border-good/70 font-medium text-ink tabular-nums outline-none focus-visible:bg-good/15">
        {display}
      </span>
      <span
        role="tooltip"
        className="pointer-events-none absolute bottom-full left-1/2 z-20 mb-2 w-max max-w-64 -translate-x-1/2 rounded-lg border border-glass-edge bg-arena px-3 py-2 text-xs text-ink opacity-0 shadow-xl transition-opacity group-hover:opacity-100 group-focus-within:opacity-100"
      >
        <span className="block text-good">Matches the data</span>
        <span className="block text-muted">{label}</span>
      </span>
    </span>
  )
}

function escape(s: string) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}
