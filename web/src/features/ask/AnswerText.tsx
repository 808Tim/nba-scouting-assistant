import type { ReactNode } from 'react'
import type { Fact } from '../../api/types'

/** The answer with every checked number marked. Hovering a number shows the fact it came from:
 *  this is how the verifier becomes visible to the user. */
export default function AnswerText({ text, facts }: { text: string; facts: Fact[] }) {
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
  const keys = [...byDisplay.keys()].sort((a, b) => b.length - a.length).map(escape)
  const rx = keys.length ? new RegExp(`(?<![\\d.])(${keys.join('|')})(?![\\d])`, 'g') : null

  const mark = (line: string): ReactNode[] => {
    if (!rx) return [line]
    const out: ReactNode[] = []
    let last = 0
    for (const m of line.matchAll(rx)) {
      const i = m.index ?? 0
      if (i > last) out.push(line.slice(last, i))
      const fs = byDisplay.get(m[0]) ?? []
      out.push(<Checked key={i} display={m[0]} facts={fs} />)
      last = i + m[0].length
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
