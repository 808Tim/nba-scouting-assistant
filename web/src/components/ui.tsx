// Small building blocks shared by the screens.
import type { ReactNode } from 'react'

export function Section({ title, note, action, children, className = '' }: {
  title: string
  note?: ReactNode
  action?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <section className={`panel p-5 sm:p-6 ${className}`}>
      <header className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="font-display text-2xl font-bold leading-tight">{title}</h2>
          {note && <p className="mt-1 max-w-prose text-sm text-muted">{note}</p>}
        </div>
        {action}
      </header>
      {children}
    </section>
  )
}

/** A scoreboard number with its label underneath. */
export function Stat({ value, label, tone, size = 'lg' }: {
  value: ReactNode
  label: ReactNode
  tone?: 'good' | 'bad' | 'accent'
  size?: 'md' | 'lg' | 'xl'
}) {
  const color = tone === 'good' ? 'text-good' : tone === 'bad' ? 'text-bad' : tone === 'accent' ? 'text-ball' : 'text-ink'
  const fs = size === 'xl' ? 'text-7xl' : size === 'lg' ? 'text-5xl' : 'text-3xl'
  return (
    <div className="min-w-0">
      <div className={`scoreboard ${fs} ${color}`}>{value}</div>
      <div className="mt-1.5 text-xs text-muted">{label}</div>
    </div>
  )
}

export function Loading({ rows = 3, height = 'h-10' }: { rows?: number; height?: string }) {
  return (
    <div className="space-y-2" aria-label="Loading">
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className={`${height} animate-pulse rounded-lg bg-glass-edge/40`} />
      ))}
    </div>
  )
}

export function ErrorNote({ error }: { error: unknown }) {
  const msg = error instanceof Error ? error.message : 'The request failed.'
  return <p className="text-sm text-bad">{msg}</p>
}

const TONE = { good: 'var(--color-good)', bad: 'var(--color-bad)', none: 'var(--color-muted)' }

/**
 * A verdict as a lit indicator: a glowing lamp carrying the glyph (tick, cross or dash, so the
 * state never rests on colour alone) and the words in scoreboard type.
 */
export function Verdict({ ok, children, size = 'md', title }: {
  ok: boolean | null
  children: ReactNode
  size?: 'sm' | 'md'
  title?: string
}) {
  const c = ok === null ? TONE.none : ok ? TONE.good : TONE.bad
  const sm = size === 'sm'
  return (
    <span
      title={title}
      className={`inline-flex items-center rounded-[10px] font-display font-semibold leading-none tracking-[0.02em] ${
        sm ? 'gap-2 py-1 pr-2.5 pl-1 text-[15px]' : 'gap-2.5 py-1.5 pr-3.5 pl-1.5 text-lg'
      }`}
      style={{
        color: c,
        background: `linear-gradient(90deg, color-mix(in oklab, ${c} 16%, transparent), color-mix(in oklab, ${c} 4%, transparent))`,
        boxShadow: `inset 0 0 0 1px color-mix(in oklab, ${c} 28%, transparent), inset 0 1px 0 rgb(255 255 255 / 0.06)`,
      }}
    >
      <span
        className={`grid shrink-0 place-items-center rounded-[7px] text-arena ${sm ? 'h-5 w-5' : 'h-6 w-6'}`}
        style={{ background: c, boxShadow: `0 0 14px -2px ${c}, inset 0 1px 0 rgb(255 255 255 / 0.35)` }}
      >
        <svg width={sm ? 11 : 12} height={sm ? 11 : 12} viewBox="0 0 12 12" aria-hidden>
          {ok === null ? (
            <path d="M3 6h6" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
          ) : ok ? (
            <path d="M2 6.5 4.8 9 10 3" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
          ) : (
            <path d="M3 3l6 6M9 3 3 9" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
          )}
        </svg>
      </span>
      {children}
    </span>
  )
}

/** Tooltip body for recharts: <Tooltip content={<ChartTooltip ... />} />. */
export function ChartTooltip({ active, payload, label, title, rows }: {
  active?: boolean
  payload?: { payload: Record<string, unknown> }[]
  label?: string | number
  title?: (label: string | number | undefined, p: Record<string, unknown>) => ReactNode
  rows: (p: Record<string, unknown>) => { name: string; value: string; color?: string }[]
}) {
  if (!active || !payload?.length) return null
  const p = payload[0].payload
  return (
    <div className="rounded-lg border border-glass-edge bg-arena/95 px-3 py-2 text-xs shadow-xl">
      <div className="mb-1 font-medium text-ink">{title ? title(label, p) : label}</div>
      {rows(p).map((r) => (
        <div key={r.name} className="flex items-center justify-between gap-4">
          <span className="flex items-center gap-1.5 text-muted">
            {r.color && <span className="h-2 w-2 rounded-sm" style={{ background: r.color }} />}
            {r.name}
          </span>
          <span className="text-ink tabular-nums">{r.value}</span>
        </div>
      ))}
    </div>
  )
}
