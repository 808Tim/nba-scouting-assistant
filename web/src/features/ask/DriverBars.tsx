import type { Driver } from '../../api/types'
import { signed, words } from '../../lib/format'

type Unit = 'bpm' | 'share'

/** SHAP contributions as a diverging bar chart: up = raises the prediction, down = lowers it.
 *  Every bar carries its signed value as text, so colour is never the only cue. */
export default function DriverBars({ drivers, unit, title }: { drivers: Driver[]; unit: Unit; title?: string }) {
  if (!drivers.length) return null
  const max = Math.max(...drivers.map((d) => Math.abs(d.phi)), 1e-9)
  const fmt = (phi: number) => (unit === 'share' ? `${signed(phi * 100, 1)} pp of cap` : `${signed(phi, 1)} BPM`)

  return (
    <figure className="mt-5">
      <figcaption className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-sm font-medium text-ink">{title ?? 'What moved the prediction'}</span>
        <span className="flex gap-3 text-xs text-muted">
          <Legend color="var(--color-up)" label="raises it" />
          <Legend color="var(--color-down)" label="lowers it" />
        </span>
      </figcaption>
      <ul className="space-y-2">
        {drivers.map((d) => {
          const w = (Math.abs(d.phi) / max) * 50
          const up = d.phi >= 0
          return (
            <li
              key={d.group}
              className="group grid grid-cols-[7.5rem_1fr_7.5rem] items-center gap-3 text-sm"
              title={`${words(d.group)}: feature value ${d.value}, effect ${fmt(d.phi)}`}
            >
              <span className="truncate text-ink/90 capitalize">{words(d.group)}</span>
              <span className="relative h-3">
                <span className="absolute inset-y-0 left-1/2 w-px bg-glass-edge" aria-hidden />
                <span
                  className="absolute inset-y-0 transition-[filter] group-hover:brightness-125"
                  style={{
                    background: up ? 'var(--color-up)' : 'var(--color-down)',
                    width: `${w}%`,
                    left: up ? '50%' : `${50 - w}%`,
                    borderRadius: up ? '0 4px 4px 0' : '4px 0 0 4px',
                  }}
                />
              </span>
              <span className="text-right text-muted tabular-nums">{fmt(d.phi)}</span>
            </li>
          )
        })}
      </ul>
    </figure>
  )
}

function Legend({ color, label }: { color: string; label: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className="h-2.5 w-2.5 rounded-sm" style={{ background: color }} />
      {label}
    </span>
  )
}
