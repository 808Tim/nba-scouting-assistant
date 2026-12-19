// Charts shared by the Player, Compare and Draft screens (recharts).
// Rules (dataviz skill): one axis per chart, 2px lines, recessive grid, hover tooltip on every chart,
// legend + direct labels when there are two series, text in text colours.
import { useId } from 'react'
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  LabelList,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { Card, SimYear } from '../../api/types'
import { ChartTooltip } from '../../components/ui'
import { SERIES, axis } from '../../lib/chartTheme'
import { useTheme } from '../../lib/theme'
import { age, money, num, pct, signed } from '../../lib/format'

const REPLACEMENT_BPM = -2

const grid = <CartesianGrid stroke="var(--color-glass-edge)" strokeOpacity={0.45} vertical={false} />

// Look: "soft glow". Fills fade towards the axis, lines carry a faint glow (CSS classes glow-a/glow-b
// in index.css), the latest season is the brightest bar, and the last value is written next to it.
const MAPLE = 'var(--color-maple)'
const lineCursor = { stroke: 'color-mix(in oklab, var(--color-fg) 22%, transparent)', strokeWidth: 1 }
const barCursor = { fill: 'color-mix(in oklab, var(--color-fg) 4%, transparent)', radius: 6 }

/** Unique ids for this chart's gradients (several charts share a page). */
function useIds<const K extends string>(...names: K[]): Record<K, string> {
  const base = useId().replace(/[^a-zA-Z0-9]/g, '')
  return Object.fromEntries(names.map((n) => [n, `${n}-${base}`])) as Record<K, string>
}

/** Vertical gradient: `top` opacity at the top of the shape, `bottom` at its foot. */
function Fade({ id, color, top, bottom }: { id: string; color: string; top: number; bottom: number }) {
  return (
    <linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stopColor={color} stopOpacity={top} />
      <stop offset="100%" stopColor={color} stopOpacity={bottom} />
    </linearGradient>
  )
}

/** Bar fills: ordinary seasons, the latest one, and the bar under the pointer. */
function BarFades({ ids }: { ids: { bar: string; last: string; hot: string } }) {
  // Dark: maple bars glow and fade into the night. Light: a fade into white reads as washed-out
  // beige, so past seasons are quiet slate and the latest season is the one orange bar.
  const light = useTheme() === 'light'
  return (
    <defs>
      {light ? (
        <>
          <Fade id={ids.bar} color="#b9c2ce" top={0.9} bottom={0.7} />
          <Fade id={ids.last} color="var(--color-ball)" top={1} bottom={0.85} />
          <Fade id={ids.hot} color="color-mix(in oklab, var(--color-ball) 85%, #000)" top={1} bottom={0.9} />
        </>
      ) : (
        <>
          <Fade id={ids.bar} color={MAPLE} top={0.7} bottom={0.14} />
          <Fade id={ids.last} color={MAPLE} top={1} bottom={0.35} />
          <Fade id={ids.hot} color="color-mix(in oklab, var(--color-maple) 70%, #fff)" top={1} bottom={0.45} />
        </>
      )}
    </defs>
  )
}

/** A value written above the last point or bar of a series. */
const lastValue = (count: number, show: (v: number) => string) =>
  (props: { x?: number | string; y?: number | string; width?: number | string; index?: number; value?: unknown }) =>
    props.index === count - 1 && typeof props.value === 'number' ? (
      <text
        x={Number(props.x ?? 0) + Number(props.width ?? 0) / 2}
        y={Number(props.y ?? 0) - 10}
        textAnchor="middle"
        fill="var(--color-ink)"
        fontSize={12}
        fontWeight={600}
      >
        {show(props.value)}
      </text>
    ) : (
      <g />
    )

/** BPM by season, with the replacement level as a reference. */
export function CareerBpmChart({ career }: { career: Card[] }) {
  const data = career.map((c) => ({ ...c, label: c.season_str }))
  const ids = useIds('area')
  return (
    <ResponsiveContainer width="100%" height={240}>
      <ComposedChart data={data} margin={{ top: 22, right: 24, bottom: 0, left: -12 }}>
        <defs>
          <Fade id={ids.area} color={SERIES[0]} top={0.32} bottom={0} />
        </defs>
        {grid}
        <XAxis dataKey="label" {...axis} interval="preserveStartEnd" minTickGap={18} />
        <YAxis {...axis} axisLine={false} tickFormatter={(v: number) => signed(v, 0)} domain={[(m: number) => 2 * Math.floor((Math.min(m, REPLACEMENT_BPM) - 1) / 2), (m: number) => 2 * Math.ceil((m + 1) / 2)]} allowDecimals={false} />
        <ReferenceLine y={REPLACEMENT_BPM} stroke="var(--color-muted)" strokeDasharray="4 4" label={{ value: 'replacement level', fill: 'var(--color-muted)', fontSize: 11, position: 'insideBottomRight' }} />
        <ReferenceLine y={0} stroke="var(--color-glass-edge)" />
        <Tooltip
          cursor={lineCursor}
          content={
            <ChartTooltip
              rows={(p) => [
                { name: 'Team', value: String(p.team ?? '—') },
                { name: 'Age', value: age(p.age as number) },
                { name: 'BPM', value: signed(p.bpm as number) },
                { name: 'Points per game', value: num(p.ppg as number) },
                { name: 'Games', value: num(p.gp as number, 0) },
              ]}
            />
          }
        />
        <Area type="monotone" dataKey="bpm" stroke="none" fill={`url(#${ids.area})`} baseValue="dataMin" isAnimationActive={false} tooltipType="none" />
        <Line
          type="monotone"
          dataKey="bpm"
          className="glow-a"
          stroke={SERIES[0]}
          strokeWidth={2}
          dot={{ r: 3, fill: SERIES[0], stroke: 'var(--color-glass)', strokeWidth: 2 }}
          activeDot={{ r: 6, fill: SERIES[0], stroke: 'var(--color-arena)', strokeWidth: 3 }}
          label={lastValue(data.length, (v) => signed(v))}
          isAnimationActive={false}
        />
      </ComposedChart>
    </ResponsiveContainer>
  )
}

/** Salary by season (USD), one bar per season. */
export function CareerSalaryChart({ career }: { career: Card[] }) {
  const ids = useIds('bar', 'last', 'hot')
  const data = career.filter((c) => c.salary != null).map((c) => ({ ...c, label: c.season_str }))
  if (!data.length) return <p className="text-sm text-muted">No salary records for this player.</p>
  const ticks = niceTicks(Math.max(...data.map((d) => d.salary ?? 0)))
  return (
    <ResponsiveContainer width="100%" height={250}>
      <BarChart data={data} margin={{ top: 26, right: 16, bottom: 0, left: -6 }}>
        <BarFades ids={ids} />
        {grid}
        <XAxis dataKey="label" {...axis} interval="preserveStartEnd" minTickGap={18} />
        <YAxis {...axis} axisLine={false} ticks={ticks} domain={[0, ticks[ticks.length - 1]]} tickFormatter={(v: number) => `$${Math.round(v / 1e6)}M`} />
        <Tooltip
          cursor={barCursor}
          content={
            <ChartTooltip
              rows={(p) => [
                { name: 'Salary', value: money(p.salary as number) },
                { name: 'Share of the cap', value: pct(p.salary_share as number, 1) },
              ]}
            />
          }
        />
        <Bar dataKey="salary" radius={[5, 5, 0, 0]} maxBarSize={30} activeBar={{ fill: `url(#${ids.hot})` }} isAnimationActive={false}>
          {data.map((d, i) => (
            <Cell key={d.season} fill={`url(#${i === data.length - 1 ? ids.last : ids.bar})`} />
          ))}
          <LabelList dataKey="salary" content={lastValue(data.length, (v) => money(v))} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

/** Draft scenarios: median BPM by year with the 10th-90th percentile band of similar draftees.
 *  `labels` replaces "Year n" (e.g. with seasons); `actual` adds the player's real BPM as dots in the text colour. */
export function SimFanChart({ years, height = 280, labels, actual }: {
  years: SimYear[]
  height?: number
  labels?: string[]
  actual?: (number | null)[]
}) {
  const data = years.map((y, i) => ({
    ...y,
    band: [y.bpm_p10, y.bpm_p90],
    label: labels?.[i] ?? `Year ${y.year}`,
    actual: actual?.[i] ?? null,
  }))
  const hasActual = data.some((d) => d.actual != null)
  const ids = useIds('band')
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={data} margin={{ top: 22, right: 24, bottom: 0, left: -12 }}>
        <defs>
          <Fade id={ids.band} color={SERIES[0]} top={0.3} bottom={0.06} />
        </defs>
        {grid}
        <XAxis dataKey="label" {...axis} />
        <YAxis {...axis} axisLine={false} tickFormatter={(v: number) => signed(v, 0)} />
        <ReferenceLine y={REPLACEMENT_BPM} stroke="var(--color-muted)" strokeDasharray="4 4" label={{ value: 'replacement level', fill: 'var(--color-muted)', fontSize: 11, position: 'insideBottomRight' }} />
        <Tooltip
          cursor={lineCursor}
          content={
            <ChartTooltip
              rows={(p) => [
                ...(p.actual != null ? [{ name: 'His real BPM', value: signed(p.actual as number), color: 'var(--color-ink)' }] : []),
                { name: 'Best case (90th pct)', value: signed(p.bpm_p90 as number) },
                { name: 'Typical (median)', value: signed(p.bpm_p50 as number), color: SERIES[0] },
                { name: 'Bad case (10th pct)', value: signed(p.bpm_p10 as number) },
                { name: 'Minutes (median)', value: num(p.min_p50 as number, 0) },
                { name: 'Fair salary', value: money(p.fair_usd as number) },
              ]}
            />
          }
        />
        <Area dataKey="band" type="monotone" stroke={SERIES[0]} strokeOpacity={0.25} strokeWidth={1} fill={`url(#${ids.band})`} isAnimationActive={false} />
        <Line
          dataKey="bpm_p50"
          type="monotone"
          className="glow-a"
          stroke={SERIES[0]}
          strokeWidth={2}
          dot={{ r: 3.5, fill: SERIES[0], stroke: 'var(--color-glass)', strokeWidth: 2 }}
          activeDot={{ r: 6, fill: SERIES[0], stroke: 'var(--color-arena)', strokeWidth: 3 }}
          label={lastValue(data.length, (v) => signed(v))}
          isAnimationActive={false}
        />
        {hasActual && (
          <Line dataKey="actual" stroke="var(--color-ink)" strokeWidth={1.5} strokeDasharray="2 4" connectNulls={false} dot={{ r: 5, fill: 'var(--color-ink)', stroke: 'var(--color-arena)', strokeWidth: 2 }} isAnimationActive={false} />
        )}
      </ComposedChart>
    </ResponsiveContainer>
  )
}

/** Projected fair salary per year (bars) with the player's real salary where it exists (dots). */
export function SimSalaryChart({ years, labels, actual, height = 220 }: {
  years: SimYear[]
  labels?: string[]
  actual?: (number | null)[]
  height?: number
}) {
  const data = years.map((y, i) => ({ ...y, label: labels?.[i] ?? `Year ${y.year}`, actual: actual?.[i] ?? null }))
  const ticks = niceTicks(Math.max(...data.map((d) => Math.max(d.fair_usd ?? 0, d.actual ?? 0))))
  const ids = useIds('bar', 'last', 'hot')
  const light = useTheme() === 'light'
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={data} margin={{ top: 10, right: 20, bottom: 0, left: -6 }}>
        <BarFades ids={ids} />
        {grid}
        <XAxis dataKey="label" {...axis} />
        <YAxis {...axis} axisLine={false} ticks={ticks} domain={[0, ticks[ticks.length - 1]]} tickFormatter={(v: number) => `$${Math.round(v / 1e6)}M`} />
        <Tooltip
          cursor={barCursor}
          content={
            <ChartTooltip
              rows={(p) => [
                { name: 'Fair salary (typical)', value: money(p.fair_usd as number), color: 'var(--color-maple)' },
                { name: 'Share of the cap', value: pct(p.salary_share_p50 as number, 1) },
                ...(p.actual != null ? [{ name: 'His real salary', value: money(p.actual as number), color: 'var(--color-ink)' }] : []),
              ]}
            />
          }
        />
        <Bar dataKey="fair_usd" fill={`url(#${light ? ids.last : ids.bar})`} radius={[5, 5, 0, 0]} maxBarSize={40} activeBar={{ fill: `url(#${ids.hot})` }} isAnimationActive={false} />
        <Line dataKey="actual" stroke="none" dot={{ r: 5, fill: 'var(--color-ink)', stroke: 'var(--color-arena)', strokeWidth: 2 }} isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  )
}

/** Two careers aligned by age: who was better at the same point of his career. */
export function CompareByAgeChart({ a, b }: { a: { name: string; career: Card[] }; b: { name: string; career: Card[] } }) {
  const byAge = new Map<number, { age: number; a?: number | null; b?: number | null }>()
  for (const [key, p] of [['a', a], ['b', b]] as const) {
    for (const c of p.career) {
      if (c.age == null) continue
      const ag = Math.floor(c.age)
      const row = byAge.get(ag) ?? { age: ag }
      row[key] = c.bpm
      byAge.set(ag, row)
    }
  }
  const data = [...byAge.values()].sort((x, y) => x.age - y.age)
  const lastA = [...data].reverse().find((d) => d.a != null)
  const lastB = [...data].reverse().find((d) => d.b != null)
  // Direct label at the last point of each line: the surname, next to a swatch of its colour.
  const endLabel = (name: string, color: string, at?: { age: number }) => (props: { x?: number | string; y?: number | string; index?: number }) =>
    at && data[props.index ?? -1]?.age === at.age ? (
      <text x={Number(props.x ?? 0) + 8} y={Number(props.y ?? 0) + 4} fill="var(--color-ink)" fontSize={12}>
        <tspan fill={color}>●</tspan> {name.split(' ').slice(-1)[0]}
      </text>
    ) : (
      <g />
    )

  return (
    <ResponsiveContainer width="100%" height={280}>
      <LineChart data={data} margin={{ top: 12, right: 80, bottom: 4, left: -12 }}>
        {grid}
        <XAxis dataKey="age" {...axis} label={{ value: 'age', fill: 'var(--color-muted)', fontSize: 11, position: 'insideBottomRight', offset: -2 }} />
        <YAxis {...axis} axisLine={false} tickFormatter={(v: number) => signed(v, 0)} />
        <ReferenceLine y={0} stroke="var(--color-glass-edge)" />
        <Tooltip
          cursor={lineCursor}
          content={
            <ChartTooltip
              title={(l) => `Age ${l}`}
              rows={(p) => [
                { name: a.name, value: signed(p.a as number), color: SERIES[0] },
                { name: b.name, value: signed(p.b as number), color: SERIES[1] },
              ]}
            />
          }
        />
        <Line dataKey="a" name={a.name} type="monotone" className="glow-a" stroke={SERIES[0]} strokeWidth={2} connectNulls dot={{ r: 3, fill: SERIES[0], stroke: 'var(--color-glass)', strokeWidth: 2 }} activeDot={{ r: 6, fill: SERIES[0], stroke: 'var(--color-arena)', strokeWidth: 3 }} label={endLabel(a.name, SERIES[0], lastA)} isAnimationActive={false} />
        <Line dataKey="b" name={b.name} type="monotone" className="glow-b" stroke={SERIES[1]} strokeWidth={2} connectNulls dot={{ r: 3, fill: SERIES[1], stroke: 'var(--color-glass)', strokeWidth: 2 }} activeDot={{ r: 6, fill: SERIES[1], stroke: 'var(--color-arena)', strokeWidth: 3 }} label={endLabel(b.name, SERIES[1], lastB)} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  )
}

/** 0 and 3-5 round steps (1, 2, 2.5 or 5 x 10^k) covering max. */
function niceTicks(max: number): number[] {
  if (max <= 0) return [0]
  const raw = max / 4
  const mag = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((st) => st >= raw)!
  const out: number[] = []
  for (let v = 0; v < max + step; v += step) out.push(v)
  return out
}
