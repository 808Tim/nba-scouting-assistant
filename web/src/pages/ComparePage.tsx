import { useQueries, useQuery } from '@tanstack/react-query'
import { Link, useSearchParams } from 'react-router-dom'
import { api, headshotUrl } from '../api/client'
import type { PlayerProfile, PotentialResult, SalaryResult, SearchRow } from '../api/types'
import { PlayerPicker } from '../components/PlayerSearch'
import TeamLogo from '../components/TeamLogo'
import { Section } from '../components/ui'
import { CompareByAgeChart } from '../features/charts/Charts'
import { SERIES, SERIES_HEX } from '../lib/chartTheme'
import { useTheme } from '../lib/theme'
import { age, money, num, pct, signed } from '../lib/format'
import { teamColor } from '../lib/teams'

type Side = { profile?: PlayerProfile; potential?: PotentialResult; salary?: SalaryResult; row?: SearchRow }

type Metric = {
  label: string
  get: (s: Side) => number | null | undefined
  show: (v: number | null | undefined) => string
  better?: 'high' | 'low' // no winner mark when absent (e.g. salary: cheaper is not "better")
}

const METRICS: Metric[] = [
  { label: 'Points per game', get: (s) => s.profile?.current.ppg, show: (v) => num(v), better: 'high' },
  { label: 'Rebounds per game', get: (s) => s.profile?.current.rpg, show: (v) => num(v), better: 'high' },
  { label: 'Assists per game', get: (s) => s.profile?.current.apg, show: (v) => num(v), better: 'high' },
  { label: 'Minutes per game', get: (s) => s.profile?.current.mpg, show: (v) => num(v), better: 'high' },
  { label: 'BPM this season', get: (s) => s.profile?.current.bpm, show: (v) => signed(v), better: 'high' },
  { label: 'BPM in two seasons', get: (s) => s.potential?.bpm_t2, show: (v) => signed(v), better: 'high' },
  { label: 'Chance to start', get: (s) => s.potential?.p_starter, show: (v) => pct(v), better: 'high' },
  { label: 'Value index', get: (s) => s.row?.vi, show: (v) => num(v, 2), better: 'high' },
  { label: 'Fair salary', get: (s) => s.salary?.usd, show: (v) => money(v) },
  { label: 'Actual salary', get: (s) => s.profile?.current.salary, show: (v) => money(v) },
  { label: 'Age', get: (s) => s.profile?.current.age, show: (v) => age(v) },
]

/** Which side is better on this metric, or null (a tie, missing data, or no "better"). */
function winner(m: Metric, a: Side, b: Side): 'a' | 'b' | null {
  const va = m.get(a)
  const vb = m.get(b)
  if (!m.better || va == null || vb == null || va === vb) return null
  return (va > vb) === (m.better === 'high') ? 'a' : 'b'
}

function useSide(id: number | null): { side: Side; loading: boolean } {
  const enabled = id != null
  const [profile, potential, salary] = useQueries({
    queries: [
      { queryKey: ['player', id], queryFn: () => api.player(id!), enabled },
      { queryKey: ['potential', id], queryFn: () => api.potential(id!), enabled, retry: false },
      { queryKey: ['salary', id], queryFn: () => api.salary(id!), enabled, retry: false },
    ],
  })
  return {
    side: { profile: profile.data, potential: potential.data, salary: salary.data },
    loading: enabled && profile.isLoading,
  }
}

export default function ComparePage() {
  const [params, setParams] = useSearchParams()
  const a = params.get('a') ? Number(params.get('a')) : null
  const b = params.get('b') ? Number(params.get('b')) : null
  const setId = (key: 'a' | 'b', id: number | null) => {
    const next = new URLSearchParams(params)
    if (id == null) next.delete(key)
    else next.set(key, String(id))
    setParams(next, { replace: true })
  }

  const A = useSide(a)
  const B = useSide(b)
  // Value index lives in the season table; the same query is cached by the Players screen.
  const table = useQuery({ queryKey: ['search', { sort: 'value', limit: 600 }], queryFn: () => api.search({ sort: 'value', limit: 600 }), enabled: a != null || b != null })
  const rowOf = (id: number | null) => table.data?.players.find((r) => r.player_id === id)
  const sa: Side = { ...A.side, row: rowOf(a) }
  const sb: Side = { ...B.side, row: rowOf(b) }
  const both = sa.profile && sb.profile

  return (
    <div className="space-y-5">
      <h1 className="sr-only">Compare two players</h1>
      <FaceOff a={sa} b={sb} loadingA={A.loading} loadingB={B.loading} onPick={setId} />

      {both && (
        <>
          <Section title="Head to head" note={`${sa.profile!.current.season_str} season. The better value in each row is marked; salaries are shown without a winner.`}>
            <ul className="divide-y divide-glass-edge/50">
              {METRICS.map((m) => (
                <TapeRow key={m.label} m={m} a={sa} b={sb} />
              ))}
            </ul>
          </Section>
          <Section
            title="Careers by age"
            note="Box plus-minus at each age, so a young player is compared with the other at the same point of his career."
            action={
              <div className="flex gap-4 text-sm">
                <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: SERIES[0] }} />{sa.profile!.name}</span>
                <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: SERIES[1] }} />{sb.profile!.name}</span>
              </div>
            }
          >
            <CompareByAgeChart a={sa.profile!} b={sb.profile!} />
          </Section>
        </>
      )}
      {!both && !A.loading && !B.loading && (
        <p className="px-1 text-sm text-muted">
          Pick a player on each side. You can also tick two rows on the{' '}
          <Link to="/players" className="text-ball hover:underline">Players</Link> screen and compare them from there.
        </p>
      )}
    </div>
  )
}

/** The broadcast face-off: two halves in team colours, the metric count in the middle. */
function FaceOff({ a, b, loadingA, loadingB, onPick }: {
  a: Side
  b: Side
  loadingA: boolean
  loadingB: boolean
  onPick: (key: 'a' | 'b', id: number | null) => void
}) {
  const ca = teamColor(a.profile?.current.team, SERIES_HEX[0])
  let cb = teamColor(b.profile?.current.team, SERIES_HEX[1])
  if (a.profile && b.profile && cb === ca) cb = SERIES_HEX[1] // teammates: keep the halves apart
  const both = a.profile && b.profile
  const wins = { a: 0, b: 0 }
  if (both) for (const m of METRICS) {
    const w = winner(m, a, b)
    if (w) wins[w]++
  }
  return (
    <section className="relative overflow-hidden rounded-[22px] border border-fg/8 bg-[var(--stage)] shadow-[var(--stage-shadow)]">
      <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <Half side={a} color={ca} series={SERIES[0]} loading={loadingA} onPick={(id) => onPick('a', id)} align="left" />
        <Half side={b} color={cb} series={SERIES[1]} loading={loadingB} onPick={(id) => onPick('b', id)} align="right" />
      </div>
      {/* the seam between the halves */}
      <div className="pointer-events-none absolute inset-y-0 left-1/2 w-px -translate-x-1/2 bg-gradient-to-b from-transparent via-fg/25 to-transparent" />
      <Scoreboard a={both ? wins.a : null} b={both ? wins.b : null} total={METRICS.filter((m) => m.better).length} />
    </section>
  )
}

function Half({ side, color, series, loading, onPick, align }: {
  side: Side
  color: string
  series: string
  loading: boolean
  onPick: (id: number | null) => void
  align: 'left' | 'right'
}) {
  const p = side.profile
  const right = align === 'right'
  const light = useTheme() === 'light'
  return (
    <div className={`relative flex min-h-[360px] min-w-0 flex-col sm:min-h-[440px] ${right ? 'items-end text-right' : ''}`}>
      {/* team colour rising from the outer bottom corner, plus faint broadcast scan lines */}
      <div
        className="absolute inset-0 transition-[background] duration-700"
        style={{
          background: `radial-gradient(120% 95% at ${right ? '100%' : '0%'} 100%, ${color}${p ? (light ? '73' : 'b3') : '26'} 0%, ${color}${p ? (light ? '26' : '3d') : '0d'} 45%, transparent 75%)`,
        }}
      />
      <div className="absolute inset-0 opacity-[0.07] [background:repeating-linear-gradient(0deg,var(--color-fg)_0_1px,transparent_1px_4px)] [[data-theme=light]_&]:opacity-[0.035]" />
      {p && (
        <span
          aria-hidden
          className={`scoreboard pointer-events-none absolute top-4 text-[clamp(5rem,14vw,12rem)] text-fg/[0.06] ${right ? 'left-6' : 'right-6'}`}
        >
          {p.current.team}
        </span>
      )}

      {p && (
        <div className={`relative z-30 w-full max-w-64 p-4 sm:p-6 ${right ? 'self-end' : ''}`}>
          <PlayerPicker onPick={(h) => onPick(h.player_id)} placeholder="Change player" />
        </div>
      )}

      {/* the photo, shoulders up, standing on the bottom edge and facing the middle */}
      <div className={`absolute bottom-0 h-[74%] w-[min(100%,30rem)] ${right ? 'right-0 sm:right-[6%]' : 'left-0 sm:left-[6%]'}`}>
        {loading && <div className="h-full w-full animate-pulse rounded-t-full bg-fg/5" />}
        {p ? (
          <img
            key={p.player_id}
            src={headshotUrl(p.player_id)}
            alt=""
            className={`h-full w-full object-contain object-bottom drop-shadow-[0_10px_30px_rgb(0_0_0/0.6)] [[data-theme=light]_&]:drop-shadow-[0_10px_24px_rgb(30_40_60/0.25)] ${right ? '-scale-x-100' : ''}`}
          />
        ) : (
          !loading && <Silhouette flip={right} />
        )}
      </div>

      {/* name plate */}
      <div className="relative z-10 mt-auto w-full bg-gradient-to-t from-[var(--stage)] via-[color-mix(in_oklab,var(--stage)_85%,transparent)] to-transparent px-4 pt-16 pb-5 sm:px-6">
        {p ? (
          <>
            <Link
              to={`/player/${p.player_id}`}
              className="scoreboard inline-block pb-1 text-3xl leading-[1.02] [overflow-wrap:anywhere] hover:text-ball sm:text-5xl"
            >
              {p.name}
            </Link>
            <div className={`mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-ink/75 ${right ? 'justify-end' : ''}`}>
              <TeamLogo teamId={p.current.team_id} team={p.current.team} size={18} />
              <span>{p.current.team}</span>
              <span className="text-muted">{p.position}, {age(p.current.age)}</span>
            </div>
            {/* the colour this player has in the bars and the chart below */}
            <div className={`mt-3 h-1 w-16 rounded-full ${right ? 'ml-auto' : ''}`} style={{ background: series }} />
          </>
        ) : (
          !loading && (
            <PlayerPicker
              up
              onPick={(h) => onPick(h.player_id)}
              placeholder={right ? 'Pick the second player' : 'Pick the first player'}
              className={`max-w-80 ${right ? 'ml-auto' : ''}`}
            />
          )
        )}
      </div>
    </div>
  )
}

/** Wins per side over the metrics that have a better direction. */
function Scoreboard({ a, b, total }: { a: number | null; b: number | null; total: number }) {
  const ready = a != null && b != null
  return (
    <div className="pointer-events-none absolute top-1/2 left-1/2 z-20 -translate-x-1/2 -translate-y-[60%] text-center">
      <div className="rounded-2xl border border-fg/10 bg-[color-mix(in_oklab,var(--stage)_75%,transparent)] px-4 py-3 shadow-[0_12px_40px_-8px_rgb(0_0_0/0.9),inset_0_1px_0_rgb(255_255_255/0.08)] [[data-theme=light]_&]:shadow-[0_12px_30px_-10px_rgb(30_40_60/0.3)] backdrop-blur-md sm:px-6 sm:py-4">
        {ready ? (
          <>
            <div className="scoreboard flex items-center gap-2 text-5xl tabular-nums sm:gap-3 sm:text-7xl" aria-label={`Metrics won: ${a} to ${b}`}>
              <span className={a >= b ? 'text-ink' : 'text-ink/45'}>{a}</span>
              <span className="text-3xl text-ball sm:text-5xl">:</span>
              <span className={b >= a ? 'text-ink' : 'text-ink/45'}>{b}</span>
            </div>
            <div className="mt-1.5 text-xs text-muted">metrics won of {total}</div>
          </>
        ) : (
          <div className="scoreboard text-4xl text-muted sm:text-6xl">vs</div>
        )}
      </div>
    </div>
  )
}

/** Empty slot: a head-and-shoulders outline where the photo will be. */
function Silhouette({ flip }: { flip: boolean }) {
  return (
    <svg viewBox="0 0 260 200" className={`h-full w-full ${flip ? '-scale-x-100' : ''}`} aria-hidden preserveAspectRatio="xMidYMax meet">
      <defs>
        <linearGradient id="sil" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="var(--color-fg)" stopOpacity="0.14" />
          <stop offset="1" stopColor="var(--color-fg)" stopOpacity="0.03" />
        </linearGradient>
      </defs>
      <path
        d="M130 22c-24 0-40 19-40 45 0 17 7 32 18 40l-4 14c-40 8-66 26-74 79h200c-8-53-34-71-74-79l-4-14c11-8 18-23 18-40 0-26-16-45-40-45Z"
        fill="url(#sil)"
        stroke="var(--color-fg)"
        strokeOpacity="0.18"
        strokeDasharray="4 5"
      />
    </svg>
  )
}

function TapeRow({ m, a, b }: { m: Metric; a: Side; b: Side }) {
  const va = m.get(a)
  const vb = m.get(b)
  const max = Math.max(Math.abs(va ?? 0), Math.abs(vb ?? 0), 1e-9)
  const win = winner(m, a, b)
  const bar = (v: number | null | undefined, color: string, side: 'a' | 'b') => (
    <span className={`flex h-2 flex-1 ${side === 'a' ? 'justify-end' : ''}`}>
      <span
        className="h-full"
        style={{
          width: `${(Math.abs(v ?? 0) / max) * 100}%`,
          background: color,
          opacity: win && win !== side ? 0.45 : 1,
          borderRadius: side === 'a' ? '4px 0 0 4px' : '0 4px 4px 0',
        }}
      />
    </span>
  )
  return (
    <li className="grid grid-cols-[4.5rem_minmax(0,1fr)_auto_minmax(0,1fr)_4.5rem] items-center gap-3 py-2.5 sm:grid-cols-[6rem_minmax(0,1fr)_11rem_minmax(0,1fr)_6rem]">
      <span className={`text-right tabular-nums ${win === 'a' ? 'font-semibold text-ink' : 'text-ink/75'}`}>
        {win === 'a' && <span className="mr-1 text-xs text-good" aria-label="better">▲</span>}
        {m.show(va)}
      </span>
      {bar(va, SERIES[0], 'a')}
      <span className="text-center text-xs text-muted sm:text-sm">{m.label}</span>
      {bar(vb, SERIES[1], 'b')}
      <span className={`tabular-nums ${win === 'b' ? 'font-semibold text-ink' : 'text-ink/75'}`}>
        {m.show(vb)}
        {win === 'b' && <span className="ml-1 text-xs text-good" aria-label="better">▲</span>}
      </span>
    </li>
  )
}
