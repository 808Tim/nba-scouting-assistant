// Simulator: a current player's next five seasons (career forecast), or what a draft pick usually becomes.
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api } from '../api/client'
import type { ForecastResult, PickResult, PickYear, PlayerProfile, Triple } from '../api/types'
import PlayerAvatar from '../components/PlayerAvatar'
import { PlayerPicker } from '../components/PlayerSearch'
import TeamLogo from '../components/TeamLogo'
import { ErrorNote, Loading, Section, Stat } from '../components/ui'
import { FanChart, ForecastFanChart } from '../features/charts/Charts'
import { age, money, num, pct, seasonStr, signed } from '../lib/format'
import { forecastStats } from '../lib/roles'
import SpecialtyBadge from '../components/SpecialtyBadge'

const DEFAULT_PLAYER = 1642843 // Cooper Flagg: a rookie, the whole forecast is ahead of him
const MAX_AGE = 40

const FLAG_NOTES: Record<string, string> = {
  few_analogs: 'Few comparable players at his age, so the ranges are wide.',
  few_survivors: 'In some seasons fewer than 5 comparable players still had a regular role: treat those numbers as rough.',
  low_minutes: 'He has played few minutes so far, so his current numbers are noisy.',
}

export default function SimulatorPage() {
  const [params, setParams] = useSearchParams()
  const mode = params.get('mode') === 'pick' || params.get('mode') === 'prospect' ? 'pick' : 'player'
  const playerId = Number(params.get('player') ?? DEFAULT_PLAYER)

  const set = (patch: Record<string, string | null>) => {
    const next = new URLSearchParams(params)
    for (const [k, v] of Object.entries(patch)) {
      if (v == null) next.delete(k)
      else next.set(k, v)
    }
    setParams(next, { replace: true })
  }

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="scoreboard text-6xl">Career simulator</h1>
          <p className="mt-2 max-w-prose text-muted">
            {mode === 'player'
              ? 'His next five seasons: will he still play, how good he is likely to be, and his numbers for the role he plays. Built from what players who looked like him at the same age went on to do.'
              : 'What players drafted near a pick usually became in their first five seasons, from every draft since 2000.'}
          </p>
        </div>
        <div role="tablist" aria-label="What to simulate" className="glass flex rounded-chip p-1">
          {([['player', 'A player'], ['pick', 'A draft pick']] as const).map(([m, label]) => (
            <button
              key={m}
              role="tab"
              aria-selected={mode === m}
              onClick={() => set({ mode: m === 'player' ? null : m })}
              className={`rounded-chip px-4 py-1.5 text-sm transition-colors ${mode === m ? 'bg-fg/12 text-ink ring-1 ring-fg/15' : 'text-muted hover:text-ink'}`}
            >
              {label}
            </button>
          ))}
        </div>
      </header>

      {mode === 'player' ? <PlayerMode id={playerId} onPick={(id) => set({ player: String(id) })} /> : <PickMode />}
    </div>
  )
}

// ---------------------------------------------------------------- a current player

function PlayerMode({ id, onPick }: { id: number; onPick: (id: number) => void }) {
  const profile = useQuery({ queryKey: ['player', id], queryFn: () => api.player(id) })
  const fc = useQuery({ queryKey: ['forecast', id], queryFn: () => api.forecast(id), retry: false })
  const p = profile.data
  const f = fc.data
  // The heavy blocks mount one per frame (see useStaged): all at once they blocked the page ~120 ms.
  const stage = useStaged(3, f)

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-5 lg:grid-cols-[340px_minmax(0,1fr)]">
      <section className="panel space-y-5 self-start p-6">
        <PlayerPicker onPick={(h) => onPick(h.player_id)} placeholder="Forecast another player" />
        {profile.isLoading && <Loading rows={2} height="h-16" />}
        {p && <PlayerCard p={p} />}
        {f && <NowCard f={f} />}
      </section>

      <div className="min-w-0 space-y-5">
        {fc.isLoading && <Loading rows={1} height="h-80" />}
        {fc.isError && (
          <Section title="No forecast" note="This player has no recent seasons in the data.">
            <p className="text-sm text-muted">Pick a player who has played in the last two seasons.</p>
          </Section>
        )}
        {f && f.years.length === 0 && (
          <Section title="No forecast past age 40" note={`He is ${age(f.age_now)}.`}>
            <p className="text-sm text-muted">
              Very few players stay in the league past {MAX_AGE}, so there are not enough comparable careers to forecast from.
            </p>
          </Section>
        )}
        {f && f.years.length > 0 && (
          <>
            <Section
              title="Box plus-minus, next five seasons"
              note="The dot is his level now. The line is the typical path, the band runs from a bad case (10th percentile) to a best case (90th), if he keeps a regular role."
              action={<Legend />}
            >
              {stage >= 1 ? (
                <ForecastFanChart now={f.current.bpm} nowLabel="Now" years={f.years} />
              ) : (
                <div className="h-[280px]" />
              )}
            </Section>
            {stage >= 2 && <StillPlaying f={f} />}
            {stage >= 2 && f.years.some((y) => y.salary_usd) && (
              <Section
                title="Fair salary, next five seasons"
                note="What the salary model pays for the play forecast in each season, at today's cap: his fair salary now, moved by how the forecast minutes and box plus-minus compare with now."
              >
                <FanChart
                  now={f.current.salary_usd}
                  nowName="Fair salary now"
                  points={f.years.filter((y) => y.salary_usd).map((y) => ({ label: seasonStr(y.season), t: y.salary_usd!, age: y.age, p: y.p_in_league }))}
                  fmt={(v) => money(v)}
                  axisFmt={usdAxis}
                  height={240}
                />
              </Section>
            )}
            {stage >= 3 && (
              <>
                <YearTable f={f} />
                <Analogs f={f} />
              </>
            )}
            {f.flags.filter((x) => FLAG_NOTES[x]).map((x) => (
              <p key={x} className="text-xs text-muted">{FLAG_NOTES[x]}</p>
            ))}
          </>
        )}
      </div>
    </div>
  )
}

function PlayerCard({ p }: { p: PlayerProfile }) {
  const c = p.current
  return (
    <div className="flex items-center gap-4">
      <PlayerAvatar id={p.player_id} name={p.name} size={64} />
      <div className="min-w-0">
        <Link to={`/player/${p.player_id}`} className="scoreboard block pb-0.5 text-3xl leading-[1.05] hover:text-ball">
          {p.name}
        </Link>
        <div className="mt-1 flex items-center gap-1.5 text-sm text-muted">
          <TeamLogo teamId={c.team_id} team={c.team} size={15} />
          {c.team}, age {age(c.age)}
        </div>
      </div>
    </div>
  )
}

function NowCard({ f }: { f: ForecastResult }) {
  const stats = forecastStats(f)
  return (
    <div className="space-y-4 border-t border-fg/10 pt-5">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        {f.current.archetype && <span className="glass rounded-chip px-3 py-1">{f.current.archetype}</span>}
        {f.specialty ? (
          <SpecialtyBadge s={f.specialty} className="px-3 py-1 text-xs" />
        ) : (
          <span className="glass rounded-chip px-3 py-1 text-muted">{f.role === 'defensive' ? 'Defensive role' : 'Offensive role'}</span>
        )}
      </div>
      <div className="grid grid-cols-2 gap-4">
        <Stat size="md" value={signed(f.current.bpm)} label="box plus-minus now" tone="accent" />
        <Stat size="md" value={num(f.current.mpg, 1)} label="minutes per game now" />
        {stats.map((s) => (
          <Stat key={s.key} size="md" value={s.signed ? signed(f.current[s.key]) : num(f.current[s.key], s.digits)} label={`${s.label} now`} />
        ))}
      </div>
      <div className="border-t border-fg/10 pt-4">
        <Stat size="md" value={money(f.current.salary_usd)} label="fair salary now, at today's cap" />
      </div>
    </div>
  )
}

function Legend() {
  return (
    <div className="flex flex-wrap gap-4 text-xs text-muted">
      <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-ink" />now</span>
      <span className="flex items-center gap-1.5"><span className="h-0.5 w-4 bg-[var(--color-up)]" />typical</span>
      <span className="flex items-center gap-1.5"><span className="h-2.5 w-4 rounded-sm bg-[var(--color-up)]/25" />10th to 90th percentile</span>
    </div>
  )
}

/** Chance to still play in the NBA each season: one bar per season, the share written at its end. */
function StillPlaying({ f }: { f: ForecastResult }) {
  return (
    <Section title="Chance to still play in the NBA" note="Share of comparable players who were still in the league that many seasons later.">
      <ul className="space-y-2">
        {f.years.map((y) => (
          <li key={y.year} className="grid grid-cols-[88px_minmax(0,1fr)_48px] items-center gap-3 text-sm">
            <span className="text-muted tabular-nums">{seasonStr(y.season)} <span className="text-xs">({num(y.age, 0)})</span></span>
            <span className="h-2.5 overflow-hidden rounded-full bg-fg/8">
              <span className="block h-full rounded-full bg-[var(--color-up)]" style={{ width: `${Math.round(y.p_in_league * 100)}%` }} />
            </span>
            <span className="text-right font-semibold tabular-nums">{pct(y.p_in_league)}</span>
          </li>
        ))}
      </ul>
    </Section>
  )
}

const range = (t: Triple, digits = 1, sign = false) => {
  const fmt = (v: number) => (sign ? signed(v, digits) : num(v, digits))
  return { mid: fmt(t[1]), span: `${fmt(t[0])} to ${fmt(t[2])}` }
}

function YearTable({ f }: { f: ForecastResult }) {
  const stats = forecastStats(f)
  return (
    <Section title="Season by season" note="Typical value, with the bad to best case under it. Stats assume a regular role (250+ minutes).">
      <div className="overflow-x-auto">
        <table className="w-full min-w-[620px] text-sm">
          <thead>
            <tr className="text-xs text-muted">
              <th className="pb-2 text-left font-normal">Season</th>
              <th className="pb-2 text-right font-normal">Age</th>
              <th className="pb-2 text-right font-normal">Still plays</th>
              <th className="pb-2 text-right font-normal">BPM</th>
              <th className="pb-2 text-right font-normal">MIN</th>
              {stats.map((s) => <th key={s.key} className="pb-2 text-right font-normal">{s.short}</th>)}
              <th className="pb-2 text-right font-normal">Fair salary</th>
            </tr>
          </thead>
          <tbody>
            {f.years.map((y) => (
              <tr key={y.year} className="border-t border-fg/8 align-top">
                <td className="py-2">{seasonStr(y.season)}</td>
                <td className="py-2 text-right tabular-nums">{num(y.age, 0)}</td>
                <td className="py-2 text-right tabular-nums">{pct(y.p_in_league)}</td>
                <Cell t={y.bpm} sign />
                <Cell t={y.mpg} />
                {stats.map((s) => <Cell key={s.key} t={y[s.key]} digits={s.digits} sign={s.signed} />)}
                <MoneyCell t={y.salary_usd} />
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  )
}

function Cell({ t, digits = 1, sign = false }: { t: Triple | null; digits?: number; sign?: boolean }) {
  if (!t) return <td className="py-2 text-right text-muted" title="Too few comparable players still had a regular role">-</td>
  const r = range(t, digits, sign)
  return (
    <td className="py-2 text-right tabular-nums">
      <div className="font-semibold">{r.mid}</div>
      <div className="text-[11px] text-muted">{r.span}</div>
    </td>
  )
}

function MoneyCell({ t }: { t: Triple | null }) {
  if (!t) return <td className="py-2 text-right text-muted">-</td>
  return (
    <td className="py-2 text-right tabular-nums">
      <div className="font-semibold">{money(t[1])}</div>
      <div className="text-[11px] text-muted">{money(t[0])} to {money(t[2])}</div>
    </td>
  )
}

const usdAxis = (v: number) => `$${Math.round(v / 1e6)}M`

function Analogs({ f }: { f: ForecastResult }) {
  return (
    <Section title="Comparable careers" note={`The ${f.analogs.length} players who looked most like him at the same age; the season is the one they were matched on.`}>
      <ul className="flex flex-wrap gap-2">
        {f.analogs.map((a) => (
          <li key={`${a.bref_id}-${a.season}`} className="glass rounded-chip px-3 py-1 text-sm">
            {a.name ?? a.bref_id} <span className="text-muted tabular-nums">{seasonStr(a.season)}</span>
          </li>
        ))}
      </ul>
    </Section>
  )
}

/**
 * How many of `total` heavy blocks to show: one more each frame, starting again when `key` changes.
 * Each block then mounts in its own short task instead of one long one that freezes the page.
 */
function useStaged(total: number, key: unknown): number {
  const [state, setState] = useState({ key, n: 0 })
  if (state.key !== key) setState({ key, n: 0 }) // React's "adjust state on change" pattern
  const n = state.key === key ? state.n : 0
  useEffect(() => {
    if (n >= total) return
    const id = requestAnimationFrame(() => setState((s) => ({ ...s, n: s.n + 1 })))
    return () => cancelAnimationFrame(id)
  }, [n, total])
  return n
}

// ---------------------------------------------------------------- a draft pick

function useDebounced<T>(value: T, ms = 250): T {
  const [v, setV] = useState(value)
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms)
    return () => clearTimeout(t)
  }, [value, ms])
  return v
}

function PickMode() {
  const [pick, setPick] = useState(20)
  const dPick = useDebounced(pick)
  const q = useQuery({ queryKey: ['pick', dPick], queryFn: () => api.pick(dPick), placeholderData: keepPreviousData })
  const d = q.data

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-5 lg:grid-cols-[340px_minmax(0,1fr)]">
      <section className="panel space-y-6 self-start p-6">
        <Slider label="Draft pick" value={pick} min={1} max={60} step={1} onChange={setPick}
          display={<span className="scoreboard text-8xl text-ball">#{pick}</span>}
          hint={pick <= 14 ? 'Lottery' : pick <= 30 ? 'First round' : 'Second round'} />
        <p className="text-xs text-muted">
          There is no take-or-pass verdict: a team uses its pick anyway. This shows what picks around it usually turn into, to
          set expectations.
        </p>
      </section>
      <div className={`min-w-0 space-y-5 ${q.isFetching ? 'opacity-60' : ''}`}>
        {q.isLoading && <Loading rows={2} height="h-40" />}
        {q.isError && <ErrorNote error={q.error} />}
        {d && <PickResultView d={d} />}
      </div>
    </div>
  )
}

function PickResultView({ d }: { d: PickResult }) {
  const [lo, mid, hi] = d.bpm_y3
  const sal = d.salary_share_y4_5
  return (
    <>
      <Section
        title="By the third season"
        note={`${d.n_peers} players drafted within 5 picks of #${d.pick}, drafts ${d.cohorts[0]} to ${d.cohorts[1]}${d.n_never_played ? `, ${d.n_never_played} of them never played an NBA game` : ''}.`}
      >
        <div className="grid grid-cols-3 gap-4">
          <Stat value={pct(d.p_in_league_y3)} label="still in the NBA" tone="accent" />
          <Stat value={pct(d.p_rotation)} label="rotation players (41+ games, 15+ minutes)" />
          <Stat value={pct(d.p_starter)} label="starters (started half their games)" />
        </div>
      </Section>
      <Section title="Box plus-minus in year 3" note="Under 250 minutes or out of the league counts as replacement level (-2).">
        <div className="grid grid-cols-3 gap-4">
          <Stat size="md" value={signed(lo)} label="bad case (10th percentile)" />
          <Stat size="md" value={signed(mid)} label="typical (median)" tone="accent" />
          <Stat size="md" value={signed(hi)} label="best case (90th percentile)" />
        </div>
      </Section>
      {d.years.length > 0 && <PickYears d={d} />}
      {sal && (
        <Section title="Salary in years 4 and 5" note="The contract after the rookie deal, at today's cap. Out of the league counts as no salary.">
          <div className="grid grid-cols-3 gap-4">
            {(['bad case', 'typical', 'best case'] as const).map((label, i) => (
              <Stat key={label} size="md" value={money(d.salary_usd_y4_5?.[i] ?? null)} label={`${label}, ${pct(sal[i], 1)} of the cap`} tone={i === 1 ? 'accent' : undefined} />
            ))}
          </div>
        </Section>
      )}
    </>
  )
}

/** Players drafted near the pick, season by season: still playing, level, numbers and pay. */
function PickYears({ d }: { d: PickResult }) {
  const label = (y: PickYear) => `Year ${y.year}`
  const sal = d.years.filter((y) => y.salary_usd)
  const bpm = d.years.filter((y) => y.bpm)
  return (
    <>
      <Section
        title="Box plus-minus, first five seasons"
        note="Of those who got a regular role (250+ minutes) that season: the line is the typical one, the band runs from a bad case (10th percentile) to a best case (90th). The chance to still be in the league is in the tooltip and the table."
      >
        <FanChart
          points={bpm.map((y) => ({ label: label(y), t: y.bpm!, p: y.p_in_league }))}
          pName="Still in the NBA"
          fmt={(v) => signed(v)}
          axisFmt={(v) => signed(v, 0)}
          refY={-2}
          refLabel="replacement level"
          height={240}
        />
      </Section>
      {sal.length > 0 && (
        <Section
          title="Salary, first five seasons"
          note="Each season's salary as a share of that season's cap, at today's cap. Years 1-4 are mostly the rookie scale; out of the league counts as no salary."
        >
          <FanChart
            points={sal.map((y) => ({ label: label(y), t: y.salary_usd!, p: y.p_in_league }))}
            pName="Still in the NBA"
            fmt={(v) => money(v)}
            axisFmt={usdAxis}
            height={240}
          />
        </Section>
      )}
      <Section title="Season by season" note="Typical value, with the bad to best case under it. BPM is for those with a regular role (250+ minutes); the box stats for those who played that season; salary for everyone (out of the league counts as no salary).">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[760px] text-sm">
            <thead>
              <tr className="text-xs text-muted">
                <th className="pb-2 text-left font-normal">Season</th>
                <th className="pb-2 text-right font-normal">In the NBA</th>
                <th className="pb-2 text-right font-normal">Starters</th>
                <th className="pb-2 text-right font-normal">BPM</th>
                <th className="pb-2 text-right font-normal">MIN</th>
                <th className="pb-2 text-right font-normal">PTS</th>
                <th className="pb-2 text-right font-normal">REB</th>
                <th className="pb-2 text-right font-normal">AST</th>
                <th className="pb-2 text-right font-normal">STL</th>
                <th className="pb-2 text-right font-normal">BLK</th>
                <th className="pb-2 text-right font-normal">Salary</th>
              </tr>
            </thead>
            <tbody>
              {d.years.map((y) => (
                <tr key={y.year} className="border-t border-fg/8 align-top">
                  <td className="py-2">{label(y)}</td>
                  <td className="py-2 text-right tabular-nums">{pct(y.p_in_league)}</td>
                  <td className="py-2 text-right tabular-nums">{pct(y.p_starter)}</td>
                  {y.bpm ? <Cell t={y.bpm} sign /> : <td className="py-2 text-right text-muted">-</td>}
                  {(['mpg', 'pts', 'reb', 'ast', 'stl', 'blk'] as const).map((k) => {
                    const t = y[k]
                    return t ? <Cell key={k} t={t} /> : <td key={k} className="py-2 text-right text-muted">-</td>
                  })}
                  <MoneyCell t={y.salary_usd} />
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>
    </>
  )
}

function Slider({ label, value, min, max, step, onChange, display, hint }: {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (v: number) => void
  display: React.ReactNode
  hint: string
}) {
  return (
    <label className="block">
      <span className="text-xs text-muted">{label}</span>
      <span className="mt-1 flex items-end justify-between gap-3">
        {display}
        <span className="pb-2 text-sm text-muted">{hint}</span>
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className="mt-3 w-full accent-[var(--color-ball)]" />
    </label>
  )
}
