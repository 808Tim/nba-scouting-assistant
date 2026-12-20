// Career simulator (P1): a real player from his draft slot, or a made-up draft prospect.
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api } from '../api/client'
import type { PlayerProfile, SimulateResult } from '../api/types'
import PlayerAvatar from '../components/PlayerAvatar'
import { PlayerPicker } from '../components/PlayerSearch'
import TeamLogo from '../components/TeamLogo'
import { ErrorNote, Loading, Section, Stat, Verdict } from '../components/ui'
import { SimFanChart, SimSalaryChart } from '../features/charts/Charts'
import { age, money, num, pct, seasonStr, signed } from '../lib/format'

const DEFAULT_PLAYER = 1642843 // Cooper Flagg: a rookie, so most of the five years are still ahead
const LIVE_SEASON = 2026

export default function SimulatorPage() {
  const [params, setParams] = useSearchParams()
  const mode = params.get('mode') === 'prospect' ? 'prospect' : 'player'
  const playerId = Number(params.get('player') ?? DEFAULT_PLAYER)
  const health = useQuery({ queryKey: ['health'], queryFn: api.health })
  const stub = health.data?.models.p1?.stub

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
            Five seasons from the draft: how good he is likely to be, how much he should earn, and whether he was worth the
            pick. Built from what players drafted in a similar spot, at a similar age and with a similar style became.
          </p>
        </div>
        <div role="tablist" aria-label="What to simulate" className="glass flex rounded-chip p-1">
          {([['player', 'A player'], ['prospect', 'A draft prospect']] as const).map(([m, label]) => (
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

      {stub && (
        <p className="glass rounded-xl px-4 py-2.5 text-sm text-muted">
          Baseline model: the scenarios depend on the draft slot and age only. The full simulator also matches playing
          style and adjusts for each player's forecast, so results will differ from player to player.
        </p>
      )}

      {mode === 'player' ? <PlayerMode id={playerId} onPick={(id) => set({ player: String(id) })} /> : <ProspectMode />}
    </div>
  )
}

// ---------------------------------------------------------------- a real player

function PlayerMode({ id, onPick }: { id: number; onPick: (id: number) => void }) {
  const profile = useQuery({ queryKey: ['player', id], queryFn: () => api.player(id) })
  const sim = useQuery({ queryKey: ['simulate', id], queryFn: () => api.simulatePlayer(id), retry: false })
  const p = profile.data
  const simData = sim.data
  // The heavy blocks mount one per frame (see useStaged): all at once they blocked the page ~120 ms.
  const stage = useStaged(3, simData)
  const draftYear = p?.draft_year ?? null

  // Year k after the draft is the season that starts in draft_year + k - 1.
  const seasons = simData && draftYear ? simData.years.map((y) => draftYear + y.year - 1) : undefined
  const bySeason = new Map(p?.career.map((c) => [c.season, c]) ?? [])
  const actualBpm = seasons?.map((s) => bySeason.get(s)?.bpm ?? null)
  const actualPay = seasons?.map((s) => bySeason.get(s)?.salary ?? null)
  const labels = seasons?.map((s) => seasonStr(s))
  const ahead = seasons?.filter((s) => s >= LIVE_SEASON).length ?? 0

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-5 lg:grid-cols-[340px_minmax(0,1fr)]">
      <section className="panel space-y-5 self-start p-6">
        <PlayerPicker onPick={(h) => onPick(h.player_id)} placeholder="Simulate another player" />
        {profile.isLoading && <Loading rows={2} height="h-16" />}
        {p && <PlayerCard p={p} />}
        {simData && <Summary r={simData} />}
        {p && !p.draft_pick && <p className="text-sm text-muted">He was not drafted, so there is no draft slot to simulate from.</p>}
      </section>

      <div className="min-w-0 space-y-5">
        {sim.isLoading && <Loading rows={1} height="h-80" />}
        {sim.isError && (
          <Section title="No simulation" note="This player has no draft slot in the data, or no similar draftees.">
            <p className="text-sm text-muted">Pick a player drafted since 2000, or simulate a prospect.</p>
          </Section>
        )}
        {simData && (
          <>
            <Section
              title="Box plus-minus by season"
              note={
                ahead > 0
                  ? `Seasons from ${seasonStr(LIVE_SEASON)} on are still ahead: the band shows what is likely. The round dots are his real seasons so far.`
                  : 'All five seasons are played: the round dots show how his real career compares with the projection.'
              }
              action={<Legend actual={actualBpm?.some((v) => v != null) ?? false} />}
            >
              {stage >= 1 ? <SimFanChart years={simData.years} labels={labels} actual={actualBpm} /> : <div className="h-[280px]" />}
            </Section>
            <Section title="Salary path" note="Fair salary for the typical outcome, at today's cap. The round dots are his real salary.">
              {stage >= 2 ? <SimSalaryChart years={simData.years} labels={labels} actual={actualPay} /> : <div className="h-[220px]" />}
            </Section>
            {stage >= 3 && (
              <>
                <YearTable r={simData} labels={labels} />
                <Analogs r={simData} />
              </>
            )}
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
        <div className="text-sm text-muted">
          {p.draft_pick ? `Drafted ${p.draft_year}, pick ${p.draft_pick}` : p.draft_year ? `Undrafted, ${p.draft_year}` : 'Draft unknown'}
        </div>
      </div>
    </div>
  )
}

function Legend({ actual }: { actual: boolean }) {
  return (
    <div className="flex flex-wrap gap-4 text-xs text-muted">
      <span className="flex items-center gap-1.5"><span className="h-0.5 w-4 bg-[var(--color-up)]" />typical</span>
      <span className="flex items-center gap-1.5"><span className="h-2.5 w-4 rounded-sm bg-[var(--color-up)]/25" />10th to 90th percentile</span>
      {actual && <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-ink" />his real seasons</span>}
    </div>
  )
}

function Summary({ r }: { r: SimulateResult }) {
  const take = r.verdict === 'TAKE'
  return (
    <div className="space-y-4 border-t border-fg/10 pt-5">
      <div className="flex items-center gap-3">
        <span className={`scoreboard text-5xl ${take ? 'text-good' : 'text-bad'}`}>{take ? 'Take' : 'Pass'}</span>
        <Verdict ok={take}>{take ? 'Worth the pick' : 'Too risky'}</Verdict>
      </div>
      <div className="grid grid-cols-2 gap-4">
        <Stat size="md" value={num(r.value_per_dollar, 2)} label="value per dollar (1 = paid for his play)" tone="accent" />
        <Stat size="md" value={pct(r.share_below_repl_y3)} label="of similar draftees below replacement in year 3" />
      </div>
      <p className="text-xs text-muted">
        Take = typical value per dollar of at least 1 and fewer than 30% of similar draftees below replacement level in
        year 3.
      </p>
    </div>
  )
}

function YearTable({ r, labels }: { r: SimulateResult; labels?: string[] }) {
  return (
    <Section title="Year by year" note="Typical outcome with the bad and best case of box plus-minus.">
      <div className="overflow-x-auto">
        <table className="w-full min-w-[520px] text-sm">
          <thead>
            <tr className="text-xs text-muted">
              <th className="pb-2 text-left font-normal">Season</th>
              <th className="pb-2 text-right font-normal">BPM, bad case</th>
              <th className="pb-2 text-right font-normal">BPM, typical</th>
              <th className="pb-2 text-right font-normal">BPM, best case</th>
              <th className="pb-2 text-right font-normal">Minutes</th>
              <th className="pb-2 text-right font-normal">Fair salary</th>
            </tr>
          </thead>
          <tbody>
            {r.years.map((y, i) => (
              <tr key={y.year} className="border-t border-fg/8">
                <td className="py-2">{labels?.[i] ?? `Year ${y.year}`}</td>
                <td className="py-2 text-right tabular-nums text-ink/75">{signed(y.bpm_p10)}</td>
                <td className="py-2 text-right font-semibold tabular-nums">{signed(y.bpm_p50)}</td>
                <td className="py-2 text-right tabular-nums text-ink/75">{signed(y.bpm_p90)}</td>
                <td className="py-2 text-right tabular-nums">{num(y.min_p50, 0)}</td>
                <td className="py-2 text-right tabular-nums">{money(y.fair_usd)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  )
}

function Analogs({ r }: { r: SimulateResult }) {
  return (
    <Section title="Similar draftees" note={`The ${r.analogs.length} players the scenarios are built from.`}>
      <ul className="flex flex-wrap gap-2">
        {r.analogs.map((a) => (
          <li key={a.bref_id} className="glass rounded-chip px-3 py-1 text-sm">
            {a.name ?? a.bref_id} <span className="text-muted tabular-nums">{a.draft_year}</span>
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

// ---------------------------------------------------------------- a made-up prospect

function useDebounced<T>(value: T, ms = 250): T {
  const [v, setV] = useState(value)
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms)
    return () => clearTimeout(t)
  }, [value, ms])
  return v
}

function ProspectMode() {
  const [pick, setPick] = useState(5)
  const [ageAt, setAgeAt] = useState(19.5)
  const dPick = useDebounced(pick)
  const dAge = useDebounced(ageAt)
  const q = useQuery({
    queryKey: ['simulate', 'profile', dPick, dAge],
    queryFn: () => api.simulate(dPick, dAge),
    placeholderData: keepPreviousData,
  })
  const d = q.data

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-5 lg:grid-cols-[340px_minmax(0,1fr)]">
      <section className="panel space-y-8 self-start p-6">
        <Slider label="Draft pick" value={pick} min={1} max={60} step={1} onChange={setPick}
          display={<span className="scoreboard text-8xl text-ball">#{pick}</span>}
          hint={pick <= 14 ? 'Lottery' : pick <= 30 ? 'First round' : 'Second round'} />
        <Slider label="Age at the draft" value={ageAt} min={18} max={25} step={0.5} onChange={setAgeAt}
          display={<span className="scoreboard text-6xl">{ageAt.toFixed(1)}</span>} hint="years" />
        {d && <Summary r={d} />}
      </section>
      <div className="min-w-0 space-y-5">
        <Section title="Box plus-minus, five seasons" note="The line is the typical career; the band runs from a bad case (10th percentile) to a best case (90th)." action={<Legend actual={false} />}>
          {q.isLoading && <Loading rows={1} height="h-72" />}
          {q.isError && <ErrorNote error={q.error} />}
          {d && <div className={q.isFetching ? 'opacity-60' : ''}><SimFanChart years={d.years} /></div>}
        </Section>
        {d && (
          <Section title="Salary path" note="Fair salary for the typical outcome, at today's cap.">
            <SimSalaryChart years={d.years} />
          </Section>
        )}
        {d && <Analogs r={d} />}
      </div>
    </div>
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
