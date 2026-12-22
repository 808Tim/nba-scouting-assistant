// The structured part under an answer: the players it is about, as rows you can click,
// or the one or two numbers the question was really asking for.
import { Link } from 'react-router-dom'
import type { AskAnswer, Card, Driver, ForecastResult, PickResult, SearchRow } from '../../api/types'
import PlayerAvatar from '../../components/PlayerAvatar'
import TeamLogo from '../../components/TeamLogo'
import { age, money, num, pct, seasonStr, signed, signedMoney } from '../../lib/format'
import { ROLE_STATS } from '../../lib/roles'
import DriverBars from './DriverBars'

type Tables = AskAnswer['tables']

export default function AnswerExtras({ answer }: { answer: AskAnswer }) {
  const t = answer.tables as Tables
  const drivers = Object.values(answer.drivers ?? {})[0] as Driver[] | undefined
  const unit = t.salary ? 'share' : 'bpm'

  return (
    <>
      {t.players && <PlayerRows rows={t.players as unknown as SearchRow[]} />}
      {t.similar && <SimilarRows rows={t.similar as unknown as (Card & { sim: number })[]} />}
      {t.potential && <PotentialStats row={t.potential[0] as unknown as { bpm_t2: number; p_starter: number; player: Card }} />}
      {t.salary && <SalaryStats row={t.salary[0] as unknown as { usd: number; actual: number | null; gap: number | null; share: number }} />}
      {t.forecast && <ForecastYears f={t.forecast[0] as unknown as ForecastResult} />}
      {t.pick && <PickStats d={t.pick[0] as unknown as PickResult} />}
      {drivers && drivers.length > 0 && <DriverBars drivers={drivers} unit={unit} />}
    </>
  )
}

function PlayerLink({ c, children }: { c: Pick<Card, 'player_id' | 'name' | 'team' | 'team_id'>; children?: React.ReactNode }) {
  return (
    <Link to={`/player/${c.player_id}`} className="flex min-w-0 items-center gap-3 hover:text-ball">
      <PlayerAvatar id={c.player_id} name={c.name} size={36} />
      <span className="min-w-0">
        <span className="block truncate font-medium">{c.name}</span>
        <span className="flex items-center gap-1.5 text-xs text-muted">
          <TeamLogo teamId={c.team_id} team={c.team} size={14} />
          {c.team}
          {children}
        </span>
      </span>
    </Link>
  )
}

const th = 'px-2 pb-2 text-right text-xs font-normal text-muted'
const td = 'px-2 py-2 text-right tabular-nums'

function PlayerRows({ rows }: { rows: SearchRow[] }) {
  return (
    <div className="-mx-2 mt-4 overflow-x-auto">
      <table className="w-full min-w-[560px] text-sm">
        <thead>
          <tr>
            <th className={`${th} text-left`}>Player</th>
            <th className={th}>Age</th>
            <th className={th}>Value index</th>
            <th className={th}>BPM in 2 yrs</th>
            <th className={th}>Fair salary</th>
            <th className={th}>Salary</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.player_id} className="border-t border-glass-edge/60">
              <td className="px-2 py-2"><PlayerLink c={r} /></td>
              <td className={td}>{age(r.age)}</td>
              <td className={`${td} font-display text-lg font-bold text-ball`}>{num(r.vi, 2)}</td>
              <td className={td}>{num(r.bpm_t2)}</td>
              <td className={td}>{money(r.fair_usd)}</td>
              <td className={td}>{money(r.salary)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function SimilarRows({ rows }: { rows: (Card & { sim: number })[] }) {
  return (
    <ul className="mt-4 divide-y divide-glass-edge/60">
      {rows.map((r) => (
        <li key={r.player_id} className="flex items-center gap-4 py-2.5 text-sm">
          <span className="min-w-0 flex-1"><PlayerLink c={r} /></span>
          <span className="hidden w-32 sm:block" title={`similarity ${num(r.sim, 2)}`}>
            <span className="block h-1.5 rounded-full bg-glass-edge">
              <span className="block h-full rounded-full bg-ball" style={{ width: `${Math.max(0, r.sim) * 100}%` }} />
            </span>
          </span>
          <span className="w-12 text-right tabular-nums">{num(r.sim, 2)}</span>
          <span className="w-20 text-right text-muted tabular-nums">{money(r.salary)}</span>
        </li>
      ))}
    </ul>
  )
}

function Stat({ value, label, tone }: { value: string; label: string; tone?: 'good' | 'bad' }) {
  return (
    <div className="min-w-32">
      <div className={`scoreboard text-5xl ${tone === 'good' ? 'text-good' : tone === 'bad' ? 'text-bad' : 'text-ink'}`}>{value}</div>
      <div className="mt-1 text-xs text-muted">{label}</div>
    </div>
  )
}

function PotentialStats({ row }: { row: { bpm_t2: number; p_starter: number; player: Card } }) {
  return (
    <div className="mt-5 flex flex-wrap gap-x-10 gap-y-4">
      <Stat value={signed(row.bpm_t2)} label="BPM in two seasons" />
      <Stat value={pct(row.p_starter)} label="chance to be a starter" />
      <Stat value={signed(row.player.bpm)} label="BPM this season" />
    </div>
  )
}

function SalaryStats({ row }: { row: { usd: number; actual: number | null; gap: number | null; share: number } }) {
  const max = Math.max(row.usd, row.actual ?? 0, 1)
  const gap = row.actual != null ? row.actual - row.usd : null
  return (
    <div className="mt-5 space-y-3">
      <SalaryBar label="Fair salary" value={row.usd} max={max} color="var(--color-maple)" />
      {row.actual != null && <SalaryBar label="Actual salary" value={row.actual} max={max} color="var(--color-ink)" />}
      {gap != null && (
        <p className="text-sm text-muted">
          Paid <span className="text-ink tabular-nums">{signedMoney(gap)}</span> {gap >= 0 ? 'above' : 'below'} the model's fair price ({pct(row.share, 1)} of the cap).
        </p>
      )}
    </div>
  )
}

function SalaryBar({ label, value, max, color }: { label: string; value: number; max: number; color: string }) {
  return (
    <div className="grid grid-cols-[7rem_1fr_5rem] items-center gap-3 text-sm">
      <span className="text-muted">{label}</span>
      <span className="h-3 rounded-r bg-glass-edge/50">
        <span className="block h-full rounded-r" style={{ width: `${(value / max) * 100}%`, background: color }} />
      </span>
      <span className="text-right tabular-nums">{money(value)}</span>
    </div>
  )
}

function ForecastYears({ f }: { f: ForecastResult }) {
  if (f.years.length === 0) return null
  const stats = ROLE_STATS[f.role]
  return (
    <div className="mt-5 grid grid-cols-5 gap-2 text-center">
      {f.years.map((y) => (
        <div key={y.year} className="rounded-xl border border-glass-edge/70 px-2 py-3">
          <div className="text-xs text-muted">{seasonStr(y.season)}</div>
          <div className="scoreboard mt-1 text-3xl">{signed(y.bpm[1])}</div>
          <div className="text-[11px] text-muted">BPM</div>
          <div className="mt-1.5 text-[11px] tabular-nums">{pct(y.p_in_league)} still plays</div>
          <div className="mt-0.5 text-[11px] text-muted tabular-nums">
            {stats.slice(0, 2).map((s) => `${s.short} ${s.signed ? signed(y[s.key][1]) : num(y[s.key][1], s.digits)}`).join(' · ')}
          </div>
        </div>
      ))}
    </div>
  )
}

function PickStats({ d }: { d: PickResult }) {
  return (
    <div className="mt-5 grid grid-cols-2 gap-5 sm:grid-cols-4">
      <Stat value={pct(d.p_in_league_y3)} label="still in the NBA in year 3" />
      <Stat value={pct(d.p_rotation)} label="rotation players" />
      <Stat value={pct(d.p_starter)} label="starters" />
      <Stat value={signed(d.bpm_y3[1])} label="typical BPM in year 3" />
    </div>
  )
}
