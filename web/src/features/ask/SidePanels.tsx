import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { api } from '../../api/client'
import type { SearchParams, SearchRow } from '../../api/types'
import PlayerAvatar from '../../components/PlayerAvatar'
import TeamLogo from '../../components/TeamLogo'
import { age, money, num, signed } from '../../lib/format'

type Metric = (r: SearchRow) => { value: string; hint: string }

function Shortlist({ title, note, params, metric }: { title: string; note: string; params: SearchParams; metric: Metric }) {
  const { data, isLoading, isError } = useQuery({ queryKey: ['search', params], queryFn: () => api.search(params) })
  return (
    <section className="panel p-4">
      <h2 className="font-display text-xl font-bold">{title}</h2>
      <p className="mt-0.5 text-xs text-muted">{note}</p>
      {isError && <p className="mt-3 text-sm text-bad">The data service is not responding. Start the API and reload.</p>}
      <ol className="mt-3 space-y-1">
        {isLoading &&
          Array.from({ length: 5 }, (_, i) => <li key={i} className="h-11 animate-pulse rounded-lg bg-glass-edge/40" />)}
        {data?.players.map((r) => {
          const m = metric(r)
          return (
            <li key={r.player_id}>
              <Link to={`/player/${r.player_id}`} className="-mx-2 flex items-center gap-3 rounded-lg px-2 py-1.5 hover:bg-glass-edge/40">
                <PlayerAvatar id={r.player_id} name={r.name} size={34} />
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm font-medium">{r.name}</span>
                  <span className="flex items-center gap-1.5 text-xs text-muted">
                    <TeamLogo teamId={r.team_id} team={r.team} size={13} />
                    {r.team}, {age(r.age)}
                  </span>
                </span>
                <span className="text-right">
                  <span className="scoreboard block text-2xl text-ink">{m.value}</span>
                  <span className="block text-[10px] text-muted">{m.hint}</span>
                </span>
              </Link>
            </li>
          )
        })}
      </ol>
    </section>
  )
}

export function BestValue() {
  return (
    <Shortlist
      title="Best value now"
      note="Production per dollar, this season"
      params={{ sort: 'value', limit: 5 }}
      metric={(r) => ({ value: num(r.vi, 1), hint: 'value index' })}
    />
  )
}

export function RisingYoung() {
  return (
    <Shortlist
      title="Rising young"
      note="Age 23 or under, by predicted BPM in two seasons"
      params={{ sort: 'potential', age_max: 23, limit: 5 }}
      metric={(r) => ({ value: signed(r.bpm_t2), hint: 'BPM in 2 yrs' })}
    />
  )
}

export function Underpaid() {
  return (
    <Shortlist
      title="Underpaid"
      note="Biggest gap between fair and actual salary"
      params={{ sort: 'fair_gap', limit: 5 }}
      metric={(r) => ({ value: money(r.gap_usd == null ? null : -r.gap_usd), hint: 'below fair' })}
    />
  )
}

const MODEL_NAMES: Record<string, string> = {
  m1: 'Similar players',
  m2: 'Potential',
  m3: 'Fair salary',
  m4: 'Value index',
  shap: 'Explanations',
  p1: 'Draft simulator',
  p2: 'Contract check',
}

export function DataStatus() {
  const { data, isError } = useQuery({ queryKey: ['health'], queryFn: api.health })
  return (
    <section className="panel p-4">
      <h2 className="font-display text-xl font-bold">Data</h2>
      {isError && <p className="mt-2 text-sm text-bad">API offline</p>}
      {data && (
        <>
          <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-sm">
            <dt className="text-muted">Live season</dt>
            <dd className="text-right tabular-nums">{data.live_season}</dd>
            <dt className="text-muted">History</dt>
            <dd className="text-right tabular-nums">
              {data.data_seasons[0]} to {data.data_seasons[1]}
            </dd>
          </dl>
          <ul className="mt-3 space-y-1 text-sm">
            {Object.entries(data.models).map(([k, m]) => (
              <li key={k} className="flex items-center justify-between">
                <span className="text-ink/90">{MODEL_NAMES[k] ?? k}</span>
                <span className={`flex items-center gap-1.5 text-xs ${m.stub ? 'text-muted' : 'text-good'}`}>
                  <span className={`h-1.5 w-1.5 rounded-full ${m.stub ? 'bg-muted' : 'bg-good'}`} />
                  {m.stub ? 'baseline' : 'trained'}
                </span>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  )
}
