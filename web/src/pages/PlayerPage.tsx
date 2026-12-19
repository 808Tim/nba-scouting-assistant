import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api, headshotUrl, teamLogoUrl } from '../api/client'
import type { ContractResult, PlayerProfile } from '../api/types'
import PlayerAvatar from '../components/PlayerAvatar'
import TeamLogo from '../components/TeamLogo'
import { ErrorNote, Loading, Section, Stat, Verdict } from '../components/ui'
import DriverBars from '../features/ask/DriverBars'
import { CareerBpmChart, CareerSalaryChart, SimFanChart } from '../features/charts/Charts'
import { teamColor } from '../lib/teams'
import { age, money, num, pct, seasonStr, signed, signedMoney } from '../lib/format'

export default function PlayerPage() {
  const id = Number(useParams().id)
  const profile = useQuery({ queryKey: ['player', id], queryFn: () => api.player(id), enabled: Number.isFinite(id) })

  if (profile.isLoading) return <Loading rows={4} height="h-40" />
  if (profile.isError || !profile.data) {
    return (
      <div className="panel p-8">
        <h1 className="scoreboard text-5xl">Player not found</h1>
        <p className="mt-3 text-muted">There is no player with this id in the data. Use the search at the top to find one.</p>
      </div>
    )
  }
  const p = profile.data
  return (
    <div className="space-y-5">
      <Hero p={p} />
      <div className="grid grid-cols-[minmax(0,1fr)] gap-5 lg:grid-cols-3">
        <PotentialPanel id={id} />
        <SalaryPanel id={id} />
        <SimilarPanel id={id} />
        <Section title="Career" note="Box plus-minus by season. Hover a point for the season's numbers." className="lg:col-span-2">
          <CareerBpmChart career={p.career} />
        </Section>
        <ContractPanel id={id} />
        <Section title="Salary history" note="Salary by season in US dollars." className="lg:col-span-2">
          <CareerSalaryChart career={p.career} />
        </Section>
        {p.draft_pick ? <DraftPanel id={id} pick={p.draft_pick} year={p.draft_year} /> : <UndraftedPanel />}
      </div>
    </div>
  )
}

function feetInches(inches: number | null) {
  if (!inches) return null
  return `${Math.floor(inches / 12)}′${Math.round(inches % 12)}″`
}

function Hero({ p }: { p: PlayerProfile }) {
  const c = p.current
  const navigate = useNavigate()
  // surname for the Compare button: skip suffixes, so 'Robert Williams III' gives 'Williams'
  const last = p.name.split(' ').filter((w) => !/^(jr|sr|ii|iii|iv|v)\.?$/i.test(w)).slice(-1)[0] ?? p.name
  const bio: [string, string | null][] = [
    ['Position', p.position],
    ['Age', age(c.age)],
    ['Height', feetInches(p.height_in)],
    ['Weight', p.weight_lb ? `${p.weight_lb} lb` : null],
    ['Draft', p.draft_year ? (p.draft_pick ? `${p.draft_year}, pick ${p.draft_pick}` : `${p.draft_year}, undrafted`) : null],
    ['From', p.college || p.country],
  ]
  return (
    <section className="panel relative overflow-hidden">
      {c.team_id && (
        <img
          src={teamLogoUrl(c.team_id)}
          alt=""
          aria-hidden
          className="pointer-events-none absolute top-1/2 right-4 hidden aspect-square h-[94%] w-auto -translate-y-1/2 object-contain opacity-[0.07] [mask-image:linear-gradient(to_right,transparent,#000_45%)] md:block [[data-theme=light]_&]:opacity-[0.06] [[data-theme=light]_&]:grayscale"
        />
      )}
      <div className="relative grid gap-6 p-5 sm:p-8 md:grid-cols-[auto_minmax(0,1fr)]">
        {/* The photo box runs the full height of the header (a long name or wrapped question
            buttons make it taller), with the team colour rising behind the player. */}
        <div
          className="relative mx-auto h-48 w-64 overflow-hidden rounded-2xl md:mx-0 md:h-auto md:min-h-56 md:w-76 md:self-stretch"
          style={{ background: `linear-gradient(to top, ${teamColor(c.team, '#2a3240')}59, color-mix(in oklab, var(--color-glass-edge) 35%, transparent) 55%, color-mix(in oklab, var(--color-glass-edge) 15%, transparent))` }}
        >
          <img src={headshotUrl(p.player_id)} alt={p.name} className="absolute inset-0 h-full w-full object-cover object-[50%_12%]" onError={(e) => (e.currentTarget.style.display = 'none')} />
        </div>
        <div className="min-w-0">
          <div className="flex items-center gap-2 text-sm text-muted">
            <TeamLogo teamId={c.team_id} team={c.team} size={22} textFallback />
            <span>{c.team}</span>
            <span aria-hidden className="text-glass-edge">/</span>
            <span>{c.season_str}</span>
          </div>
          <h1 className="scoreboard mt-2 text-6xl sm:text-7xl">{p.name}</h1>
          <dl className="mt-4 flex flex-wrap gap-x-6 gap-y-2 text-sm">
            {bio.filter(([, v]) => v).map(([k, v]) => (
              <div key={k}>
                <dt className="text-xs text-muted">{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
          <div className="mt-6 grid grid-cols-3 gap-4 sm:grid-cols-6">
            <Stat size="md" value={num(c.ppg)} label="points" />
            <Stat size="md" value={num(c.rpg)} label="rebounds" />
            <Stat size="md" value={num(c.apg)} label="assists" />
            <Stat size="md" value={num(c.mpg)} label="minutes" />
            <Stat size="md" value={signed(c.bpm)} label="BPM" />
            <Stat size="md" value={money(c.salary)} label="salary" />
          </div>
          <div className="mt-6 flex flex-wrap gap-2">
            {[`Is ${p.name} overpaid?`, `What is ${p.name}'s potential?`, `Who plays like ${p.name} but costs less?`].map((q) => (
              <button key={q} onClick={() => navigate(`/ask?prefill=${encodeURIComponent(q)}`)} className="glass rounded-chip px-3 py-1.5 text-left text-sm text-muted hover:border-fg/20 hover:text-ink">
                {q}
              </button>
            ))}
            <Link to={`/compare?a=${p.player_id}`} className="rounded-chip bg-ball/15 px-3 py-1.5 text-sm font-medium text-ball ring-1 ring-ball/40 hover:bg-ball/25">
              Compare {last} with…
            </Link>
          </div>
        </div>
      </div>
    </section>
  )
}

function PotentialPanel({ id }: { id: number }) {
  const q = useQuery({ queryKey: ['potential', id], queryFn: () => api.potential(id) })
  return (
    <Section title="Potential" note="Where the model expects him in two seasons.">
      {q.isLoading && <Loading />}
      {q.isError && <ErrorNote error={q.error} />}
      {q.data && (
        <>
          <div className="flex flex-wrap gap-x-8 gap-y-3">
            <Stat value={signed(q.data.bpm_t2)} label="BPM in two seasons" tone="accent" />
            <Stat value={pct(q.data.p_starter)} label="chance to start" />
          </div>
          <DriverBars drivers={q.data.drivers} unit="bpm" title="What drives the forecast" />
        </>
      )}
    </Section>
  )
}

function SalaryPanel({ id }: { id: number }) {
  const q = useQuery({ queryKey: ['salary', id], queryFn: () => api.salary(id) })
  const d = q.data
  const gap = d && d.actual != null ? d.actual - d.usd : null
  return (
    <Section title="Fair salary" note="What his production is worth at today's cap.">
      {q.isLoading && <Loading />}
      {q.isError && <ErrorNote error={q.error} />}
      {d && (
        <>
          <div className="flex flex-wrap gap-x-8 gap-y-3">
            <Stat value={money(d.usd)} label={`fair, ${pct(d.share, 1)} of the cap`} tone="accent" />
            <Stat value={money(d.actual)} label="actual salary" />
          </div>
          {gap != null && (
            <p className="mt-4 text-sm text-muted">
              {Math.abs(gap) < 0.1 * d.usd ? 'Paid about what he is worth' : gap > 0 ? 'Paid more than the model says he is worth' : 'Paid less than the model says he is worth'}:{' '}
              <span className="text-ink tabular-nums">{signedMoney(gap)}</span>.
            </p>
          )}
          <DriverBars drivers={d.drivers} unit="share" title="What sets the price" />
        </>
      )}
    </Section>
  )
}

function SimilarPanel({ id }: { id: number }) {
  const [cheaper, setCheaper] = useState(false)
  const q = useQuery({ queryKey: ['similar', id, cheaper], queryFn: () => api.similar(id, 6, cheaper) })
  return (
    <Section
      title="Plays like"
      note={q.data ? `Style: ${q.data.archetype.archetype}.` : 'Players with the most similar style this season.'}
      action={
        <label className="flex cursor-pointer items-center gap-2 text-sm text-muted">
          <input type="checkbox" checked={cheaper} onChange={(e) => setCheaper(e.target.checked)} className="check" />
          Cheaper only
        </label>
      }
    >
      {q.isLoading && <Loading rows={5} />}
      {q.isError && <ErrorNote error={q.error} />}
      {q.data && q.data.similar.length === 0 && <p className="text-sm text-muted">No cheaper player with a similar style.</p>}
      <ul className="space-y-1">
        {q.data?.similar.map((s) => (
          <li key={s.player_id}>
            <Link to={`/player/${s.player_id}`} className="-mx-2 flex items-center gap-3 rounded-lg px-2 py-1.5 hover:bg-glass-edge/40">
              <PlayerAvatar id={s.player_id} name={s.name} size={34} />
              <span className="min-w-0 flex-1">
                <span className="block truncate text-sm font-medium">{s.name}</span>
                <span className="flex items-center gap-1.5 text-xs text-muted">
                  <TeamLogo teamId={s.team_id} team={s.team} size={13} />
                  {s.team}, {money(s.salary)}
                </span>
              </span>
              <span className="text-right">
                <span className="block text-sm tabular-nums">{num(s.sim, 2)}</span>
                <span className="block text-[10px] text-muted">similarity</span>
              </span>
            </Link>
          </li>
        ))}
      </ul>
    </Section>
  )
}

const VERDICT: Record<ContractResult['verdict'], boolean | null> = {
  justified: true,
  fair: null,
  overpaid: false,
  'not enough data': null,
}

function ContractPanel({ id }: { id: number }) {
  const q = useQuery({ queryKey: ['contract', id], queryFn: () => api.contract(id), retry: false })
  const d = q.data
  return (
    <Section title="Contract check" note="Did his play since signing match the pay?">
      {q.isLoading && <Loading />}
      {q.isError && <p className="text-sm text-muted">No market contract to check for this player.</p>}
      {d && (
        <>
          <div className="flex flex-wrap items-center gap-3">
            <Verdict ok={VERDICT[d.verdict]}>{d.verdict === 'not enough data' ? 'Not enough data yet' : d.verdict[0].toUpperCase() + d.verdict.slice(1)}</Verdict>
            <span className="text-sm text-muted">
              {d.type} contract signed in {seasonStr(d.sign_season)}
            </span>
          </div>
          {d.ratio != null && (
            <div className="mt-4">
              <Stat value={num(d.ratio, 2)} label="value / pay (1 = paid exactly for his play)" />
            </div>
          )}
          {d.seasons.length > 0 && (
            <table className="mt-4 w-full text-sm">
              <thead>
                <tr className="text-xs text-muted">
                  <th className="pb-1 text-left font-normal">Season</th>
                  <th className="pb-1 text-right font-normal">Salary</th>
                  <th className="pb-1 text-right font-normal">Win shares</th>
                  <th className="pb-1 text-right font-normal">BPM</th>
                </tr>
              </thead>
              <tbody>
                {d.seasons.map((s) => (
                  <tr key={s.season} className="border-t border-glass-edge/50">
                    <td className="py-1.5">{seasonStr(s.season)}</td>
                    <td className="py-1.5 text-right tabular-nums">{money(s.salary)}</td>
                    <td className="py-1.5 text-right tabular-nums">{num(s.ws)}</td>
                    <td className="py-1.5 text-right tabular-nums">{signed(s.bpm)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {d.contracts.length > 1 && (
            <details className="mt-4 text-sm">
              <summary className="cursor-pointer text-muted hover:text-ink">All {d.contracts.length} contracts</summary>
              <ul className="mt-2 space-y-1">
                {d.contracts.map((k) => (
                  <li key={k.contract_id} className="flex justify-between gap-3">
                    <span>{seasonStr(k.sign_season)}, {k.years} yr, {k.type}</span>
                    <span className="tabular-nums text-muted">{money(k.total_value)}</span>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </>
      )}
    </Section>
  )
}

function DraftPanel({ id, pick, year }: { id: number; pick: number; year: number | null }) {
  const q = useQuery({ queryKey: ['simulate', id], queryFn: () => api.simulatePlayer(id), retry: false })
  return (
    <Section
      title="Draft scenario"
      note={`What players picked around #${pick}${year ? ` (he went in ${year})` : ''} usually became.`}
      action={<Link to={`/simulator?player=${id}`} className="text-sm text-ball hover:underline">Open in simulator</Link>}
    >
      {q.isLoading && <Loading />}
      {q.isError && <p className="text-sm text-muted">Not enough similar draftees to simulate.</p>}
      {q.data && (
        <>
          <Verdict ok={q.data.verdict === 'TAKE'}>{q.data.verdict === 'TAKE' ? 'Worth the pick' : 'Risky pick'}</Verdict>
          <SimFanChart years={q.data.years} height={200} />
          <p className="mt-2 text-xs text-muted">
            Line: typical BPM. Band: 10th to 90th percentile of {q.data.analogs.length} similar draftees.
          </p>
        </>
      )}
    </Section>
  )
}

function UndraftedPanel() {
  return (
    <Section title="Draft scenario" note="He was not drafted, so there is no draft slot to compare with.">
      <Link to="/simulator?mode=prospect" className="text-sm text-ball hover:underline">Simulate a draft prospect instead</Link>
    </Section>
  )
}
