import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api/client'
import type { SearchParams, SearchRow } from '../api/types'
import PlayerAvatar from '../components/PlayerAvatar'
import SpecialtyBadge from '../components/SpecialtyBadge'
import TeamLogo from '../components/TeamLogo'
import Dropdown from '../components/Dropdown'
import { ErrorNote, Loading } from '../components/ui'
import { age, money, num, pct, signed, signedMoney } from '../lib/format'

type Col = {
  key: string
  label: string
  title?: string // longer explanation on hover
  get: (r: SearchRow) => number | null
  show: (r: SearchRow) => string
}

const COLS: Col[] = [
  { key: 'age', label: 'Age', get: (r) => r.age, show: (r) => age(r.age) },
  { key: 'gp', label: 'GP', title: 'Games played', get: (r) => r.gp, show: (r) => num(r.gp, 0) },
  { key: 'mpg', label: 'MIN', title: 'Minutes per game', get: (r) => r.mpg, show: (r) => num(r.mpg) },
  { key: 'ppg', label: 'PTS', title: 'Points per game', get: (r) => r.ppg, show: (r) => num(r.ppg) },
  { key: 'rpg', label: 'REB', title: 'Rebounds per game', get: (r) => r.rpg, show: (r) => num(r.rpg) },
  { key: 'apg', label: 'AST', title: 'Assists per game', get: (r) => r.apg, show: (r) => num(r.apg) },
  { key: 'bpm', label: 'BPM', title: 'Box plus-minus this season', get: (r) => r.bpm, show: (r) => signed(r.bpm) },
  { key: 'obpm', label: 'OBPM', title: 'Offensive box plus-minus this season', get: (r) => r.obpm, show: (r) => signed(r.obpm) },
  { key: 'dbpm', label: 'DBPM', title: 'Defensive box plus-minus this season', get: (r) => r.dbpm, show: (r) => signed(r.dbpm) },
  { key: 'spg', label: 'STL', title: 'Steals per game', get: (r) => r.spg, show: (r) => num(r.spg) },
  { key: 'bpg', label: 'BLK', title: 'Blocks per game', get: (r) => r.bpg, show: (r) => num(r.bpg) },
  { key: 'bpm_t2', label: 'BPM +2', title: 'Predicted BPM in two seasons', get: (r) => r.bpm_t2, show: (r) => signed(r.bpm_t2) },
  { key: 'p_starter', label: 'Starter', title: 'Chance to be a starter in two seasons', get: (r) => r.p_starter, show: (r) => pct(r.p_starter) },
  { key: 'fair_usd', label: 'Fair pay', title: 'Fair salary from the model, at this season’s cap', get: (r) => r.fair_usd, show: (r) => money(r.fair_usd) },
  { key: 'salary', label: 'Salary', get: (r) => r.salary, show: (r) => money(r.salary) },
  { key: 'gap_usd', label: 'Vs fair', title: 'Actual minus fair salary: negative means underpaid', get: (r) => r.gap_usd, show: (r) => signedMoney(r.gap_usd) },
]

const PAGE = 60

export default function PlayersPage() {
  const navigate = useNavigate()
  const [position, setPosition] = useState<SearchParams['position']>()
  const [ageMax, setAgeMax] = useState<number>()
  const [salaryMax, setSalaryMax] = useState<number>()
  const [name, setName] = useState('')
  const [sort, setSort] = useState<{ key: string; desc: boolean }>({ key: 'vi', desc: true })
  const [shown, setShown] = useState(PAGE)
  const [newFrom, setNewFrom] = useState<number | null>(null) // first row added by "Show more"
  const scroller = useRef<HTMLDivElement>(null)

  // After "Show more": glide the table down to the first new row, which lights up for a moment.
  useEffect(() => {
    if (newFrom == null) return
    const box = scroller.current
    const row = box?.querySelector<HTMLElement>(`[data-row="${newFrom}"]`)
    const head = box?.querySelector('thead')
    if (box && row) box.scrollTo({ top: row.offsetTop - (head?.offsetHeight ?? 0) - 8, behavior: 'smooth' })
  }, [newFrom])
  const showMore = (n: number) => {
    setNewFrom(shown)
    setShown((s) => s + n)
  }
  const [picked, setPicked] = useState<SearchRow[]>([])

  const params: SearchParams = { position, age_max: ageMax, salary_max: salaryMax, sort: 'value', limit: 600 }
  const { data, isLoading, isError, error, isFetching } = useQuery({
    queryKey: ['search', params],
    queryFn: () => api.search(params),
    placeholderData: keepPreviousData,
  })

  const rows = useMemo(() => {
    const all = data?.players ?? []
    const q = name.trim().toLowerCase()
    const filtered = q ? all.filter((r) => r.name.toLowerCase().includes(q) || (r.team ?? '').toLowerCase() === q) : all
    const get = sort.key === 'vi' ? (r: SearchRow) => r.vi : COLS.find((c) => c.key === sort.key)!.get
    return [...filtered].sort((a, b) => {
      const x = get(a)
      const y = get(b)
      if (x == null) return 1 // missing values always last
      if (y == null) return -1
      return sort.desc ? y - x : x - y
    })
  }, [data, name, sort])

  const maxVi = useMemo(() => Math.max(1, ...rows.map((r) => r.vi ?? 0)), [rows])

  const toggleSort = (key: string) => setSort((s) => (s.key === key ? { key, desc: !s.desc } : { key, desc: true }))
  const togglePick = (r: SearchRow) =>
    setPicked((ps) => (ps.some((p) => p.player_id === r.player_id) ? ps.filter((p) => p.player_id !== r.player_id) : [...ps, r].slice(-2)))

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="scoreboard text-6xl">Players</h1>
          <p className="mt-2 text-muted">
            Every player of the {data?.season_str ?? 'current'} season with the models' view: value for money, expected growth
            and fair pay. Click a column to sort, tick two players to compare them.
          </p>
        </div>
        <p className="text-sm text-muted tabular-nums" aria-live="polite">
          {isFetching ? 'Updating' : `${rows.length} players`}
        </p>
      </header>

      <div className="panel relative z-20 flex flex-wrap items-center gap-3 p-3">
        <Segmented
          label="Position"
          value={position ?? ''}
          options={[['', 'All'], ['G', 'Guards'], ['F', 'Forwards'], ['C', 'Centers']]}
          onChange={(v) => setPosition((v || undefined) as SearchParams['position'])}
        />
        <Dropdown
          label="Age"
          value={ageMax ?? 0}
          options={[
            { value: 0, label: 'Any age' },
            { value: 21, label: '21 or under' },
            { value: 23, label: '23 or under' },
            { value: 25, label: '25 or under' },
            { value: 28, label: '28 or under' },
          ]}
          onChange={(v) => setAgeMax(v || undefined)}
        />
        <Dropdown
          label="Salary"
          value={salaryMax ?? 0}
          options={[
            { value: 0, label: 'Any salary' },
            { value: 5e6, label: 'Up to $5M' },
            { value: 10e6, label: 'Up to $10M' },
            { value: 20e6, label: 'Up to $20M' },
            { value: 35e6, label: 'Up to $35M' },
          ]}
          onChange={(v) => setSalaryMax(v || undefined)}
        />
        <input
          value={name}
          onChange={(e) => {
            setName(e.target.value)
            setShown(PAGE)
            setNewFrom(null)
          }}
          placeholder="Filter by name or team"
          aria-label="Filter by name or team"
          className="glass min-w-48 flex-1 rounded-chip px-4 py-2 text-sm placeholder:text-muted focus:border-fg/25 focus:outline-none focus-visible:outline-none"
        />
      </div>

      <div className="panel overflow-hidden">
        {isError && <div className="p-5"><ErrorNote error={error} /></div>}
        {isLoading && <div className="p-5"><Loading rows={10} /></div>}
        {data && (
          <div ref={scroller} className="max-h-[calc(100vh-13rem)] overflow-auto overscroll-contain">
            <table className="w-full min-w-[1100px] text-sm">
              <thead className="sticky top-0 z-10 bg-glass">
                <tr className="border-b border-glass-edge text-xs text-muted">
                  <th className="w-10 px-3 py-3 font-normal"><span className="sr-only">Compare</span></th>
                  <th className="px-2 py-3 text-left font-normal">Player</th>
                  <SortTh label="Value" title="Value index: production per dollar, league median = 1" k="vi" sort={sort} onSort={toggleSort} />
                  {COLS.map((c) => (
                    <SortTh key={c.key} label={c.label} title={c.title} k={c.key} sort={sort} onSort={toggleSort} />
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.slice(0, shown).map((r, i) => {
                  const on = picked.some((p) => p.player_id === r.player_id)
                  return (
                    <tr
                      key={r.player_id}
                      data-row={i}
                      // The whole row opens the profile (the name stays a real link for keyboard and
                      // middle-click); the checkbox cell only ticks.
                      onClick={(e) => {
                        if (e.defaultPrevented || window.getSelection()?.toString()) return
                        navigate(`/player/${r.player_id}`)
                      }}
                      className={`group cursor-pointer border-b border-glass-edge/50 transition-colors hover:bg-glass-edge/30 ${on ? 'bg-ball/10' : ''} ${
                        newFrom != null && i >= newFrom ? 'row-new' : ''
                      }`}
                      style={newFrom != null && i >= newFrom ? { animationDelay: `${Math.min(i - newFrom, 12) * 30}ms` } : undefined}
                    >
                      <td className="cursor-default px-3 py-2 text-center" onClick={(e) => e.stopPropagation()}>
                        <input
                          type="checkbox"
                          checked={on}
                          onChange={() => togglePick(r)}
                          aria-label={`Compare ${r.name}`}
                          className="check"
                        />
                      </td>
                      <td className="px-2 py-2">
                        <Link
                          to={`/player/${r.player_id}`}
                          onClick={(e) => e.stopPropagation()}
                          className="inline-flex max-w-full items-center gap-3 group-hover:text-ball"
                        >
                          <PlayerAvatar id={r.player_id} name={r.name} size={34} />
                          <span className="min-w-0">
                            <span className="flex items-center gap-2">
                              <span className="truncate font-medium">{r.name}</span>
                              <SpecialtyBadge s={r.specialty} />
                            </span>
                            <span className="flex items-center gap-1.5 text-xs text-muted">
                              <TeamLogo teamId={r.team_id} team={r.team} size={13} />
                              {[r.team, r.position].filter(Boolean).join(', ')}
                            </span>
                          </span>
                        </Link>
                      </td>
                      <td className="px-2 py-2">
                        <span className="flex items-center justify-end gap-2">
                          <span className="hidden h-1.5 w-14 rounded-full bg-glass-edge/60 lg:block" aria-hidden>
                            <span className="block h-full rounded-full bg-ball" style={{ width: `${(Math.max(0, r.vi ?? 0) / maxVi) * 100}%` }} />
                          </span>
                          <span className="w-12 text-right font-display text-lg font-bold tabular-nums">{num(r.vi, 2)}</span>
                        </span>
                      </td>
                      {COLS.map((c) => (
                        <td key={c.key} className={`px-2 py-2 text-right tabular-nums ${sort.key === c.key ? 'text-ink' : 'text-ink/80'}`}>
                          {c.show(r)}
                        </td>
                      ))}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
        {data && rows.length > 0 && (
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-glass-edge/60 px-5 py-3 text-sm">
            <span className="text-muted tabular-nums" aria-live="polite">
              Showing <span className="text-ink">{Math.min(shown, rows.length)}</span> of {rows.length}
            </span>
            {rows.length > shown && (
              <span className="flex gap-2">
                <button
                  onClick={() => showMore(PAGE)}
                  className="glass rounded-chip px-4 py-1.5 text-ink/85 transition-colors hover:border-ball/60 hover:text-ink"
                >
                  Show {Math.min(PAGE, rows.length - shown)} more
                </button>
                <button
                  onClick={() => showMore(rows.length - shown)}
                  className="rounded-chip px-4 py-1.5 text-muted transition-colors hover:text-ink"
                >
                  Show all
                </button>
              </span>
            )}
          </div>
        )}
        {data && rows.length === 0 && <p className="p-6 text-muted">No players match these filters. Widen the age or salary range.</p>}
      </div>

      {picked.length > 0 && (
        <div className="liquid fixed inset-x-4 bottom-4 z-30 mx-auto flex max-w-xl items-center gap-3 rounded-full! p-2 pl-3">
          <div className="flex -space-x-2">
            {picked.map((p) => <PlayerAvatar key={p.player_id} id={p.player_id} name={p.name} size={36} />)}
          </div>
          <p className="min-w-0 flex-1 truncate text-sm">
            {picked.length === 1 ? `${picked[0].name}: pick one more player` : `${picked[0].name} and ${picked[1].name}`}
          </p>
          <button onClick={() => setPicked([])} className="text-sm text-muted hover:text-ink">Clear</button>
          <button
            disabled={picked.length < 2}
            onClick={() => navigate(`/compare?a=${picked[0].player_id}&b=${picked[1].player_id}`)}
            className="rounded-chip bg-ball px-4 py-2 text-sm font-semibold text-on-ball disabled:opacity-40"
          >
            Compare
          </button>
        </div>
      )}
    </div>
  )
}

function SortTh({ label, title, k, sort, onSort }: {
  label: string
  title?: string
  k: string
  sort: { key: string; desc: boolean }
  onSort: (k: string) => void
}) {
  const on = sort.key === k
  return (
    <th className="px-2 py-3 text-right font-normal" aria-sort={on ? (sort.desc ? 'descending' : 'ascending') : 'none'}>
      <button onClick={() => onSort(k)} title={title} className={`inline-flex items-center gap-1 hover:text-ink ${on ? 'text-ball' : ''}`}>
        {label}
        <span aria-hidden className="w-2">{on ? (sort.desc ? '↓' : '↑') : ''}</span>
      </button>
    </th>
  )
}

function Segmented({ label, value, options, onChange }: {
  label: string
  value: string
  options: [string, string][]
  onChange: (v: string) => void
}) {
  return (
    <div role="radiogroup" aria-label={label} className="glass flex rounded-chip p-0.5">
      {options.map(([v, text]) => (
        <button
          key={v}
          role="radio"
          aria-checked={value === v}
          onClick={() => onChange(v)}
          className={`rounded-chip px-3 py-1.5 text-sm transition-colors ${value === v ? 'bg-fg/14 text-ink shadow-[inset_0_1px_0_rgb(255_255_255/0.14)]' : 'text-muted hover:text-ink'}`}
        >
          {text}
        </button>
      ))}
    </div>
  )
}
