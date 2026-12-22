// Response types of the FastAPI service (src/api/main.py, src/api/store.py).
// Kept by hand: the API is small, and openapi-typescript does not support TypeScript 7 yet.
// Numbers can be null when the data has no value (e.g. no salary for a two-way player).

export interface Card {
  player_id: number
  name: string
  season: number
  season_str: string
  team: string | null
  team_id: number | null
  position: string | null
  age: number | null
  gp: number | null
  mpg: number | null
  ppg: number | null
  rpg: number | null
  apg: number | null
  bpm: number | null
  ws: number | null
  salary: number | null
  salary_share: number | null
}

export interface Driver {
  group: string
  value: number
  phi: number
}

export interface Health {
  status: string
  live_season: string
  data_seasons: [string, string]
  models: Record<string, { stub: boolean }>
}

export interface PlayerHit {
  player_id: number
  name: string
  position: string | null
  last_season: number | null
  score: number
}

export interface PlayerProfile {
  player_id: number
  name: string
  position: string | null
  birth_date: string | null
  height_in: number | null
  weight_lb: number | null
  wingspan_in: number | null
  draft_year: number | null
  draft_pick: number | null
  college: string | null
  country: string | null
  current: Card
  career: Card[]
}

export interface SearchRow extends Card {
  vi: number | null
  bpm_t2: number | null
  p_starter: number | null
  fair_usd: number | null
  actual_usd: number | null
  gap_usd: number | null
  archetype: string | null
}

export type SortKey = 'value' | 'potential' | 'bpm' | 'salary' | 'fair_gap'

export interface SearchResult {
  season: number
  season_str: string
  sort: SortKey
  count: number
  players: SearchRow[]
}

export interface SearchParams {
  position?: 'G' | 'F' | 'C'
  age_min?: number
  age_max?: number
  salary_min?: number
  salary_max?: number
  archetype?: string
  sort?: SortKey
  limit?: number
  season?: number
}

export interface SimilarResult {
  player: Card
  archetype: { archetype_id: number; archetype: string }
  similar: (Card & { sim: number; archetype: string })[]
}

export interface PotentialResult {
  player: Card
  bpm_t2: number
  p_starter: number
  drivers: Driver[]
  drivers_starter: Driver[]
}

export interface SalaryResult {
  player: Card
  share: number
  usd: number
  actual: number | null
  gap: number | null
  cap_now: number
  drivers: Driver[]
}

/** Low, typical and high value: 10th, 50th and 90th percentile. */
export type Triple = [number, number, number]

export type Role = 'offensive' | 'defensive'

/** Role stats a forecast reports (per game, except the BPM ones). */
export type RoleStat = 'pts' | 'reb' | 'ast' | 'dbpm' | 'blk' | 'stl'

export interface ForecastYear {
  year: number
  season: number
  age: number
  p_in_league: number
  n_survivors: number
  bpm: Triple // if he keeps a regular role (250+ minutes)
  bpm_rule: Triple // out of the league or under 250 minutes counts as -2
  mpg: Triple
  pts: Triple
  reb: Triple
  ast: Triple
  dbpm: Triple
  blk: Triple
  stl: Triple
  salary_usd: Triple | null
}

export interface ForecastResult {
  player_id: number
  name: string | null
  as_of: number
  age_now: number
  role: Role
  current: Record<RoleStat | 'bpm' | 'mpg' | 'obpm' | 'g' | 'mp', number> & {
    archetype: string | null
    salary_usd: number | null
    salary_share: number | null
    seasons: number[]
  }
  years: ForecastYear[]
  analogs: { bref_id: string; name: string | null; season: number; age: number; sim: number }[]
  flags: string[]
}

export interface PickResult {
  pick: number
  n_peers: number
  n_never_played: number
  cohorts: [number, number]
  p_in_league_y3: number
  p_rotation: number
  p_starter: number
  bpm_y3: Triple
  salary_share_y4_5: Triple | null
  salary_usd_y4_5: Triple | null // the shares at today's cap
  salary_cohorts: [number, number] | null
  flags: string[]
}

export interface ContractResult {
  contract_id: string | number // the P2 stub returns a number, the contracts list strings
  sign_season: number
  type: string
  ratio: number | null
  verdict: 'justified' | 'fair' | 'overpaid' | 'not enough data'
  seasons: { season: number; salary: number | null; ws: number | null; bpm: number | null }[]
  fair_share: number | null
  contracts: {
    contract_id: string
    sign_season: number
    years: number
    first_year_salary: number
    total_value: number
    type: string
  }[]
}

export interface Fact {
  label: string
  value: number | string
  unit: 'usd' | 'share' | 'prob' | 'pct' | 'bpm' | 'num' | 'season' | 'text'
  display: string
  player_id: number | null
  player: string | null
}

export interface AskAnswer {
  type: 'answer'
  question: string
  intent: 'search' | 'similar' | 'potential' | 'salary' | 'simulate' | 'contract' | 'explain'
  query: Record<string, unknown>
  understood: string[]
  player_id: number | null
  player: string | null
  answer: string
  verified: boolean
  warning: string | null
  attempts: { parse: number; write: number }
  source: { parse: 'llm' | 'keywords'; write: 'llm' | 'template' }
  facts: Fact[]
  drivers: Record<string, Driver[]>
  tables: Record<string, Record<string, unknown>[]>
  model: string
  seconds: number
}

export interface AskClarification {
  type: 'clarification'
  question: string
  message: string
  model: string
}

export type AskResponse = AskAnswer | AskClarification
