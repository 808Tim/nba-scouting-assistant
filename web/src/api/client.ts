// Thin fetch wrapper around the FastAPI service. Every function maps to one endpoint.
import type {
  AskResponse,
  ContractResult,
  Health,
  PlayerHit,
  PlayerProfile,
  PotentialResult,
  SalaryResult,
  SearchParams,
  SearchResult,
  SimilarResult,
  SimulateResult,
} from './types'

// Dev: '/api' is proxied to uvicorn by vite.config.ts. Production: set VITE_API_URL to the API URL (the Hugging Face Space).
const BASE = import.meta.env.VITE_API_URL ?? '/api'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  })
  if (!res.ok) {
    let detail = res.statusText
    try {
      detail = (await res.json()).detail ?? detail
    } catch {
      // body was not JSON: keep the status text
    }
    throw new ApiError(res.status, typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return res.json() as Promise<T>
}

function query(params: object): string {
  const q = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') q.set(k, String(v))
  }
  const s = q.toString()
  return s ? `?${s}` : ''
}

export const api = {
  health: () => request<Health>('/health'),
  findPlayers: (q: string, limit = 8) => request<PlayerHit[]>(`/players${query({ q, limit })}`),
  player: (id: number, season?: number) => request<PlayerProfile>(`/players/${id}${query({ season })}`),
  search: (params: SearchParams) => request<SearchResult>(`/search${query(params)}`),
  similar: (id: number, k = 5, cheaper = false) => request<SimilarResult>(`/similar/${id}${query({ k, cheaper })}`),
  potential: (id: number) => request<PotentialResult>(`/potential/${id}`),
  salary: (id: number) => request<SalaryResult>(`/salary/${id}`),
  simulate: (draftPick: number, age: number) =>
    request<SimulateResult>(`/simulate${query({ draft_pick: draftPick, age })}`),
  simulatePlayer: (id: number) => request<SimulateResult>(`/simulate/${id}`),
  contract: (id: number, contractId?: string) =>
    request<ContractResult>(`/contract/${id}${query({ contract_id: contractId })}`),
  ask: (question: string, sessionId: string) =>
    request<AskResponse>('/ask', { method: 'POST', body: JSON.stringify({ question, session_id: sessionId }) }),
}

// NBA CDN images: hot-linked, never stored in the repository (NBA trademarks, used for identification only).
export const headshotUrl = (playerId: number) =>
  `https://cdn.nba.com/headshots/nba/latest/1040x760/${playerId}.png`
export const teamLogoUrl = (teamId: number) => `https://cdn.nba.com/logos/nba/${teamId}/global/L/logo.svg`
