// Which stats describe a player: scorers by points, rebounds, assists; defenders by their defense.
import type { Role, RoleStat, Specialty } from '../api/types'

/** Stats shown for each role: scorers by points, rebounds, assists; defenders by their defense. */
export const ROLE_STATS: Record<Role, { key: RoleStat; label: string; short: string; digits: number; signed?: boolean }[]> = {
  offensive: [
    { key: 'pts', label: 'points per game', short: 'PTS', digits: 1 },
    { key: 'reb', label: 'rebounds per game', short: 'REB', digits: 1 },
    { key: 'ast', label: 'assists per game', short: 'AST', digits: 1 },
  ],
  defensive: [
    { key: 'dbpm', label: 'defensive box plus-minus', short: 'DBPM', digits: 1, signed: true },
    { key: 'blk', label: 'blocks per game', short: 'BLK', digits: 1 },
    { key: 'stl', label: 'steals per game', short: 'STL', digits: 1 },
    { key: 'reb', label: 'rebounds per game', short: 'REB', digits: 1 },
  ],
}


type StatDef = (typeof ROLE_STATS)['offensive'][number]

/** Stats of a career forecast: by the specialty on his page when he has one (two-way: both sides),
 *  else by the forecast's role. */
export function forecastStats(f: { role: Role; specialty?: Specialty | null }): StatDef[] {
  const [pts, reb, ast] = ROLE_STATS.offensive
  const [dbpm, blk, stl] = ROLE_STATS.defensive
  if (f.specialty === 'two-way') return [pts, ast, reb, dbpm, stl, blk]
  if (f.specialty === 'offense') return ROLE_STATS.offensive
  if (f.specialty === 'defense') return ROLE_STATS.defensive
  return ROLE_STATS[f.role]
}

