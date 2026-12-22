// Which stats describe a player: scorers by points, rebounds, assists; defenders by their defence.
import type { Role, RoleStat } from '../api/types'

/** Stats shown for each role: scorers by points, rebounds, assists; defenders by their defence. */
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

