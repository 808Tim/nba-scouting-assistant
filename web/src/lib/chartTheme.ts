// Chart constants shared by recharts components.

/** Two series colours, as theme variables: each theme has its own pair, validated on its own
 *  surface (dataviz validator; values in index.css). */
export const SERIES = ['var(--color-up)', 'var(--color-down)']

/** The dark-theme pair as hex, for places that need a literal colour (team-colour fallback). */
export const SERIES_HEX = ['#f06a10', '#5b9bff']

/** Axis styling: recessive, small, muted. */
export const axis = {
  stroke: 'var(--color-glass-edge)',
  tick: { fill: 'var(--color-muted)', fontSize: 12 },
  tickLine: false,
} as const
