// Chart constants shared by recharts components.

/** Two series colours, validated as a pair on the dark surface (dataviz validator). */
export const SERIES = ['#F06A10', '#5B9BFF']

/** Axis styling: recessive, small, muted. */
export const axis = {
  stroke: 'var(--color-glass-edge)',
  tick: { fill: 'var(--color-muted)', fontSize: 12 },
  tickLine: false,
} as const
