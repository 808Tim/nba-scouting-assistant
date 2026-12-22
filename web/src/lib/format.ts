// Display helpers. Same precision as the API facts (src/nl/tools.py): money 0.1M, BPM 0.1, shares in %.

export function money(usd: number | null | undefined): string {
  if (usd == null || Number.isNaN(usd)) return '—'
  if (usd === 0) return '$0'
  const m = usd / 1e6
  if (Math.abs(m) >= 1) return `$${m.toFixed(1)}M`
  return `$${Math.round(usd / 1e3)}K`
}

export function signedMoney(usd: number | null | undefined): string {
  if (usd == null || Number.isNaN(usd)) return '—'
  return `${usd > 0 ? '+' : usd < 0 ? '−' : ''}${money(Math.abs(usd))}`
}

export function num(x: number | null | undefined, digits = 1): string {
  if (x == null || Number.isNaN(x)) return '—'
  const s = x.toFixed(digits)
  return /^-0\.?0*$/.test(s) ? s.slice(1) : s // -0.04 shows as 0.0, not -0.0
}

export function signed(x: number | null | undefined, digits = 1): string {
  if (x == null || Number.isNaN(x)) return '—'
  const s = Math.abs(x).toFixed(digits)
  if (Number(s) === 0) return s // rounds to zero: no sign
  return x > 0 ? `+${s}` : `−${s}`
}

export function pct(share: number | null | undefined, digits = 0): string {
  if (share == null || Number.isNaN(share)) return '—'
  return `${(share * 100).toFixed(digits)}%`
}

export function age(years: number | null | undefined): string {
  return years == null ? '—' : String(Math.floor(years))
}

export function seasonStr(start: number): string {
  return `${start}-${String((start + 1) % 100).padStart(2, '0')}`
}

/** "player_name" style keys and feature groups to readable words. */
export function words(s: string): string {
  return s.replaceAll('_', ' ')
}
