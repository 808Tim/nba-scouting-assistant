import type { Specialty } from '../api/types'

// What a player is good at, against the league this season (see store.specialty): text, not color alone.
const STYLE: Record<Specialty, { label: string; cls: string; title: string }> = {
  offense: { label: 'Offense', cls: 'text-ball ring-ball/40 bg-ball/10', title: 'Offensive BPM well above the league; defense is not his strength' },
  defense: { label: 'Defense', cls: 'text-down ring-down/40 bg-down/10', title: 'Defensive BPM well above the league; attack is not his strength' },
  'two-way': { label: 'Two-way', cls: 'text-good ring-good/40 bg-good/10', title: 'Strong at both ends: offensive and defensive BPM both well above the league' },
}

export default function SpecialtyBadge({ s, className = '' }: { s: Specialty | null | undefined; className?: string }) {
  if (!s) return null
  const st = STYLE[s]
  return (
    <span title={st.title} className={`inline-flex shrink-0 items-center rounded-full px-1.5 py-px text-[10px] font-semibold uppercase leading-4 tracking-wide ring-1 ${st.cls} ${className}`}>
      {st.label}
    </span>
  )
}
