import { useQuery } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../api/client'
import type { PlayerHit } from '../api/types'
import { seasonStr } from '../lib/format'

/** Type a name, pick a player. Used in the header and on the Compare screen. */
export function PlayerPicker({ onPick, placeholder = 'Find a player', className = '', up = false }: {
  onPick: (p: PlayerHit) => void
  placeholder?: string
  className?: string
  /** Open the list above the field (when the field sits at the bottom of a clipped box). */
  up?: boolean
}) {
  const [text, setText] = useState('')
  const [debounced, setDebounced] = useState('')
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const box = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const t = setTimeout(() => setDebounced(text.trim()), 200)
    return () => clearTimeout(t)
  }, [text])

  useEffect(() => {
    const close = (e: MouseEvent) => {
      if (box.current && !box.current.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])

  const { data = [] } = useQuery({
    queryKey: ['players', debounced],
    queryFn: () => api.findPlayers(debounced, 6),
    enabled: debounced.length >= 2,
  })

  const pick = (p: PlayerHit) => {
    setOpen(false)
    setText('')
    onPick(p)
  }

  return (
    <div ref={box} className={`relative ${className}`}>
      <input
        value={text}
        onChange={(e) => {
          setText(e.target.value)
          setOpen(true)
          setActive(0)
        }}
        onFocus={() => setOpen(true)}
        onKeyDown={(e) => {
          if (e.key === 'ArrowDown') setActive((a) => Math.min(a + 1, data.length - 1))
          if (e.key === 'ArrowUp') setActive((a) => Math.max(a - 1, 0))
          if (e.key === 'Enter' && data[active]) pick(data[active])
          if (e.key === 'Escape' || e.key === 'Tab') setOpen(false) // Tab moves on, past the list
        }}
        placeholder={placeholder}
        aria-label={placeholder}
        role="combobox"
        aria-autocomplete="list"
        aria-expanded={open && data.length > 0}
        className="glass w-full rounded-chip px-4 py-2 text-sm placeholder:text-ink/55 transition-colors focus:border-ball/60 focus:bg-white/[0.06] focus:outline-none focus-visible:outline-none"
      />
      {open && debounced.length >= 2 && data.length > 0 && (
        <ul role="listbox" className={`menu absolute right-0 left-0 z-40 overflow-hidden py-1 ${up ? 'bottom-full mb-2' : 'mt-2'}`}>
          {data.map((p, i) => (
            <li key={p.player_id} role="option" aria-selected={i === active}>
              <button
                type="button"
                tabIndex={-1} // the list is driven by the arrow keys, not by Tab
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => pick(p)}
                onMouseEnter={() => setActive(i)}
                className={`flex w-full items-baseline justify-between gap-3 px-4 py-2 text-left text-sm ${
                  i === active ? 'bg-ball/15 text-ink' : 'text-ink/90'
                }`}
              >
                <span className="truncate">{p.name}</span>
                <span className="shrink-0 text-xs text-muted">
                  {p.position ?? ''} {p.last_season ? `last ${seasonStr(p.last_season)}` : ''}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

/** Header search: opens the player's profile. */
export default function PlayerSearch() {
  const navigate = useNavigate()
  return <PlayerPicker onPick={(p) => navigate(`/player/${p.player_id}`)} />
}
