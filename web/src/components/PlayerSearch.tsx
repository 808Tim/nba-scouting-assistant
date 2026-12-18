import { useQuery } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../api/client'

/** Header autocomplete: type a name, pick a player, open the profile. */
export default function PlayerSearch() {
  const [text, setText] = useState('')
  const [debounced, setDebounced] = useState('')
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const navigate = useNavigate()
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

  const pick = (id: number) => {
    setOpen(false)
    setText('')
    navigate(`/player/${id}`)
  }

  return (
    <div ref={box} className="relative">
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
          if (e.key === 'Enter' && data[active]) pick(data[active].player_id)
          if (e.key === 'Escape') setOpen(false)
        }}
        placeholder="Find a player"
        aria-label="Find a player"
        className="w-full rounded-chip border border-glass-edge bg-glass/70 px-4 py-2 text-sm placeholder:text-muted focus:border-ball focus:outline-none"
      />
      {open && debounced.length >= 2 && data.length > 0 && (
        <ul role="listbox" className="panel absolute right-0 left-0 mt-2 overflow-hidden py-1 shadow-2xl">
          {data.map((p, i) => (
            <li key={p.player_id} role="option" aria-selected={i === active}>
              <button
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => pick(p.player_id)}
                onMouseEnter={() => setActive(i)}
                className={`flex w-full items-baseline justify-between px-4 py-2 text-left text-sm ${
                  i === active ? 'bg-ball/15 text-ink' : 'text-ink/90'
                }`}
              >
                <span>{p.name}</span>
                <span className="text-xs text-muted">
                  {p.position ?? ''} {p.last_season ? `last ${p.last_season}-${String((p.last_season + 1) % 100).padStart(2, '0')}` : ''}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
