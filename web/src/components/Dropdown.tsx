// A select in the site's style: a pill button (text and chevron together) that opens a glass menu.
// Keyboard: Enter/Space/ArrowDown open, arrows move, Enter picks, Escape closes (listbox pattern).
import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useId, useRef, useState } from 'react'

export type Option<T extends string | number> = { value: T; label: string }

export default function Dropdown<T extends string | number>({ label, value, options, onChange }: {
  label: string // for screen readers: what the choice is about
  value: T
  options: Option<T>[]
  onChange: (v: T) => void
}) {
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const box = useRef<HTMLDivElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  const id = useId()
  const current = options.find((o) => o.value === value) ?? options[0]

  useEffect(() => {
    if (!open) return
    const close = (e: MouseEvent) => {
      if (box.current && !box.current.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [open])

  const openMenu = () => {
    setActive(Math.max(0, options.findIndex((o) => o.value === value)))
    setOpen(true)
  }
  const pick = (o: Option<T>) => {
    onChange(o.value)
    setOpen(false)
    button.current?.focus()
  }

  return (
    <div ref={box} className="relative">
      <button
        ref={button}
        type="button"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={id}
        aria-label={`${label}: ${current.label}`}
        onClick={() => (open ? setOpen(false) : openMenu())}
        onKeyDown={(e) => {
          if (!open && (e.key === 'ArrowDown' || e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault()
            openMenu()
          } else if (open) {
            if (e.key === 'ArrowDown') { e.preventDefault(); setActive((a) => Math.min(a + 1, options.length - 1)) }
            if (e.key === 'ArrowUp') { e.preventDefault(); setActive((a) => Math.max(a - 1, 0)) }
            if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(options[active]) }
            if (e.key === 'Escape' || e.key === 'Tab') setOpen(false)
          }
        }}
        className={`glass inline-flex items-center gap-2 rounded-chip px-4 py-2 text-sm transition-colors hover:border-white/20 ${
          open ? 'border-white/25 text-ink' : 'text-ink/90'
        }`}
      >
        {current.label}
        <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden className={`text-muted transition-transform ${open ? 'rotate-180' : ''}`}>
          <path d="M3 4.5 6 7.5 9 4.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>

      <AnimatePresence>
        {open && (
          <motion.ul
            id={id}
            role="listbox"
            aria-label={label}
            initial={{ opacity: 0, y: -4, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -4, scale: 0.98 }}
            transition={{ duration: 0.12 }}
            className="menu absolute left-0 z-40 mt-2 min-w-full origin-top-left p-1.5"
          >
            {options.map((o, i) => {
              const selected = o.value === value
              return (
                <li
                  key={String(o.value)}
                  role="option"
                  aria-selected={selected}
                  onMouseEnter={() => setActive(i)}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => pick(o)}
                  className={`flex cursor-pointer items-center justify-between gap-6 rounded-[10px] px-3 py-2 text-sm whitespace-nowrap ${
                    i === active ? 'bg-white/10 text-ink' : 'text-ink/85'
                  }`}
                >
                  {o.label}
                  <svg width="14" height="14" viewBox="0 0 12 12" aria-hidden className={selected ? 'text-ball' : 'invisible'}>
                    <path d="M2 6.5 4.8 9 10 3" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                </li>
              )
            })}
          </motion.ul>
        )}
      </AnimatePresence>
    </div>
  )
}
