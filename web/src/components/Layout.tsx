import { NavLink, Outlet } from 'react-router-dom'
import PlayerSearch from './PlayerSearch'

const TABS = [
  { to: '/', label: 'Ask', end: true },
  { to: '/players', label: 'Players', end: false },
  { to: '/compare', label: 'Compare', end: false },
  { to: '/draft', label: 'Draft', end: false },
]

export default function Layout() {
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-30 border-b border-glass-edge/60 bg-arena/80 backdrop-blur-xl">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3 sm:px-6">
          <NavLink to="/" className="flex items-center gap-2.5">
            <BallMark />
            <span className="font-display text-xl font-extrabold tracking-wide">Scout</span>
          </NavLink>

          <nav aria-label="Main" className="-mx-1 flex min-w-0 flex-1 gap-1 overflow-x-auto px-1 md:flex-none">
            {TABS.map((t) => (
              <NavLink
                key={t.to}
                to={t.to}
                end={t.end}
                className={({ isActive }) =>
                  `shrink-0 rounded-chip px-3 py-1.5 text-sm font-medium transition-colors sm:px-4 ${
                    isActive ? 'bg-ball text-arena' : 'text-muted hover:text-ink'
                  }`
                }
              >
                {t.label}
              </NavLink>
            ))}
          </nav>

          <div className="w-full md:ml-auto md:w-72">
            <PlayerSearch />
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6 sm:py-6">
        <Outlet />
      </main>
    </div>
  )
}

/** Logo: a ball drawn with its seams, no external asset. */
function BallMark() {
  return (
    <svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true">
      <circle cx="13" cy="13" r="12" fill="var(--color-ball)" />
      <g fill="none" stroke="var(--color-arena)" strokeWidth="1.4">
        <path d="M1 13h24M13 1v24" />
        <path d="M4.5 4.5c4 3.5 4 13.5 0 17M21.5 4.5c-4 3.5-4 13.5 0 17" />
      </g>
    </svg>
  )
}
