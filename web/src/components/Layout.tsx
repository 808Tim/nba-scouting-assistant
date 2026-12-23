import { motion } from 'motion/react'
import { NavLink, useLocation } from 'react-router-dom'
import { TABS } from '../lib/tabs'
import ErrorBoundary from './ErrorBoundary'
import { BallMark, NavIcon } from './nav'
import PageSlide from './PageSlide'
import PlayerSearch from './PlayerSearch'
import ThemeToggle from './ThemeToggle'

export default function Layout() {
  const location = useLocation()
  const intro = (location.state as { intro?: boolean } | null)?.intro === true
  return (
    <div className="min-h-screen">
      {/* Floating glass bar: content scrolls underneath and shows through, blurred. */}
      <header className="sticky top-0 z-40 px-3 pt-3 sm:px-6">
        <div className={`liquid-thin mx-auto ${intro ? 'intro-arrive' : ''} flex max-w-[1392px] flex-wrap items-center gap-x-6 gap-y-2 rounded-[28px]! px-3 py-2 sm:rounded-full! sm:px-4`}>
          <NavLink to="/" className="flex items-center gap-2.5 pl-1" aria-label="Scout, home">
            <BallMark />
            <span className="font-display text-xl font-extrabold tracking-wide">Scout</span>
          </NavLink>

          <nav aria-label="Main" className="-mx-1 min-w-0 flex-1 overflow-x-auto px-1 md:flex-none">
            <ul className="flex w-max gap-0.5 rounded-full bg-sink/25 p-1 shadow-[inset_0_1px_2px_rgb(0_0_0/0.45),inset_0_0_0_1px_rgb(255_255_255/0.05)]">
              {TABS.map((t) => (
                <li key={t.to}>
                  <NavLink
                    to={t.to}
                    className={({ isActive }) =>
                      `relative flex items-center gap-2 rounded-full px-3 py-1.5 text-sm font-medium transition-colors sm:px-4 ${
                        isActive ? 'text-ink' : 'text-muted hover:text-ink'
                      }`
                    }
                  >
                    {({ isActive }) => (
                      <>
                        {isActive && (
                          // One lens shared by all tabs: motion moves it to the new tab and
                          // stretches it on the way, so it reads as one drop of glass sliding.
                          <motion.span
                            layoutId="nav-lens"
                            className="lens absolute inset-0 rounded-full"
                            transition={{ type: 'spring', stiffness: 420, damping: 32, mass: 0.9 }}
                          />
                        )}
                        <NavIcon d={t.icon} className="relative" />
                        <span className="relative">{t.label}</span>
                      </>
                    )}
                  </NavLink>
                </li>
              ))}
            </ul>
          </nav>

          <div className="flex w-full items-center gap-2 md:ml-auto md:w-auto">
            <div className="min-w-0 flex-1 md:w-72 md:flex-none">
              <PlayerSearch />
            </div>
            <ThemeToggle />
          </div>
        </div>
      </header>

      {/* z-index 1: over the 3D court while it flies in from the landing page (PersistentCourt) */}
      <main className="relative z-[1] mx-auto max-w-[1440px] px-4 py-5 sm:px-6 sm:py-6">
        {/* a page that fails to draw shows a note, not a blank screen; resets on the next page */}
        <ErrorBoundary key={location.pathname} fallback={<PageFailed />}>
          <PageSlide />
        </ErrorBoundary>
      </main>
    </div>
  )
}

function PageFailed() {
  return (
    <div className="panel p-8">
      <h1 className="scoreboard text-5xl">Something went wrong</h1>
      <p className="mt-3 text-muted">This page could not be drawn. Try another player or page, or reload.</p>
    </div>
  )
}
