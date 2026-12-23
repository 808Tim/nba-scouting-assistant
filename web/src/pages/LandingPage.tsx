import { useQuery } from '@tanstack/react-query'
import { motion, useReducedMotion } from 'motion/react'
import { useState } from 'react'
import { Link, Navigate, useLocation, useNavigate } from 'react-router-dom'
import { api } from '../api/client'
import ThemeToggle from '../components/ThemeToggle'
import { BallMark, NavIcon } from '../components/nav'
import { TABS } from '../lib/tabs'

import type { CourtCue } from '../three/CourtHero'
import PersistentCourt from '../three/PersistentCourt'

const IDLE: CourtCue = { kind: 'idle', id: 0 }

const icon = (to: string) => TABS.find((t) => t.to === to)!.icon
const EXAMPLE = 'Who are the most underpaid guards under 25?'

/** The front door: the arena seen from the stands. Explore takes the camera down to the court. */
export default function LandingPage() {
  const reduced = useReducedMotion() ?? false
  const navigate = useNavigate()
  const [leaving, setLeaving] = useState(false)
  const health = useQuery({ queryKey: ['health'], queryFn: api.health })
  const season = useQuery({ queryKey: ['search', { sort: 'value', limit: 600 }], queryFn: () => api.search({ sort: 'value', limit: 600 }) })

  const explore = () => {
    if (reduced) return navigate('/ask')
    setLeaving(true)
    window.scrollTo({ top: 0, behavior: 'smooth' })
    // The camera starts its way down here and finishes it on the Ask screen.
    window.setTimeout(() => navigate('/ask', { state: { intro: true } }), 650)
  }

  // Old links (/?q=..., /?prefill=...) open the Ask screen as before.
  const { search } = useLocation()
  if (/[?&](q|prefill)=/.test(search)) return <Navigate to={`/ask${search}`} replace />

  const seasons = health.data?.data_seasons
  const models = health.data ? Object.keys(health.data.models).length : null

  return (
    <div className="relative min-h-screen">
      <div className="fixed inset-0" aria-hidden>
        {/* under the canvas while it loads, and instead of it if WebGL fails */}
        <div className="h-full bg-[radial-gradient(ellipse_at_70%_30%,color-mix(in_oklab,var(--color-ball)_22%,var(--color-arena))_0%,var(--color-arena)_65%)]" />
        <PersistentCourt cue={IDLE} view={leaving ? 'mid' : 'far'} still={!!reduced} />
      </div>
      {/* darkens the left side, where the text sits, and the bottom, where the cards scroll in;
          z-index 1, like the copy below: both stay over the court while it flies back from Ask */}
      <div className="pointer-events-none fixed inset-0 z-[1]" aria-hidden>
        <motion.div
          initial={reduced ? false : { opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.6 }}
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              'linear-gradient(90deg, color-mix(in oklab, var(--color-arena) 92%, transparent) 0%, color-mix(in oklab, var(--color-arena) 60%, transparent) 38%, transparent 70%), linear-gradient(0deg, color-mix(in oklab, var(--color-arena) 95%, transparent) 0%, transparent 35%)',
          }}
        />
      </div>

      <motion.div
        className="relative z-[2]"
        initial={reduced ? false : { opacity: 0, y: 12 }}
        animate={leaving ? { opacity: 0, y: -24, filter: 'blur(6px)' } : { opacity: 1, y: 0, filter: 'blur(0px)' }}
        transition={{ duration: 0.55, ease: [0.4, 0, 0.2, 1] }}
      >
        <section className="mx-auto flex min-h-[100svh] max-w-[1440px] flex-col px-5 pt-6 pb-10 sm:px-10">
          <div className="flex items-center gap-2.5">
            <BallMark />
            <span className="font-display text-xl font-extrabold tracking-wide">Scout</span>
            <ThemeToggle className="ml-auto" />
          </div>

          <div className="my-auto max-w-xl py-16">
            <motion.h1
              className="scoreboard text-[clamp(4.5rem,13vw,10rem)] leading-[0.85]"
              initial={reduced ? false : { opacity: 0, y: 30 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.8, ease: [0.2, 0.7, 0.2, 1] }}
            >
              Scout
            </motion.h1>
            <motion.div
              initial={reduced ? false : { opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.7, delay: 0.25, ease: [0.2, 0.7, 0.2, 1] }}
            >
              <p className="mt-5 text-lg text-ink/85 sm:text-xl">
                An NBA scouting assistant. Ask about any player in plain English: it looks up the numbers, forecasts the
                next seasons, prices the contract, and checks every figure before it answers.
              </p>
              <div className="mt-8 flex flex-wrap items-center gap-5">
                <button
                  type="button"
                  onClick={explore}
                  className="group inline-flex items-center gap-3 rounded-full bg-ball py-2 pr-6 pl-2 text-base font-semibold text-on-ball transition hover:brightness-110"
                >
                  <span className="grid h-9 w-9 place-items-center rounded-full bg-arena/90 transition-transform duration-500 group-hover:rotate-180">
                    <BallMark size={22} />
                  </span>
                  Explore
                </button>
                <Link to="/players" className="text-sm text-muted underline-offset-4 hover:text-ink hover:underline">
                  or browse the players
                </Link>
              </div>
            </motion.div>
          </div>

          <dl className="flex flex-wrap gap-x-10 gap-y-4 text-sm">
            <Figure value={seasons ? `${seasons[0]} – ${seasons[1]}` : '…'} label="seasons of box scores and salaries" />
            <Figure value={season.data ? String(season.data.players.length) : '…'} label={`players in ${health.data?.live_season ?? 'this season'}`} />
            <Figure value={models != null ? String(models) : '…'} label="models behind the answers" />
          </dl>
        </section>

        <section className="mx-auto max-w-[1440px] px-5 pb-20 sm:px-10" aria-label="What you can do">
          <div className="grid gap-4 md:grid-cols-3">
            <Feature to={`/ask?prefill=${encodeURIComponent(EXAMPLE)}`} icon={icon('/ask')} title="Ask in plain English" className="md:col-span-2">
              <p>Players, fair salaries, look-alikes, draft picks. The question is turned into a query, and the answer comes from the data tables.</p>
              <p className="mt-4 rounded-2xl bg-sink/35 px-4 py-3 text-ink/90 ring-1 ring-fg/8">
                <span className="text-muted">Try: </span>
                {EXAMPLE}
              </p>
            </Feature>
            <Feature to="/ask" icon="M3 9.5 7 13l8-8.5" title="Every number is checked">
              <p>
                The language model only writes the sentences.{' '}
                <span className="border-b border-dotted border-good text-ink">Each figure in them</span> is matched against the data
                before you see it, and shows where it came from.
              </p>
            </Feature>
            <Feature to="/compare" icon={icon('/compare')} title="Put two players head to head">
              <p>This season, the two-year forecast, the price, and their careers compared at the same age.</p>
            </Feature>
            <Feature to="/simulator" icon={icon('/simulator')} title="Simulate a career" className="md:col-span-2">
              <p>
                Pick a player or a draft slot and see the likely range of his first five seasons: box plus-minus and salary,
                with a real career drawn over the projection for players who have already played them.
              </p>
            </Feature>
          </div>
        </section>
      </motion.div>
    </div>
  )
}

function Figure({ value, label }: { value: string; label: string }) {
  return (
    <div>
      <dt className="sr-only">{label}</dt>
      <dd className="scoreboard text-3xl">{value}</dd>
      <dd className="mt-1 text-muted">{label}</dd>
    </div>
  )
}

function Feature({ to, icon, title, children, className = '' }: {
  to: string
  icon: string
  title: string
  children: React.ReactNode
  className?: string
}) {
  return (
    <Link to={to} className={`panel group block p-6 text-muted transition-colors hover:border-ball/40 ${className}`}>
      <div className="flex items-center gap-3 text-ink">
        <span className="grid h-9 w-9 place-items-center rounded-full bg-ball/12 text-ball ring-1 ring-ball/25">
          <NavIcon d={icon} />
        </span>
        <h2 className="font-display text-2xl font-bold">{title}</h2>
      </div>
      <div className="mt-4 max-w-prose">{children}</div>
    </Link>
  )
}
