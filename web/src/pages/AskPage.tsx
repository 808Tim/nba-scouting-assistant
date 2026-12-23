import { useMutation } from '@tanstack/react-query'
import { motion, useReducedMotion } from 'motion/react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { useLocation, useSearchParams } from 'react-router-dom'
import { api } from '../api/client'
import type { AskResponse } from '../api/types'
import AnswerCard, { type Turn } from '../features/ask/AnswerCard'
import { BestValue, DataStatus, RisingYoung, Underpaid } from '../features/ask/SidePanels'
import { samplePlaceholder, samplePrompts } from '../lib/prompts'
import { useTypewriter } from '../lib/useTypewriter'
import type { CourtCue } from '../three/CourtHero'
import PersistentCourt from '../three/PersistentCourt'
import { useCourtFlying } from '../three/courtStore'

// three.js is ~600 KB: load it after the page itself is on screen.

function sessionId(): string {
  let id = sessionStorage.getItem('scout-session')
  if (!id) {
    id = crypto.randomUUID()
    sessionStorage.setItem('scout-session', id)
  }
  return id
}

export default function AskPage() {
  const reduced = useReducedMotion()
  // Coming from the landing page's Explore: the camera finishes its way down to the court.
  const intro = (useLocation().state as { intro?: boolean } | null)?.intro === true
  // ... while the frame shrinks from full screen into the card, the rest of the screen appears over it
  const flying = useCourtFlying()
  const arrive = intro && !reduced ? 'intro-arrive' : ''
  const [turns, setTurns] = useState<Turn[]>([])
  const [cue, setCue] = useState<CourtCue>({ kind: 'idle', id: 0 })
  const [text, setText] = useState('')
  const [samples, setSamples] = useState(() => samplePrompts())
  const [spins, setSpins] = useState(0)
  const [focused, setFocused] = useState(false)
  // Idle: the empty field types examples by itself; it stops while the person is in it.
  const typing = !text && !focused && !reduced
  const typer = useTypewriter(samplePlaceholder, typing)
  const input = useRef<HTMLInputElement>(null)

  /** An example goes into the input first, so it can be edited before asking. */
  const fill = (q: string) => {
    setText(q)
    requestAnimationFrame(() => {
      const el = input.current
      if (!el) return
      el.focus()
      el.setSelectionRange(q.length, q.length)
    })
  }
  const nextId = useRef(1)
  const waiting = useRef<number | null>(null) // turn waiting for the ball to reach the rim
  const fallbackTimer = useRef<number | undefined>(undefined)

  const update = (id: number, patch: Partial<Turn>) => setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, ...patch } : t)))

  const reveal = useCallback(() => {
    const id = waiting.current
    if (id == null) return
    waiting.current = null
    window.clearTimeout(fallbackTimer.current)
    setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, revealed: true } : t)))
  }, [])

  const mutation = useMutation({ mutationFn: (q: string) => api.ask(q, sessionId()) })

  const ask = (question: string) => {
    const q = question.trim()
    if (q.length < 3 || mutation.isPending) return
    reveal() // an answer still waiting for its shot is shown at once
    const id = nextId.current++
    setTurns((ts) => [{ id, question: q, status: 'pending', revealed: false }, ...ts])
    setText('')
    setSamples(samplePrompts())
    setCue((c) => ({ kind: 'dribble', id: c.id + 1 }))
    mutation.mutate(q, {
      onSuccess: (r: AskResponse) => {
        update(id, { status: 'done', response: r })
        if (r.type === 'clarification' || reduced) {
          update(id, { revealed: true })
          setCue((c) => ({ kind: 'idle', id: c.id + 1 }))
          return
        }
        waiting.current = id
        setCue((c) => ({ kind: r.verified ? 'swish' : 'rimout', id: c.id + 1 }))
        fallbackTimer.current = window.setTimeout(reveal, 2200) // if the canvas is not running
      },
      onError: (e) => {
        update(id, { status: 'error', revealed: true, error: e instanceof Error ? e.message : 'The request failed.' })
        setCue((c) => ({ kind: 'idle', id: c.id + 1 }))
      },
    })
  }

  // /ask?q=... asks the question on load (handy for the demo); /ask?prefill=... only puts it into the
  // input, to be edited and sent (the question buttons on a player's profile use this).
  const [params, setParams] = useSearchParams()
  const askedFromUrl = useRef(false)
  useEffect(() => {
    const q = params.get('q')
    const prefill = params.get('prefill')
    if ((!q && !prefill) || askedFromUrl.current) return
    askedFromUrl.current = true
    setParams({}, { replace: true })
    if (q) ask(q)
    else fill(prefill!)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-5 xl:grid-cols-[290px_minmax(0,1fr)_290px]">
      <div className={`order-2 grid gap-5 sm:grid-cols-2 xl:order-1 xl:grid-cols-1 xl:content-start ${arrive}`}>
        <BestValue />
        <RisingYoung />
      </div>

      <div className="order-1 min-w-0 xl:order-2">
        <section className="relative h-[320px] overflow-hidden rounded-[22px] border border-fg/10 shadow-[0_24px_60px_-24px_rgb(0_0_0/0.8)] sm:h-[400px]">
          {/* under the canvas while it loads and fades in */}
          <div className={`absolute inset-0 ${flying ? 'opacity-0' : ''}`}><HeroFallback /></div>
          <PersistentCourt cue={reduced ? { kind: 'idle', id: 0 } : cue} onArrive={reveal} from={intro ? 'mid' : undefined} still={!!reduced} />
          <div
            className="pointer-events-none absolute inset-0"
            style={{ background: 'var(--hero-scrim)' }}
          />
          <div className={`hero-copy pointer-events-none absolute bottom-12 left-6 max-w-md sm:bottom-14 sm:left-8 ${arrive}`}>
            <h1 className="scoreboard text-6xl sm:text-7xl">Ask the scout</h1>
            <p className="mt-2 text-sm text-ink/85 sm:text-base [[data-theme=light]_&]:text-white/95">
              Questions about players, salaries and draft picks, in plain English. Every number in the answer is checked
              against the data.
            </p>
          </div>
        </section>

        <form
          className={`beam z-10 mx-3 -mt-8 flex items-center gap-2 p-2 sm:mx-8 ${arrive}`}
          data-busy={mutation.isPending}
          onSubmit={(e) => {
            e.preventDefault()
            ask(text)
          }}
        >
          <div className="relative min-w-0 flex-1">
            <input
              ref={input}
              value={text}
              onChange={(e) => setText(e.target.value)}
              onFocus={() => setFocused(true)}
              onBlur={() => setFocused(false)}
              onKeyDown={(e) => {
                // the example shown in the empty field can be taken with the right arrow
                if (e.key === 'ArrowRight' && !text) {
                  e.preventDefault()
                  fill(typer.full)
                }
              }}
              aria-label="Your question"
              aria-describedby="ask-hint"
              maxLength={500}
              className="w-full bg-transparent px-4 py-3 text-base focus:outline-none focus-visible:outline-none"
            />
            {!text && (
              <span aria-hidden className="pointer-events-none absolute inset-y-0 right-2 left-4 flex items-center overflow-hidden whitespace-nowrap text-base text-muted">
                <span className="truncate">{typer.text}</span>
                {typing && <span className="caret" />}
              </span>
            )}
            <span id="ask-hint" className="sr-only">
              Example: {typer.full}. Press the right arrow to use it.
            </span>
          </div>
          <button
            type="submit"
            disabled={mutation.isPending || text.trim().length < 3}
            aria-label={mutation.isPending ? 'Thinking' : 'Ask'}
            title="Ask"
            className="grid h-11 w-11 shrink-0 place-items-center rounded-full bg-ball text-on-ball shadow-[0_0_24px_-4px_rgb(255_122_26/0.7)] transition hover:brightness-110 disabled:bg-fg/10 disabled:text-muted disabled:shadow-none"
          >
            {mutation.isPending ? (
              <span className="h-4 w-4 animate-spin rounded-full border-2 border-current border-t-transparent" />
            ) : (
              <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden>
                <path d="M9 14.5v-11M4.5 8 9 3.5 13.5 8" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            )}
          </button>
        </form>

        <div className={`mt-3 flex flex-wrap items-center gap-1.5 px-3 sm:px-8 ${arrive}`}>
          <button
            type="button"
            onClick={() => {
              setSamples(samplePrompts())
              setSpins((n) => n + 1)
            }}
            aria-label="Show other examples"
            title="Show other examples"
            className="glass grid h-[34px] w-[34px] shrink-0 place-items-center rounded-full text-muted transition-colors hover:border-fg/20 hover:text-ink"
          >
            <svg
              width="16"
              height="16"
              viewBox="0 0 16 16"
              aria-hidden
              className="transition-transform duration-500"
              style={{ transform: `rotate(${spins * 360}deg)` }}
            >
              <path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9M13.5 2.5v3h-3" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
          {/* a new set rises in one by one (each new example is a new key, so it animates in) */}
          {samples.map((s, i) => (
            <motion.button
              key={s}
              type="button"
              onClick={() => fill(s)}
              initial={reduced ? false : { opacity: 0, y: 8, filter: 'blur(4px)' }}
              animate={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
              transition={{ duration: 0.32, delay: 0.05 + i * 0.06, ease: [0.2, 0.8, 0.2, 1] }}
              className="glass rounded-chip px-2.5 py-1 text-left text-[13px] leading-5 text-muted transition-colors hover:border-ball/50 hover:text-ink"
            >
              {s}
            </motion.button>
          ))}
        </div>

        <div className="mt-6 space-y-4">
          {turns.map((t, i) => (
            <AnswerCard key={t.id} turn={t} onPick={fill} scrollOnReveal={i === 0} />
          ))}
        </div>
      </div>

      <div className={`order-3 grid gap-5 sm:grid-cols-2 xl:grid-cols-1 xl:content-start ${arrive}`}>
        <Underpaid />
        <DataStatus />
      </div>
    </div>
  )
}

function HeroFallback() {
  return <div className="h-full w-full bg-[radial-gradient(ellipse_at_60%_20%,color-mix(in_oklab,var(--color-ball)_22%,var(--color-arena))_0%,var(--color-arena)_65%)]" />
}
