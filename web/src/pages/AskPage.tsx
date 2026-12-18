import { useMutation } from '@tanstack/react-query'
import { useReducedMotion } from 'motion/react'
import { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api } from '../api/client'
import type { AskResponse } from '../api/types'
import ErrorBoundary from '../components/ErrorBoundary'
import AnswerCard, { type Turn } from '../features/ask/AnswerCard'
import { BestValue, DataStatus, RisingYoung, Underpaid } from '../features/ask/SidePanels'
import type { CourtCue } from '../three/CourtHero'

// three.js is ~600 KB: load it after the page itself is on screen.
const CourtHero = lazy(() => import('../three/CourtHero'))

const SAMPLES = [
  'Best value guards under 25',
  'Is Jalen Brunson overpaid?',
  'Who plays like Shai Gilgeous-Alexander but costs less?',
  "What is Victor Wembanyama's potential?",
  'Should we draft the 5th pick at age 19?',
]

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
  const [turns, setTurns] = useState<Turn[]>([])
  const [cue, setCue] = useState<CourtCue>({ kind: 'idle', id: 0 })
  const [text, setText] = useState('')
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

  // A link like /?q=Is+Jalen+Brunson+overpaid%3F asks the question on load (handy for the demo).
  const [params, setParams] = useSearchParams()
  const askedFromUrl = useRef(false)
  useEffect(() => {
    const q = params.get('q')
    if (!q || askedFromUrl.current) return
    askedFromUrl.current = true
    setParams({}, { replace: true })
    ask(q)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-5 xl:grid-cols-[290px_minmax(0,1fr)_290px]">
      <div className="order-2 grid gap-5 sm:grid-cols-2 xl:order-1 xl:grid-cols-1 xl:content-start">
        <BestValue />
        <RisingYoung />
      </div>

      <div className="order-1 min-w-0 xl:order-2">
        <section className="relative h-[320px] overflow-hidden rounded-[22px] border border-glass-edge/60 sm:h-[400px]">
          <ErrorBoundary fallback={<HeroFallback />}>
            <Suspense fallback={<HeroFallback />}>
              <CourtHero cue={reduced ? { kind: 'idle', id: 0 } : cue} onArrive={reveal} />
            </Suspense>
          </ErrorBoundary>
          <div
            className="pointer-events-none absolute inset-0"
            style={{ background: 'radial-gradient(ellipse 85% 110% at 0% 100%, rgba(14,17,22,0.96) 0%, rgba(14,17,22,0.75) 40%, transparent 75%)' }}
          />
          <div className="pointer-events-none absolute bottom-6 left-6 max-w-md sm:bottom-8 sm:left-8">
            <h1 className="scoreboard text-6xl sm:text-7xl">Ask the scout</h1>
            <p className="mt-2 text-sm text-ink/80 sm:text-base">
              Questions about players, salaries and draft picks, in plain English. Every number in the answer is checked
              against the data.
            </p>
          </div>
        </section>

        <form
          className="panel relative z-10 mx-3 -mt-5 flex items-center gap-2 p-2 shadow-2xl sm:mx-8"
          onSubmit={(e) => {
            e.preventDefault()
            ask(text)
          }}
        >
          <input
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Who are the best value centers under $20M?"
            aria-label="Your question"
            maxLength={500}
            className="min-w-0 flex-1 bg-transparent px-4 py-3 text-base placeholder:text-muted focus:outline-none"
          />
          <button
            type="submit"
            disabled={mutation.isPending || text.trim().length < 3}
            className="rounded-chip bg-ball px-6 py-3 text-sm font-semibold text-arena transition-opacity hover:brightness-110 disabled:opacity-40"
          >
            {mutation.isPending ? 'Thinking' : 'Ask'}
          </button>
        </form>

        <div className="mt-4 flex flex-wrap gap-2 px-3 sm:px-8">
          {SAMPLES.map((s) => (
            <button
              key={s}
              onClick={() => ask(s)}
              disabled={mutation.isPending}
              className="rounded-chip border border-glass-edge px-3 py-1.5 text-left text-sm text-muted transition-colors hover:border-ball hover:text-ink disabled:opacity-40"
            >
              {s}
            </button>
          ))}
        </div>

        <div className="mt-6 space-y-4">
          {turns.map((t) => (
            <AnswerCard key={t.id} turn={t} onAsk={ask} />
          ))}
        </div>
      </div>

      <div className="order-3 grid gap-5 sm:grid-cols-2 xl:grid-cols-1 xl:content-start">
        <Underpaid />
        <DataStatus />
      </div>
    </div>
  )
}

function HeroFallback() {
  return <div className="h-full w-full bg-[radial-gradient(ellipse_at_60%_20%,#3a2a1c_0%,#0e1116_65%)]" />
}
