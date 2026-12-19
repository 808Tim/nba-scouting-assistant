import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useRef } from 'react'
import type { AskAnswer, AskResponse } from '../../api/types'
import { Verdict } from '../../components/ui'
import AnswerExtras from './AnswerExtras'
import AnswerText, { type Person } from './AnswerText'

export type Turn = {
  id: number
  question: string
  status: 'pending' | 'done' | 'error'
  response?: AskResponse
  error?: string
  /** The answer is shown when the ball reaches the rim. */
  revealed: boolean
}

export default function AnswerCard({ turn, onPick, scrollOnReveal }: {
  turn: Turn
  onPick: (q: string) => void
  scrollOnReveal: boolean
}) {
  const r = turn.response
  const ref = useRef<HTMLElement>(null)
  const reduced = useReducedMotion()
  // When the answer appears, bring it into view (below the sticky header).
  // The answer appears when the ball reaches the rim; wait for the ball to drop and bounce first,
  // so the scroll does not cut the shot short.
  const animated = !reduced && turn.status === 'done' && r?.type !== 'clarification'
  useEffect(() => {
    if (!turn.revealed || !scrollOnReveal) return
    const t = window.setTimeout(
      () => ref.current?.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' }),
      animated ? 1700 : 0,
    )
    return () => window.clearTimeout(t)
  }, [turn.revealed, scrollOnReveal, reduced, animated])
  return (
    <article ref={ref} className="panel scroll-mt-24 p-6" aria-live="polite" aria-busy={turn.status === 'pending' || !turn.revealed}>
      <p className="text-sm text-muted">{turn.question}</p>

      {turn.status === 'error' && (
        <p className="mt-3 text-bad">{turn.error}</p>
      )}

      {(turn.status === 'pending' || (r && !turn.revealed)) && <Thinking />}

      {r?.type === 'clarification' && turn.revealed && (
        <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="mt-3">
          <p className="text-ink">{r.message}</p>
          <div className="mt-3 flex flex-wrap gap-2">
            {['Is Jalen Brunson overpaid?', 'Best value guards under 25'].map((q) => (
              <button key={q} onClick={() => onPick(q)} className="glass rounded-chip px-3 py-1 text-sm text-muted hover:text-ink">
                {q}
              </button>
            ))}
          </div>
        </motion.div>
      )}

      {r?.type === 'answer' && turn.revealed && (
        <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }}>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <VerifiedBadge ok={r.verified} />
            {r.understood
              .filter((u) => !u.startsWith('task:'))
              .map((u) => (
                <span key={u} className="rounded-[8px] bg-fg/[0.04] px-2 py-1 text-xs leading-none text-muted ring-1 ring-fg/8">
                  {u}
                </span>
              ))}
          </div>
          <div className="mt-3">
            <AnswerText text={r.answer} facts={r.facts} people={peopleIn(r)} />
          </div>
          {r.warning && <p className="mt-2 text-xs text-muted">{r.warning}</p>}
          <AnswerExtras answer={r} />
          <p className="mt-5 text-xs text-muted">
            {r.source.parse === 'llm' && r.source.write === 'llm' ? `Answered by ${r.model}` : 'Answered from the data tables'} in{' '}
            {r.seconds.toFixed(1)} s
          </p>
        </motion.div>
      )}
    </article>
  )
}

function VerifiedBadge({ ok }: { ok: boolean }) {
  return (
    <motion.span
      initial={{ scale: 1.5, opacity: 0 }}
      animate={{ scale: 1, opacity: 1 }}
      transition={{ type: 'spring', stiffness: 420, damping: 18 }}
      className="inline-flex"
    >
      <Verdict
        ok={ok}
        size="sm"
        title={ok ? 'Every number in the answer matches the data' : 'Some sentences failed the check and were removed'}
      >
        {ok ? 'Numbers checked' : 'Partly checked'}
      </Verdict>
    </motion.span>
  )
}

function Thinking() {
  return (
    <div className="mt-4 space-y-2.5" aria-label="Working on the answer">
      {[92, 78, 60].map((w, i) => (
        <motion.div
          key={w}
          className="h-3 rounded-full bg-glass-edge/70"
          style={{ width: `${w}%` }}
          animate={{ opacity: [0.35, 0.8, 0.35] }}
          transition={{ duration: 1.4, repeat: Infinity, delay: i * 0.15 }}
        />
      ))}
    </div>
  )
}

/** Every player the answer can name: the subject, players in the facts and in the result tables
 *  (current players link to their profile; draft analogs have no id here and are only bold). */
function peopleIn(r: AskAnswer): Person[] {
  const out: Person[] = []
  if (r.player) out.push({ name: r.player, id: r.player_id })
  for (const f of r.facts) if (f.player) out.push({ name: f.player, id: f.player_id })
  for (const rows of Object.values(r.tables))
    for (const row of rows) {
      const name = row.name
      if (typeof name !== 'string') continue
      out.push({ name, id: typeof row.player_id === 'number' ? row.player_id : null })
    }
  return out
}
