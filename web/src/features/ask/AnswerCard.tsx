import { motion } from 'motion/react'
import type { AskResponse } from '../../api/types'
import AnswerExtras from './AnswerExtras'
import AnswerText from './AnswerText'

export type Turn = {
  id: number
  question: string
  status: 'pending' | 'done' | 'error'
  response?: AskResponse
  error?: string
  /** The answer is shown when the ball reaches the rim. */
  revealed: boolean
}

export default function AnswerCard({ turn, onAsk }: { turn: Turn; onAsk: (q: string) => void }) {
  const r = turn.response
  return (
    <article className="panel p-6" aria-live="polite" aria-busy={turn.status === 'pending' || !turn.revealed}>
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
              <button key={q} onClick={() => onAsk(q)} className="rounded-chip border border-glass-edge px-3 py-1 text-sm text-muted hover:border-ball hover:text-ink">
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
                <span key={u} className="rounded-chip bg-glass-edge/60 px-2.5 py-0.5 text-xs text-muted">
                  {u}
                </span>
              ))}
          </div>
          <div className="mt-3">
            <AnswerText text={r.answer} facts={r.facts} />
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
      initial={{ scale: 1.6, opacity: 0 }}
      animate={{ scale: 1, opacity: 1 }}
      transition={{ type: 'spring', stiffness: 420, damping: 18 }}
      className={`inline-flex items-center gap-1.5 rounded-chip px-2.5 py-0.5 text-xs font-semibold ${
        ok ? 'bg-good/15 text-good ring-1 ring-good/40' : 'bg-bad/15 text-bad ring-1 ring-bad/40'
      }`}
      title={ok ? 'Every number in the answer matches the data' : 'Some sentences failed the check and were removed'}
    >
      <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden>
        {ok ? (
          <path d="M2 6.5 4.8 9 10 3" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        ) : (
          <path d="M3 3l6 6M9 3 3 9" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
        )}
      </svg>
      {ok ? 'Numbers checked' : 'Partly checked'}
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
