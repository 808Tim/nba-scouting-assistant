import { useEffect, useState } from 'react'

/**
 * Types a phrase letter by letter, holds it, erases it, then types the next one.
 * `next` gives the phrases; while `running` is false the current phrase stays shown in full.
 */
export function useTypewriter(next: () => string, running: boolean): { text: string; full: string } {
  const [full, setFull] = useState(next)
  const [n, setN] = useState(0)
  const [phase, setPhase] = useState<'type' | 'hold' | 'erase'>('type')

  useEffect(() => {
    if (!running) return
    let delay: number
    let step: () => void
    if (phase === 'type') {
      if (n >= full.length) {
        delay = 2200
        step = () => setPhase('erase')
      } else {
        delay = 38 + Math.random() * 55 // uneven, like a person typing
        step = () => setN(n + 1)
      }
    } else if (phase === 'erase') {
      if (n <= 0) {
        delay = 350
        step = () => {
          setFull(next())
          setPhase('type')
        }
      } else {
        delay = 16
        step = () => setN(n - 1)
      }
    } else {
      delay = 0
      step = () => setPhase('erase')
    }
    const t = window.setTimeout(step, delay)
    return () => window.clearTimeout(t)
  }, [running, phase, n, full, next])

  return { text: running ? full.slice(0, n) : full, full }
}
