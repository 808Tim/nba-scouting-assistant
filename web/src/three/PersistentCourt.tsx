// One 3D court for the whole app, created once and kept alive between pages.
//
// Creating a WebGL context and compiling the shaders takes 200-400 ms of blocked main thread,
// and destroying it on the way out another ~250 ms: that was the freeze when opening or leaving
// the Ask page. Here the canvas lives in its own small React root. A page that shows the court
// renders <PersistentCourt> as a placeholder; the canvas element is moved into it (moving a DOM
// node keeps its WebGL context) and paused again when the page goes away.
import { Suspense, lazy, useLayoutEffect, useRef, useSyncExternalStore } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import ErrorBoundary from '../components/ErrorBoundary'
import type { CourtCue, CourtView } from './CourtHero'

const CourtHero = lazy(() => import('./CourtHero'))

export type CourtProps = {
  cue: CourtCue
  onArrive?: (kind: 'swish' | 'rimout') => void
  view?: CourtView
  from?: CourtView
  still?: boolean
}

// ---- a tiny store: the props of the page that shows the court; paused when no page does
// (the last props stay, so a paused court does not re-render)
type State = { props: CourtProps; paused: boolean }
let state: State = { props: { cue: { kind: 'idle', id: 0 } }, paused: true }
const listeners = new Set<() => void>()
function update(next: Partial<State>) {
  state = { ...state, ...next }
  listeners.forEach((l) => l())
}
const subscribe = (l: () => void) => {
  listeners.add(l)
  return () => listeners.delete(l)
}

let host: HTMLDivElement | null = null
let root: Root | null = null

function Court() {
  const { props, paused } = useSyncExternalStore(subscribe, () => state)
  return (
    <ErrorBoundary fallback={null}>
      <Suspense fallback={null}>
        <CourtHero {...props} paused={paused} />
      </Suspense>
    </ErrorBoundary>
  )
}

function ensureHost(): HTMLDivElement {
  if (!host) {
    host = document.createElement('div')
    host.style.cssText = 'position:absolute;inset:0'
    root = createRoot(host)
    root.render(<Court />)
  }
  return host
}

/** Placeholder that fills its (positioned) parent with the shared court. */
export default function PersistentCourt(props: CourtProps) {
  const slot = useRef<HTMLDivElement>(null)

  // Attach the canvas while this page is on screen; detach and pause it when the page goes.
  useLayoutEffect(() => {
    const h = ensureHost()
    slot.current?.appendChild(h)
    return () => {
      h.remove()
      update({ paused: true })
    }
  }, [])

  // Pass the props on every render (the cue changes while a question is answered).
  useLayoutEffect(() => {
    update({ props, paused: false })
  })

  return <div ref={slot} className="absolute inset-0" aria-hidden />
}
