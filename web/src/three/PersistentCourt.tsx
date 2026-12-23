// One 3D court for the whole app, created once and kept alive between pages.
//
// Creating a WebGL context and compiling the shaders takes 200-400 ms of blocked main thread,
// and destroying it on the way out another ~250 ms: that was the freeze when opening or leaving
// the Ask page. Here the canvas lives in its own small React root. A page that shows the court
// renders <PersistentCourt> as a placeholder; the canvas element is moved into it (moving a DOM
// node keeps its WebGL context) and paused again when the page goes away.
//
// Between two pages that both show the court (landing <-> Ask) the frame flies: the canvas leaves
// the old slot for a fixed layer on top of the page background and its box glides from the old
// slot's place and size to the new one's (full screen -> the Ask card, and back), re-rendered at
// every size, while the new page's interface appears over it. Then it settles into the new slot.
import { Suspense, lazy, useLayoutEffect, useRef, useSyncExternalStore } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import ErrorBoundary from '../components/ErrorBoundary'
import { canvasApi, lens, state, subscribe, update, type CourtProps } from './courtStore'

const CourtHero = lazy(() => import('./CourtHero'))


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

// ---- the flight between two slots
// The canvas is never resized mid-flight (a WebGL resize at a high pixel ratio costs ~100 ms a
// frame on a laptop). It covers the whole viewport in a fixed layer; a clip-path cuts out the
// moving frame and the camera renders as if the canvas were that frame (lens, setViewOffset).
// Each frame's step runs inside the court's own render loop (CourtHero calls lens.step), so the
// clip and the picture always move together. Only on landing is the canvas resized, and the frame
// drawn at once.
const FLIGHT_MS = 850
const HANDOVER_MS = 300 // a new slot that appears this soon after the old one went takes the flight
type Box = { left: number; top: number; width: number; height: number; radius: number }
let left: (Box & { at: number }) | null = null // where the court was when its page went away
let flight: { land: (inFrame?: boolean) => void; stop: () => Box } | null = null
let pendingDraw: HTMLElement | null = null // a slot attached without a flight, to size and draw once

const boxOf = (slot: HTMLElement): Box => {
  const r = slot.getBoundingClientRect()
  const frame = slot.parentElement ? getComputedStyle(slot.parentElement) : null
  return { left: r.left, top: r.top, width: r.width, height: r.height, radius: parseFloat(frame?.borderTopLeftRadius ?? '') || 0 }
}
const same = (a: Box, b: Box) =>
  Math.abs(a.left - b.left) + Math.abs(a.top - b.top) + Math.abs(a.width - b.width) + Math.abs(a.height - b.height) < 4
const ease = (k: number) => (k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2) // ease-in-out cubic
const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

function fly(h: HTMLDivElement, from: Box, to: HTMLElement): boolean {
  if (!canvasApi.snap) return false // the canvas is not there yet: no flight, just attach
  const layer = document.createElement('div')
  layer.setAttribute('aria-hidden', 'true')
  // under the page content (main and the landing copy sit at z-index 1+), over the page background
  layer.style.cssText = 'position:fixed;inset:0;z-index:0;overflow:hidden;pointer-events:none'
  document.body.appendChild(layer)
  layer.appendChild(h)
  const W = layer.clientWidth
  const H = layer.clientHeight

  let k = 0
  let prev: number | null = null
  let b = boxOf(to)
  let frame = 0
  let cur: Box = from
  const place = () => {
    // the target is re-measured every few frames (the new page may still be settling), not every
    // frame: each measurement forces a layout of the whole page
    if (++frame % 4 === 0) b = boxOf(to)
    const e = ease(k)
    const mix = (x: number, z: number) => x + (z - x) * e
    cur = { left: mix(from.left, b.left), top: mix(from.top, b.top), width: mix(from.width, b.width), height: mix(from.height, b.height), radius: mix(from.radius, b.radius) }
    layer.style.clipPath = `inset(${cur.top}px ${W - cur.left - cur.width}px ${H - cur.top - cur.height}px ${cur.left}px round ${cur.radius}px)`
    lens.box = cur
  }
  const done = () => {
    clearTimeout(safety)
    lens.step = null
    lens.box = null
    layer.remove()
    flight = null
    update({ flying: false })
  }
  // inFrame: called from the render loop, which draws right after; otherwise draw now
  const land = (inFrame = false) => {
    to.appendChild(h)
    done()
    const r = to.getBoundingClientRect()
    canvasApi.snap?.(r.width, r.height, !inFrame)
  }
  const stop = (): Box => {
    done()
    return cur
  }
  lens.step = (now: number) => {
    // progress advances by frame time, at most 50 ms a frame: a stall while the new page mounts
    // pauses the flight instead of skipping part of it
    k = Math.min(1, k + (prev === null ? 0 : Math.min(Math.max(now - prev, 0), 50)) / FLIGHT_MS)
    prev = now
    if (k < 1) place()
    else land(true)
  }
  // if the court stops drawing (a lost context), land anyway
  const safety = window.setTimeout(() => flight?.land(), FLIGHT_MS * 4)
  flight = { land, stop }
  place()
  canvasApi.snap(W, H, true) // full-viewport canvas (a no-op when it already is), drawn through the lens
  update({ flying: true })
  return true
}

/** Placeholder that fills its (positioned) parent with the shared court. */
export default function PersistentCourt(props: CourtProps) {
  const slot = useRef<HTMLDivElement>(null)

  // Attach the canvas while this page is on screen; detach and pause it when the page goes.
  useLayoutEffect(() => {
    const h = ensureHost()
    const el = slot.current!
    const from = left
    left = null
    flight?.land() // a flight still under way ends where it was going
    const flies = from && performance.now() - from.at < HANDOVER_MS && !reducedMotion() && !same(from, boxOf(el))
    if (!(flies && fly(h, from, el))) {
      el.appendChild(h)
      lens.cut = true
      pendingDraw = el
    }
    return () => {
      // leaving mid-flight (or StrictMode's test unmount): the next slot flies on from where it was
      if (flight) left = { ...flight.stop(), at: performance.now() }
      else if (h.parentElement === el) left = { ...boxOf(el), at: performance.now() }
      h.remove()
      update({ paused: true })
    }
  }, [])

  // Pass the props on every render (the cue changes while a question is answered).
  useLayoutEffect(() => {
    update({ props, paused: false })
    // Attached without a flight: the canvas may still have the old page's size (the Ask card) and
    // show its last frame. Resize it to this slot and draw one frame with this page's camera before
    // the page paints. A microtask: the court's own React root re-renders with these props first.
    const el = pendingDraw
    pendingDraw = null
    if (el) {
      queueMicrotask(() => {
        const r = el.getBoundingClientRect()
        if (r.width > 0 && r.height > 0) canvasApi.snap?.(r.width, r.height, true)
      })
    }
  })

  return <div ref={slot} className="absolute inset-0" aria-hidden />
}
