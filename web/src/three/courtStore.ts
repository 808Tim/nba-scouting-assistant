// The shared court's state: the props of the page that shows it, paused when no page does
// (the last props stay, so a paused court does not re-render), and whether it is flying between pages.
import { useSyncExternalStore } from 'react'
import type { CourtCue, CourtView } from './CourtHero'

export type CourtProps = {
  cue: CourtCue
  onArrive?: (kind: 'swish' | 'rimout') => void
  view?: CourtView
  from?: CourtView
  still?: boolean
}

export type State = { props: CourtProps; paused: boolean; flying: boolean }
export let state: State = { props: { cue: { kind: 'idle', id: 0 } }, paused: true, flying: false }
const listeners = new Set<() => void>()
export function update(next: Partial<State>) {
  state = { ...state, ...next }
  listeners.forEach((l) => l())
}
export const subscribe = (l: () => void) => {
  listeners.add(l)
  return () => listeners.delete(l)
}

/** True while the court flies between pages: the new slot's own backdrop should stay out of the way. */
export function useCourtFlying(): boolean {
  return useSyncExternalStore(subscribe, () => state.flying)
}


/** While the court flies between pages: the frame it shows, in canvas pixels, and the per-frame
 * step of the flight. CourtHero runs the step first in each frame, then renders as if the canvas
 * were this box (the canvas keeps its size; see PersistentCourt). */
export const lens: {
  box: { left: number; top: number; width: number; height: number } | null
  step: ((now: number) => void) | null
  /** The court was attached to a page without a flight: the camera jumps to that page's view
   * instead of gliding there from wherever the last page left it. */
  cut: boolean
} = {
  box: null,
  step: null,
  cut: false,
}

/** Set by the canvas once it exists: resize it to w x h now, and draw a frame at once if asked
 * (so no blank or cropped frame shows between the resize and the next render). */
export const canvasApi: { snap: ((w: number, h: number, draw: boolean) => void) | null } = { snap: null }
