// Ball paths as a queue of segments. A ballistic segment flies from p0 to p1 in T seconds
// under gravity (the start velocity follows from the endpoints); a linear one is a roll.
import { BALL_R, RIM_R, RIM_Y } from './court'

export type V3 = [number, number, number]
export type Cue = 'idle' | 'dribble' | 'swish' | 'rimout'
export type Seg = { p0: V3; p1: V3; T: number; linear?: boolean; event?: 'score' | 'rim' }

const G = -9.8
export const SPOT: V3 = [3.0, BALL_R, 0.8] // right side near the baseline, about 3 m from the rim
const HAND_Y = 1.0
const RELEASE: V3 = [SPOT[0], 2.3, SPOT[2]]
const FLOOR = BALL_R

export function position(s: Seg, t: number): V3 {
  const u = Math.min(t, s.T)
  if (s.linear) {
    const k = u / s.T
    const e = 1 - (1 - k) * (1 - k) // ease out: the roll slows down
    return [s.p0[0] + (s.p1[0] - s.p0[0]) * e, s.p0[1] + (s.p1[1] - s.p0[1]) * e, s.p0[2] + (s.p1[2] - s.p0[2]) * e]
  }
  const out: V3 = [0, 0, 0]
  for (let i = 0; i < 3; i++) {
    const g = i === 1 ? G : 0
    const v0 = (s.p1[i] - s.p0[i] - 0.5 * g * s.T * s.T) / s.T
    out[i] = s.p0[i] + v0 * u + 0.5 * g * u * u
  }
  return out
}

const near = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[2] - b[2]) < 0.3

/** Back to the shooter's hand if the ball is somewhere else. */
export function toHand(from: V3): Seg[] {
  if (near(from, SPOT) && from[1] < HAND_Y + 0.1) return []
  return [{ p0: from, p1: [SPOT[0], HAND_Y, SPOT[2]], T: 0.75 }]
}

/** Where the ball floats and spins while nothing is asked. */
export const HOVER: V3 = [SPOT[0], HAND_Y, SPOT[2]]

export const atHover = (p: V3) => near(p, HOVER) && Math.abs(p[1] - HOVER[1]) < 0.12

/** A soft pass back to the hover spot from wherever the ball is. */
export function toHover(from: V3): Seg[] {
  if (atHover(from)) return []
  return [{ p0: from, p1: HOVER, T: 0.85 }]
}

/** Height of the ball while dribbling at the spot, t in seconds. */
export function dribbleY(t: number): number {
  const period = 0.5
  return FLOOR + (HAND_Y - FLOOR) * Math.abs(Math.cos((Math.PI * t) / period))
}

export function shot(kind: 'swish' | 'rimout', from: V3): Seg[] {
  const gather: Seg = { p0: from, p1: RELEASE, T: 0.3 }
  if (kind === 'swish') {
    const top: V3 = [0, RIM_Y + 0.14, 0]
    return [
      gather,
      { p0: RELEASE, p1: top, T: 0.95, event: 'score' },
      { p0: top, p1: [0, RIM_Y - 0.6, 0.02], T: 0.26 }, // the net slows the ball
      { p0: [0, RIM_Y - 0.6, 0.02], p1: [0.15, FLOOR, 0.35], T: 0.5 },
      { p0: [0.15, FLOOR, 0.35], p1: [0.55, FLOOR, 1.35], T: 0.6 },
      { p0: [0.55, FLOOR, 1.35], p1: [0.8, FLOOR, 1.9], T: 0.34 },
      { p0: [0.8, FLOOR, 1.9], p1: [1.05, FLOOR, 2.3], T: 0.7, linear: true },
    ]
  }
  const front: V3 = [0.04, RIM_Y + 0.12, RIM_R + 0.05]
  return [
    gather,
    { p0: RELEASE, p1: front, T: 0.95, event: 'rim' },
    { p0: front, p1: [1.0, FLOOR, 1.5], T: 1.15 },
    { p0: [1.0, FLOOR, 1.5], p1: [1.6, FLOOR, 1.95], T: 0.6 },
    { p0: [1.6, FLOOR, 1.95], p1: [1.85, FLOOR, 2.15], T: 0.32 },
    { p0: [1.85, FLOOR, 2.15], p1: [2.05, FLOOR, 2.3], T: 0.7, linear: true },
  ]
}

/** Seconds from the start of a shot to the moment it reaches the rim. */
export const SHOT_ARRIVAL_S = 0.3 + 0.95
