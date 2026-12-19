// Procedural textures and geometry for the hero court. Units are metres, NBA dimensions.
// Origin: rim centre projected on the floor; +z runs from the basket towards half court.
import * as THREE from 'three'

export const RIM_Y = 3.05
export const RIM_R = 0.2286
export const BALL_R = 0.12
export const BASELINE_Z = -1.575
export const COURT_W = 15.24
export const COURT_D = 14.33 // baseline to half-court line

const PX_PER_M = 96

/** Maple half court with lines, painted on a canvas. */
export function courtTexture(): THREE.CanvasTexture {
  const w = Math.round(COURT_W * PX_PER_M)
  const h = Math.round(COURT_D * PX_PER_M)
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  const g = c.getContext('2d')!
  const X = (x: number) => (x + COURT_W / 2) * PX_PER_M
  const Z = (z: number) => (z - BASELINE_Z) * PX_PER_M
  const M = (m: number) => m * PX_PER_M

  // Planks run along the court; small random tone shifts read as wood under the spotlight.
  g.fillStyle = '#7a5532'
  g.fillRect(0, 0, w, h)
  const plank = M(0.075)
  let seed = 7
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647)
  for (let x = 0; x < w; x += plank) {
    let z = -rnd() * M(3)
    while (z < h) {
      const len = M(1.5 + rnd() * 2.5)
      const tone = 0.82 + rnd() * 0.3
      g.fillStyle = `rgb(${122 * tone},${85 * tone},${50 * tone})`
      g.fillRect(x, z, plank - 1, len - 1)
      z += len
    }
  }

  // Painted key, darker and slightly orange.
  g.fillStyle = 'rgba(120, 45, 10, 0.55)'
  g.fillRect(X(-2.44), Z(BASELINE_Z), M(4.88), M(5.8))

  g.strokeStyle = 'rgba(244, 236, 222, 0.85)'
  g.lineWidth = M(0.05)
  g.lineCap = 'butt'
  const line = (x1: number, z1: number, x2: number, z2: number) => {
    g.beginPath()
    g.moveTo(X(x1), Z(z1))
    g.lineTo(X(x2), Z(z2))
    g.stroke()
  }
  const arc = (r: number, a0: number, a1: number, cz = 0, dashed = false) => {
    g.setLineDash(dashed ? [M(0.35), M(0.3)] : [])
    g.beginPath()
    g.arc(X(0), Z(cz), M(r), a0, a1)
    g.stroke()
    g.setLineDash([])
  }

  // Boundary and half-court line.
  g.strokeRect(X(-COURT_W / 2) + g.lineWidth / 2, Z(BASELINE_Z) + g.lineWidth / 2, M(COURT_W) - g.lineWidth, M(COURT_D))
  // Key and free-throw circle.
  const ftZ = BASELINE_Z + 5.8
  g.strokeRect(X(-2.44), Z(BASELINE_Z), M(4.88), M(5.8))
  arc(1.8, 0, Math.PI, ftZ)
  arc(1.8, Math.PI, 2 * Math.PI, ftZ, true)
  // Restricted area.
  arc(1.22, 0, Math.PI)
  // Three-point line: corners, then the arc around the rim.
  const cornerZ = Math.sqrt(7.24 ** 2 - 6.7 ** 2)
  line(-6.7, BASELINE_Z, -6.7, cornerZ)
  line(6.7, BASELINE_Z, 6.7, cornerZ)
  const a = Math.atan2(cornerZ, 6.7)
  arc(7.24, a, Math.PI - a)
  // Centre circle (half of it is on this half).
  arc(1.8, Math.PI, 2 * Math.PI, BASELINE_Z + COURT_D)

  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 8
  return tex
}

/** Orange ball with pebble grain and black seams (equirectangular map). */
export function ballTexture(): THREE.CanvasTexture {
  const w = 1024
  const h = 512
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  const g = c.getContext('2d')!
  g.fillStyle = '#d4621c'
  g.fillRect(0, 0, w, h)
  for (let i = 0; i < 9000; i++) {
    g.fillStyle = Math.random() > 0.5 ? 'rgba(0,0,0,0.08)' : 'rgba(255,190,140,0.07)'
    g.fillRect(Math.random() * w, Math.random() * h, 2, 2)
  }
  g.strokeStyle = '#1a1009'
  g.lineWidth = 9
  // Equator and one meridian (a great circle shows as two vertical lines).
  g.beginPath()
  g.moveTo(0, h / 2)
  g.lineTo(w, h / 2)
  g.moveTo(w / 4, 0)
  g.lineTo(w / 4, h)
  g.moveTo((3 * w) / 4, 0)
  g.lineTo((3 * w) / 4, h)
  g.stroke()
  // The two curved side seams.
  for (const cx of [0, w / 2, w]) {
    g.beginPath()
    for (let y = 0; y <= h; y += 4) {
      const lat = (y / h - 0.5) * Math.PI
      const x = cx + Math.cos(lat) * w * 0.12 * (cx === w ? -1 : 1)
      if (y === 0) g.moveTo(x, y)
      else g.lineTo(x, y)
    }
    g.stroke()
    if (cx === w / 2) {
      g.beginPath()
      for (let y = 0; y <= h; y += 4) {
        const lat = (y / h - 0.5) * Math.PI
        const x = cx - Math.cos(lat) * w * 0.12
        if (y === 0) g.moveTo(x, y)
        else g.lineTo(x, y)
      }
      g.stroke()
    }
  }
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

/** Diamond-mesh net hanging from the rim: line segments from y = 0 down to y = -0.42. */
export function netGeometry(): THREE.BufferGeometry {
  const N = 12
  const rings = [
    { y: 0, r: RIM_R },
    { y: -0.14, r: 0.195 },
    { y: -0.28, r: 0.165 },
    { y: -0.42, r: 0.14 },
  ]
  const at = (k: number, i: number) => {
    const ang = ((i + 0.5 * (k % 2)) * 2 * Math.PI) / N
    return [Math.cos(ang) * rings[k].r, rings[k].y, Math.sin(ang) * rings[k].r]
  }
  const pts: number[] = []
  for (let k = 0; k < rings.length - 1; k++) {
    for (let i = 0; i < N; i++) {
      const j = k % 2 === 0 ? (i - 1 + N) % N : (i + 1) % N
      pts.push(...at(k, i), ...at(k + 1, i))
      pts.push(...at(k, i), ...at(k + 1, j))
    }
  }
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3))
  return geo
}

/** Faint warm points in the dark stands behind the basket. */
export function crowdGeometry(count = 1400): THREE.BufferGeometry {
  const pos: number[] = []
  const col: number[] = []
  let seed = 11
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647)
  for (let i = 0; i < count; i++) {
    const row = rnd()
    pos.push((rnd() - 0.5) * 34, 1.6 + row * 9, -7 - row * 7 - rnd() * 1.5)
    const warm = rnd()
    col.push(0.55 + warm * 0.45, 0.42 + warm * 0.3, 0.3 + warm * 0.15)
  }
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
  geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3))
  return geo
}
