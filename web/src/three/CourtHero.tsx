// The hero: a dark arena, one spotlit half court and a ball that answers the question.
// dribble = the scout is thinking; swish = the answer passed the verifier; rimout = it did not.
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { useTheme } from '../lib/theme'
import { canvasApi, lens } from './courtStore'
import { BALL_R, BASELINE_Z, COURT_D, COURT_W, RIM_R, RIM_Y, ballTexture, courtTexture, crowdGeometry, netGeometry } from './court'
import { HOVER, SHOT_ARRIVAL_S, SPOT, type Cue, type Seg, type V3, atHover, dribbleY, position, shot, toHand, toHover } from './shots'

export type CourtCue = { kind: Cue; id: number }
/** far: the whole half court from the stands (landing); near: the shooter and the hoop (Ask). */
export type CourtView = 'far' | 'mid' | 'near'

type Props = {
  cue: CourtCue
  /** Called when the ball reaches the rim: swish or rim hit. */
  onArrive?: (kind: 'swish' | 'rimout') => void
}

export default function CourtHero({ cue, onArrive, view = 'near', from, still = false, paused = false }: Props & {
  view?: CourtView
  /** Where the camera starts, if not at `view`: it then glides there. */
  from?: CourtView
  /** No drift or glide (reduced motion). */
  still?: boolean
  /** No page shows the court now: stop rendering, keep the scene (see PersistentCourt). */
  paused?: boolean
}) {
  // Light theme: the house lights are on (light hall, bright ambient, no visible beam).
  const light = useTheme() === 'light'
  const hall = light ? '#eef2f6' : '#0e1116'
  // The first frame waits for the shaders, compiled off the main thread (see Warmup);
  // then the canvas fades in: no freeze and no hard pop when the page opens.
  const [ready, setReady] = useState(false)
  const [shown, setShown] = useState(false)
  return (
    <Canvas
      style={{ opacity: shown ? 1 : 0, transition: `opacity ${still ? 250 : 900}ms ease-out` }}
      frameloop={ready && !paused ? 'always' : 'never'}
      shadows
      dpr={[1, 2]}
      camera={{ position: [-3.0, 2.5, 7.4], fov: 40, near: 0.1, far: 80 }}
      gl={{ antialias: true, powerPreference: 'high-performance' }}
      onCreated={({ gl }) => {
        gl.toneMapping = THREE.ACESFilmicToneMapping
        gl.toneMappingExposure = 1.05
      }}
    >
      <Warmup
        onReady={() => {
          setReady(true)
          requestAnimationFrame(() => requestAnimationFrame(() => setShown(true)))
        }}
      />
      <color attach="background" args={[hall]} />
      <fog attach="fog" args={[hall, view === 'near' ? 12 : 20, view === 'near' ? 30 : 46]} />
      <Exposure value={light ? 0.9 : 1.05} />
      <Flight />
      <CameraRig view={view} from={still ? undefined : from} still={still} />
      <Lights light={light} />
      <Floor light={light} />
      <Hoop cue={cue} light={light} />
      <Ball cue={cue} onArrive={onArrive} still={still} />
      <points geometry={useMemo(() => crowdGeometry(), [])}>
        <pointsMaterial size={0.06} vertexColors transparent opacity={light ? 0.18 : 0.3} sizeAttenuation depthWrite={false} />
      </points>
    </Canvas>
  )
}

/**
 * Compiles every material of the scene before the first frame. compileAsync lets the GPU driver
 * compile in parallel (KHR_parallel_shader_compile) instead of blocking the page for a few hundred
 * ms on the first render. Shadow-pass shaders still compile on that render, but they are small.
 */
function Warmup({ onReady }: { onReady: () => void }) {
  const { gl, scene, camera } = useThree()
  const done = useRef(onReady)
  useEffect(() => {
    let live = true
    gl.compileAsync(scene, camera)
      .catch(() => undefined) // a failed warm-up only means the first frame compiles as before
      .then(() => live && done.current())
    return () => {
      live = false
    }
  }, [gl, scene, camera])
  return null
}

/** Runs the page-to-page flight's step before the camera moves, and lets it resize the canvas
 * and draw at once (see PersistentCourt). Mounted before CameraRig: frame callbacks run in order. */
function Flight() {
  const { setSize, advance } = useThree()
  useEffect(() => {
    canvasApi.snap = (w, h, draw) => {
      setSize(w, h) // r3f resizes the renderer and the camera synchronously
      if (draw) advance(performance.now())
    }
    return () => {
      canvasApi.snap = null
    }
  }, [setSize, advance])
  useFrame(() => lens.step?.(performance.now()))
  return null
}

type Pose = { pos: V3; look: V3; fov: number }

/** Camera for each view; a wider lens and a step back on narrow screens. */
function pose(view: CourtView, aspect: number): Pose {
  const narrow = aspect < 1.3
  if (view === 'far') {
    return narrow
      ? { pos: [4.5, 9.5, 21], look: [0.6, 0.6, 3.2], fov: 50 }
      : { pos: [-4.5, 7.2, 17.5], look: [-4.2, 1.2, 3.4], fov: 38 }
  }
  if (view === 'mid') {
    return narrow
      ? { pos: [4.2, 4.5, 13], look: [0.8, 1.4, 1.6], fov: 50 }
      : { pos: [0.5, 4.6, 11.5], look: [-1.2, 1.6, 1.6], fov: 40 }
  }
  // over the shooter's shoulder: the ball in front, the hoop behind it
  return narrow
    ? { pos: [4.0, 1.8, 7.0], look: [1.5, 1.4, 0.3], fov: 50 }
    : { pos: [4.5, 1.85, 5.2], look: [0.6, 1.65, 0.2], fov: 42 }
}

/** Glides the camera towards the pose of the current view; the far view drifts slowly. */
function CameraRig({ view, from, still }: { view: CourtView; from?: CourtView; still: boolean }) {
  const look = useRef(new THREE.Vector3())
  const first = useRef(true)
  const goal = useRef({ pos: new THREE.Vector3(), look: new THREE.Vector3() })
  useFrame((state, dtRaw) => {
    // three.js cameras are mutable objects: moving them every frame is the r3f way.
    const cam = state.camera as THREE.PerspectiveCamera
    // flying between pages: the camera frames the lens box, not the whole canvas
    const box = lens.box
    // the live size: a landing flight may have resized the canvas earlier in this very frame
    const size = state.get().size
    const aspect = box ? box.width / box.height : size.width / size.height
    const p = pose(view, aspect)
    const g = goal.current
    g.pos.set(...p.pos)
    g.look.set(...p.look)
    if (view === 'far' && !still) {
      const t = state.clock.elapsedTime
      g.pos.x += Math.sin(t * 0.12) * 1.6
      g.pos.y += Math.sin(t * 0.09) * 0.4
    }
    if (first.current || lens.cut) {
      first.current = false
      lens.cut = false
      const s = pose(from ?? view, aspect)
      cam.position.set(...s.pos)
      look.current.set(...s.look)
      cam.fov = s.fov
    }
    const dt = Math.min(dtRaw, 1 / 30)
    const k = still ? 1 : 1 - Math.exp(-dt * (view === 'far' ? 1.2 : 2.4))
    cam.position.lerp(g.pos, k)
    look.current.lerp(g.look, k)
    cam.fov += (p.fov - cam.fov) * k
    cam.lookAt(look.current)
    cam.aspect = aspect
    if (box) cam.setViewOffset(box.width, box.height, -box.left, -box.top, size.width, size.height)
    else if (cam.view?.enabled) cam.clearViewOffset()
    cam.updateProjectionMatrix()
  })
  return null
}

function Lights({ light }: { light: boolean }) {
  const spot = useRef<THREE.SpotLight>(null)
  const target = useMemo(() => {
    const o = new THREE.Object3D()
    o.position.set(0.6, 0, 1.9)
    return o
  }, [])
  const spot2 = useRef<THREE.SpotLight>(null)
  const target2 = useMemo(() => {
    const o = new THREE.Object3D()
    o.position.set(SPOT[0], 0, SPOT[2])
    return o
  }, [])
  useEffect(() => {
    if (spot.current) spot.current.target = target
    if (spot2.current) spot2.current.target = target2
  }, [target, target2])
  return (
    <>
      <primitive object={target} />
      <primitive object={target2} />
      {/* a smaller pool of light on the shooter's spot, where the ball waits */}
      <spotLight
        ref={spot2}
        position={[SPOT[0] + 0.6, 7.5, SPOT[2] + 1.2]}
        angle={0.24}
        penumbra={0.9}
        intensity={light ? 90 : 260}
        distance={20}
        decay={2}
        color="#ffd2a1"
        castShadow={!light} // by day only the sun casts shadows: one shadow per object
        shadow-mapSize={[512, 512]}
        shadow-bias={-0.0004}
      />
      <ambientLight intensity={light ? 0.45 : 0.18} />
      <hemisphereLight args={light ? ['#f2f6ff', '#a8865c', 1.0] : ['#5d6b80', '#1a0f08', 0.25]} />
      {/* daylight through the high windows: one sun with a crisp shadow, so the scene has depth */}
      {light && (
        <directionalLight
          position={[-3.5, 15, 6]}
          intensity={2.1}
          color="#fff6ea"
          castShadow
          shadow-mapSize={[2048, 2048]}
          shadow-bias={-0.0003}
          shadow-normalBias={0.02}
          shadow-camera-left={-9}
          shadow-camera-right={9}
          shadow-camera-top={9}
          shadow-camera-bottom={-9}
          shadow-camera-near={1}
          shadow-camera-far={40}
        />
      )}
      <spotLight
        ref={spot}
        position={[0.3, 10.5, 1.6]}
        angle={0.6}
        penumbra={0.85}
        intensity={light ? 220 : 620}
        distance={30}
        decay={2}
        color="#ffe2c2"
        castShadow={!light}
        shadow-mapSize={[1024, 1024]}
        shadow-bias={-0.0004}
      />
      {/* soft rim light from behind the basket */}
      <pointLight position={[0, 4.6, -3]} intensity={18} distance={10} color="#ff9a4d" />
      {/* the light beam, faked with an additive cone */}
      <mesh position={[0.45, 5.3, 1.75]} rotation={[-0.03, 0, 0]}>
        <coneGeometry args={[3.4, 10.4, 48, 1, true]} />
        <meshBasicMaterial color="#ffd7ad" transparent opacity={light ? 0 : 0.035} depthWrite={false} side={THREE.DoubleSide} blending={THREE.AdditiveBlending} />
      </mesh>
    </>
  )
}

/** Tone-mapping exposure per theme (set on the renderer, so it follows a theme switch). By day a
 *  lower exposure keeps the hardwood and the stanchion from washing out against the bright hall. */
function Exposure({ value }: { value: number }) {
  const get = useThree((s) => s.get)
  useEffect(() => {
    get().gl.toneMappingExposure = value
  }, [get, value])
  return null
}

function Floor({ light }: { light: boolean }) {
  const map = useMemo(() => courtTexture(), [])
  return (
    <>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0, BASELINE_Z + COURT_D / 2]} receiveShadow>
        <planeGeometry args={[COURT_W, COURT_D]} />
        <meshStandardMaterial map={map} roughness={0.42} metalness={0.05} />
      </mesh>
      {/* everything outside the lines fades into the dark */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.002, 2]} receiveShadow>
        <planeGeometry args={[80, 80]} />
        {/* as at night, the floor outside the lines melts into the hall: the court is a lit island */}
        <meshStandardMaterial color={light ? '#dfe5ec' : '#14110e'} roughness={0.9} />
      </mesh>
    </>
  )
}

const steelDark = new THREE.MeshStandardMaterial({ color: '#232a34', roughness: 0.55, metalness: 0.4 })
// With the lights on a near-black stanchion is the darkest thing in view; a light gray one recedes.
const steelLight = new THREE.MeshStandardMaterial({ color: '#8f9aa8', roughness: 0.5, metalness: 0.25 })
const white = new THREE.MeshStandardMaterial({ color: '#f2efe9', roughness: 0.4, emissive: '#f2efe9', emissiveIntensity: 0.08 })

function Hoop({ cue, light }: { cue: CourtCue; light: boolean }) {
  const steel = light ? steelLight : steelDark
  const rim = useRef<THREE.Group>(null)
  const net = useRef<THREE.Group>(null)
  const netGeo = useMemo(() => netGeometry(), [])
  // Seconds since the ball reached the rim, and how (set by the shared clock below).
  const hit = useRef<{ at: number; kind: 'swish' | 'rimout' } | null>(null)
  const started = useRef(0)

  useEffect(() => {
    hit.current = null
    started.current = performance.now() / 1000
  }, [cue.id])

  useFrame(() => {
    const now = performance.now() / 1000
    if ((cue.kind === 'swish' || cue.kind === 'rimout') && !hit.current && now - started.current >= SHOT_ARRIVAL_S) {
      hit.current = { at: now, kind: cue.kind }
    }
    if (!rim.current || !net.current) return
    const h = hit.current
    if (!h) {
      rim.current.rotation.z = 0
      net.current.scale.set(1, 1, 1)
      net.current.rotation.y = 0
      return
    }
    const t = now - h.at
    if (h.kind === 'swish') {
      const s = 0.42 * Math.exp(-3.2 * t) * Math.abs(Math.sin(9 * t + 0.4))
      net.current.scale.set(1 - s * 0.35, 1 + s, 1 - s * 0.35)
      net.current.rotation.y = 0.25 * Math.exp(-2.5 * t) * Math.sin(6 * t)
      rim.current.rotation.z = 0
    } else {
      rim.current.rotation.z = 0.05 * Math.exp(-5 * t) * Math.sin(42 * t)
      const s = 0.12 * Math.exp(-3 * t) * Math.sin(12 * t)
      net.current.scale.set(1, 1 + s, 1)
      net.current.rotation.y = 0.15 * Math.exp(-3 * t) * Math.sin(10 * t)
    }
  })

  const boardY = RIM_Y - 0.15 + 1.07 / 2
  const boardZ = -0.38
  const frame = (w: number, h: number, y: number, t: number) => (
    <group position={[0, y, boardZ + 0.012]}>
      <mesh position={[0, h / 2, 0]} material={white}><boxGeometry args={[w, t, 0.01]} /></mesh>
      <mesh position={[0, -h / 2, 0]} material={white}><boxGeometry args={[w, t, 0.01]} /></mesh>
      <mesh position={[w / 2, 0, 0]} material={white}><boxGeometry args={[t, h, 0.01]} /></mesh>
      <mesh position={[-w / 2, 0, 0]} material={white}><boxGeometry args={[t, h, 0.01]} /></mesh>
    </group>
  )

  return (
    <group>
      {/* stanchion: base, pole, arm */}
      <mesh position={[0, 0.35, -3.4]} material={steel} castShadow><boxGeometry args={[1.1, 0.7, 1.6]} /></mesh>
      <mesh position={[0, 2.0, -3.1]} material={steel} castShadow><boxGeometry args={[0.28, 3.4, 0.28]} /></mesh>
      <mesh position={[0, 3.45, -1.75]} rotation={[0.18, 0, 0]} material={steel} castShadow><boxGeometry args={[0.14, 0.14, 2.75]} /></mesh>
      {/* glass board with painted frame and shooter's square */}
      <mesh position={[0, boardY, boardZ]} castShadow>
        <boxGeometry args={[1.83, 1.07, 0.025]} />
        <meshPhysicalMaterial color="#b9c8d8" transparent opacity={0.16} roughness={0.05} metalness={0} />
      </mesh>
      {frame(1.83, 1.07, boardY, 0.05)}
      {frame(0.59, 0.45, RIM_Y + 0.225, 0.05)}
      {/* rim, its bracket and the net */}
      <group ref={rim} position={[0, RIM_Y, 0]}>
        <mesh position={[0, 0, (boardZ + -RIM_R) / 2]} material={steel}><boxGeometry args={[0.16, 0.03, Math.abs(boardZ + RIM_R) + 0.02]} /></mesh>
        <mesh rotation={[Math.PI / 2, 0, 0]} castShadow>
          <torusGeometry args={[RIM_R, 0.011, 12, 64]} />
          <meshStandardMaterial color="#ff6a12" emissive="#ff5a00" emissiveIntensity={0.35} roughness={0.35} metalness={0.5} />
        </mesh>
        <group ref={net}>
          <lineSegments geometry={netGeo}>
            <lineBasicMaterial color="#e9edf2" transparent opacity={0.85} />
          </lineSegments>
        </group>
      </group>
    </group>
  )
}

/** A round soft-edged spot, alpha in the texture, for the ball's shadow. */
function blobTexture() {
  const c = document.createElement('canvas')
  c.width = c.height = 64
  const g = c.getContext('2d')!
  const r = g.createRadialGradient(32, 32, 0, 32, 32, 32)
  r.addColorStop(0, 'rgba(255,255,255,1)')
  r.addColorStop(0.45, 'rgba(255,255,255,0.55)')
  r.addColorStop(1, 'rgba(255,255,255,0)')
  g.fillStyle = r
  g.fillRect(0, 0, 64, 64)
  const t = new THREE.CanvasTexture(c)
  t.colorSpace = THREE.SRGBColorSpace
  return t
}

function Ball({ cue, onArrive, still }: Props & { still: boolean }) {
  const ref = useRef<THREE.Mesh>(null)
  const shade = useRef<THREE.Mesh>(null)
  const map = useMemo(() => ballTexture(), [])
  const shadeMap = useMemo(() => blobTexture(), [])
  const pos = useRef<V3>([...HOVER])
  const queue = useRef<Seg[]>([])
  const segT = useRef(0)
  const dribbleT = useRef(0)
  const spin = useRef(0)
  const rest = useRef(0) // seconds the ball has been lying still after a shot
  const clock = useRef(0)
  const arriveRef = useRef(onArrive)
  useEffect(() => {
    arriveRef.current = onArrive
  }, [onArrive])

  // A new cue replaces whatever the ball is doing, starting from where it is now.
  useEffect(() => {
    const from: V3 = [...pos.current]
    segT.current = 0
    if (cue.kind === 'dribble') queue.current = toHand(from)
    else if (cue.kind === 'swish' || cue.kind === 'rimout') queue.current = shot(cue.kind, from)
    else queue.current = toHover(from)
    dribbleT.current = 0
    rest.current = 0
  }, [cue.id, cue.kind])

  useFrame((_, dtRaw) => {
    const dt = Math.min(dtRaw, 1 / 30) // a background tab must not teleport the ball
    const ball = ref.current
    if (!ball) return
    const seg = queue.current[0]
    if (seg) {
      segT.current += dt
      pos.current = position(seg, segT.current)
      spin.current = 9
      if (segT.current >= seg.T) {
        if (seg.event === 'score') arriveRef.current?.('swish')
        if (seg.event === 'rim') arriveRef.current?.('rimout')
        queue.current.shift()
        segT.current = 0
      }
    } else if (cue.kind === 'dribble') {
      dribbleT.current += dt
      pos.current = [SPOT[0], dribbleY(dribbleT.current), SPOT[2]]
      spin.current = 2
    } else if (atHover(pos.current)) {
      // Idle: the ball floats at the spot and spins, as if on a finger.
      clock.current += dt
      pos.current = [HOVER[0], HOVER[1] + (still ? 0 : Math.sin(clock.current * 1.8) * 0.05), HOVER[2]]
      spin.current *= 0.9
      if (!still) ball.rotation.y += 4.2 * dt
    } else {
      // After a shot: let it lie for a moment, then it comes back to the spot.
      spin.current *= 0.96
      rest.current += dt
      if (rest.current > 1.4) {
        queue.current = toHover(pos.current)
        rest.current = 0
      }
    }
    ball.position.set(...pos.current)
    ball.rotation.x -= spin.current * dt
    // One soft shadow straight below: wider and fainter the higher the ball is.
    const s = shade.current
    if (s) {
      const h = Math.max(0, pos.current[1] - BALL_R)
      s.position.set(pos.current[0], 0.004, pos.current[2])
      s.scale.setScalar(1 + h * 0.55)
      ;(s.material as THREE.MeshBasicMaterial).opacity = 0.55 / (1 + h * 1.6)
    }
  })

  return (
    <>
      {/* The ball casts no real shadow: two spotlights gave two detached spots under a floating ball. */}
      <mesh ref={ref} position={HOVER}>
        <sphereGeometry args={[BALL_R, 48, 32]} />
        <meshStandardMaterial map={map} roughness={0.78} />
      </mesh>
      <mesh ref={shade} rotation={[-Math.PI / 2, 0, 0]} renderOrder={1}>
        <planeGeometry args={[BALL_R * 3.2, BALL_R * 3.2]} />
        <meshBasicMaterial map={shadeMap} color="#000000" transparent depthWrite={false} />
      </mesh>
    </>
  )
}
