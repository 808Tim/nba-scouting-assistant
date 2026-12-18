// The hero: a dark arena, one spotlit half court and a ball that answers the question.
// dribble = the scout is thinking; swish = the answer passed the verifier; rimout = it did not.
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { BALL_R, BASELINE_Z, COURT_D, COURT_W, RIM_R, RIM_Y, ballTexture, courtTexture, crowdGeometry, netGeometry } from './court'
import { SHOT_ARRIVAL_S, SPOT, type Cue, type Seg, type V3, dribbleY, position, shot, toHand } from './shots'

export type CourtCue = { kind: Cue; id: number }

type Props = {
  cue: CourtCue
  /** Called when the ball reaches the rim: swish or rim hit. */
  onArrive?: (kind: 'swish' | 'rimout') => void
}

export default function CourtHero({ cue, onArrive }: Props) {
  return (
    <Canvas
      shadows
      dpr={[1, 2]}
      camera={{ position: [-3.0, 2.5, 7.4], fov: 40, near: 0.1, far: 80 }}
      gl={{ antialias: true, powerPreference: 'high-performance' }}
      onCreated={({ gl }) => {
        gl.toneMapping = THREE.ACESFilmicToneMapping
        gl.toneMappingExposure = 1.05
      }}
    >
      <color attach="background" args={['#0e1116']} />
      <fog attach="fog" args={['#0e1116', 12, 30]} />
      <Framing />
      <Lights />
      <Floor />
      <Hoop cue={cue} />
      <Ball cue={cue} onArrive={onArrive} />
      <points geometry={useMemo(() => crowdGeometry(), [])}>
        <pointsMaterial size={0.06} vertexColors transparent opacity={0.3} sizeAttenuation depthWrite={false} />
      </points>
    </Canvas>
  )
}

/** Aim the camera so the hoop sits right of centre; wider lens on narrow screens. */
function Framing() {
  const { camera, size } = useThree()
  useEffect(() => {
    // three.js cameras are mutable objects: setting them in an effect is the r3f way.
    const cam = camera as THREE.PerspectiveCamera
    const aspect = size.width / size.height
    const narrow = aspect < 1.3
    cam.fov = narrow ? 50 : 40
    if (narrow) cam.position.set(-1.6, 2.6, 9.2)
    else cam.position.set(-3.0, 2.5, 7.4)
    cam.lookAt(narrow ? 0.5 : -1.6, narrow ? 1.6 : 1.85, 0.6)
    cam.updateProjectionMatrix()
  }, [camera, size])
  return null
}

function Lights() {
  const spot = useRef<THREE.SpotLight>(null)
  const target = useMemo(() => {
    const o = new THREE.Object3D()
    o.position.set(0.6, 0, 1.9)
    return o
  }, [])
  useEffect(() => {
    if (spot.current) spot.current.target = target
  }, [target])
  return (
    <>
      <primitive object={target} />
      <ambientLight intensity={0.18} />
      <hemisphereLight args={['#5d6b80', '#1a0f08', 0.25]} />
      <spotLight
        ref={spot}
        position={[0.3, 10.5, 1.6]}
        angle={0.6}
        penumbra={0.85}
        intensity={620}
        distance={30}
        decay={2}
        color="#ffe2c2"
        castShadow
        shadow-mapSize={[1024, 1024]}
        shadow-bias={-0.0004}
      />
      {/* soft rim light from behind the basket */}
      <pointLight position={[0, 4.6, -3]} intensity={18} distance={10} color="#ff9a4d" />
      {/* the light beam, faked with an additive cone */}
      <mesh position={[0.45, 5.3, 1.75]} rotation={[-0.03, 0, 0]}>
        <coneGeometry args={[3.4, 10.4, 48, 1, true]} />
        <meshBasicMaterial color="#ffd7ad" transparent opacity={0.035} depthWrite={false} side={THREE.DoubleSide} blending={THREE.AdditiveBlending} />
      </mesh>
    </>
  )
}

function Floor() {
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
        <meshStandardMaterial color="#14110e" roughness={0.9} />
      </mesh>
    </>
  )
}

const steel = new THREE.MeshStandardMaterial({ color: '#232a34', roughness: 0.55, metalness: 0.4 })
const white = new THREE.MeshStandardMaterial({ color: '#f2efe9', roughness: 0.4, emissive: '#f2efe9', emissiveIntensity: 0.08 })

function Hoop({ cue }: { cue: CourtCue }) {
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

function Ball({ cue, onArrive }: Props) {
  const ref = useRef<THREE.Mesh>(null)
  const map = useMemo(() => ballTexture(), [])
  const pos = useRef<V3>([...SPOT])
  const queue = useRef<Seg[]>([])
  const segT = useRef(0)
  const dribbleT = useRef(0)
  const spin = useRef(0)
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
    else queue.current = []
    dribbleT.current = 0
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
    } else {
      spin.current *= 0.96
    }
    ball.position.set(...pos.current)
    ball.rotation.x -= spin.current * dt
  })

  return (
    <mesh ref={ref} position={SPOT} castShadow>
      <sphereGeometry args={[BALL_R, 48, 32]} />
      <meshStandardMaterial map={map} roughness={0.78} />
    </mesh>
  )
}
