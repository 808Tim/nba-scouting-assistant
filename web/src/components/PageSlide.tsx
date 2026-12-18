import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useState } from 'react'
import { useLocation, useOutlet } from 'react-router-dom'

// Screen order for the direction: a tab to the right slides the page left, and back.
// A profile sits between Players and Compare.
const ORDER = ['', 'ask', 'players', 'player', 'compare', 'simulator']
const rank = (path: string) => {
  const i = ORDER.indexOf(path.split('/')[1] ?? '')
  return i < 0 ? ORDER.length : i
}

const ease = [0.2, 0.7, 0.2, 1] as const

/**
 * The current page, sliding sideways when the screen changes. It moves inside the real page
 * (not as browser snapshots), so the glass header above keeps its live blur the whole time.
 * Only a change of path slides; a change of query (?a= on Compare) does not.
 */
export default function PageSlide() {
  const { pathname } = useLocation()
  const outlet = useOutlet()
  const reduced = useReducedMotion()
  // Direction of the last move, derived while rendering (React's "adjust state on change" pattern).
  const [move, setMove] = useState({ path: pathname, dir: 1 })
  if (move.path !== pathname) setMove({ path: pathname, dir: rank(pathname) >= rank(move.path) ? 1 : -1 })
  const shift = reduced ? 0 : 56

  return (
    <div className="relative overflow-x-clip">
      {/* wait: the old page leaves before the new one comes, so the two never overlap;
          the new screen then starts at its top */}
      <AnimatePresence
        mode="wait"
        custom={move.dir}
        initial={false}
        onExitComplete={() => window.scrollTo({ top: 0, behavior: 'instant' })}
      >
        <motion.div
          key={pathname}
          custom={move.dir}
          variants={{
            enter: (d: number) => ({ opacity: 0, x: shift * d }),
            center: { opacity: 1, x: 0 },
            exit: (d: number) => ({ opacity: 0, x: -shift * d, transition: { duration: 0.16, ease: [0.4, 0, 1, 1] } }),
          }}
          initial="enter"
          animate="center"
          exit="exit"
          transition={{ x: { duration: 0.34, ease }, opacity: { duration: 0.24, ease } }}
        >
          {outlet}
        </motion.div>
      </AnimatePresence>
    </div>
  )
}
