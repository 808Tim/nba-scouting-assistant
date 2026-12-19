// Light / dark theme. Dark is the default (the design is built around the night arena); the
// toggle in the header stores the choice. index.html applies it before the first paint.
import { useSyncExternalStore } from 'react'

export type Theme = 'light' | 'dark'
const KEY = 'scout-theme'

function current(): Theme {
  return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'
}

function apply(t: Theme) {
  document.documentElement.dataset.theme = t
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', t === 'light' ? '#eef1f5' : '#0e1116')
  listeners.forEach((l) => l())
}

const listeners = new Set<() => void>()
function subscribe(l: () => void) {
  listeners.add(l)
  return () => listeners.delete(l)
}

/** The current theme; re-renders when the toggle changes it. */
export function useTheme(): Theme {
  return useSyncExternalStore(subscribe, current)
}

export function toggleTheme() {
  const next: Theme = current() === 'light' ? 'dark' : 'light'
  localStorage.setItem(KEY, next)
  apply(next)
}
