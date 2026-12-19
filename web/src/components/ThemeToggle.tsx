import { toggleTheme, useTheme } from '../lib/theme'

/** Sun / moon button: shows the theme it will switch to. */
export default function ThemeToggle({ className = '' }: { className?: string }) {
  const theme = useTheme()
  const toLight = theme === 'dark'
  const label = toLight ? 'Switch to light theme' : 'Switch to dark theme'
  return (
    <button
      type="button"
      onClick={toggleTheme}
      aria-label={label}
      title={label}
      className={`glass grid h-9 w-9 shrink-0 place-items-center rounded-full text-muted transition-colors hover:text-ink ${className}`}
    >
      <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
        {toLight ? (
          <>
            <circle cx="9" cy="9" r="3.4" />
            <path d="M9 1.8v1.6M9 14.6v1.6M1.8 9h1.6M14.6 9h1.6M3.9 3.9 5 5M13 13l1.1 1.1M3.9 14.1 5 13M13 5l1.1-1.1" />
          </>
        ) : (
          <path d="M14.8 11.2A6.3 6.3 0 0 1 6.8 3.2a6.3 6.3 0 1 0 8 8Z" strokeLinejoin="round" />
        )}
      </svg>
    </button>
  )
}
