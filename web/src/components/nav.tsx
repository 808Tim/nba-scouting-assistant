// Icons and the logo, shared by the header and the landing page.

export function NavIcon({ d, size = 18, className = '' }: { d: string; size?: number; className?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 18 18" aria-hidden className={className}>
      <path d={d} fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

/** Logo: a ball drawn with its seams, no external asset. */
export function BallMark({ size = 26 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 26 26" aria-hidden="true">
      <circle cx="13" cy="13" r="12" fill="var(--color-ball)" />
      <g fill="none" stroke="var(--color-arena)" strokeWidth="1.4">
        <path d="M1 13h24M13 1v24" />
        <path d="M4.5 4.5c4 3.5 4 13.5 0 17M21.5 4.5c-4 3.5-4 13.5 0 17" />
      </g>
    </svg>
  )
}
