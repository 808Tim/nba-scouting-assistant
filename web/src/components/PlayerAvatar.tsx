import { useState } from 'react'
import { headshotUrl } from '../api/client'

/** NBA headshot in a circle; initials when the CDN has no photo (older or two-way players). */
export default function PlayerAvatar({ id, name, size = 40 }: { id: number; name: string; size?: number }) {
  const [failed, setFailed] = useState(false)
  const initials = name
    .split(' ')
    .filter(Boolean)
    .slice(0, 2)
    .map((w) => w[0])
    .join('')
  return (
    <span
      className="relative inline-flex shrink-0 items-end justify-center overflow-hidden rounded-full bg-glass-edge/70 ring-1 ring-glass-edge"
      style={{ width: size, height: size }}
    >
      {failed ? (
        <span className="self-center font-display font-semibold text-muted" style={{ fontSize: size * 0.38 }}>
          {initials}
        </span>
      ) : (
        <img
          src={headshotUrl(id)}
          alt=""
          loading="lazy"
          onError={() => setFailed(true)}
          className="h-full w-full object-cover object-top"
          style={{ transform: 'scale(1.25) translateY(8%)' }}
        />
      )}
    </span>
  )
}
