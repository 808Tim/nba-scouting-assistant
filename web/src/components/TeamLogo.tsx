import { useState } from 'react'
import { teamLogoUrl } from '../api/client'

/** Team logo from the NBA CDN. If it fails: nothing, or the abbreviation with textFallback. */
export default function TeamLogo({ teamId, team, size = 20, textFallback = false }: { teamId: number | null; team: string | null; size?: number; textFallback?: boolean }) {
  const [failed, setFailed] = useState(false)
  if (!teamId || failed) {
    return textFallback ? <span className="text-xs font-medium text-muted">{team ?? ''}</span> : null
  }
  return (
    <img
      src={teamLogoUrl(teamId)}
      alt={team ?? ''}
      title={team ?? undefined}
      width={size}
      height={size}
      loading="lazy"
      onError={() => setFailed(true)}
      className="inline-block shrink-0"
    />
  )
}
