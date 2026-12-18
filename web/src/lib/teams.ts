// One recognisable colour per team, for the Compare face-off backdrop (not for data marks).
// Where a team's main colour is too dark to show on the arena background (navy, black),
// its brightest official secondary colour is used instead.
const COLORS: Record<string, string> = {
  ATL: '#e03a3e', BOS: '#007a33', BKN: '#9ea2a6', CHA: '#00788c', CHI: '#ce1141',
  CLE: '#860038', DAL: '#0064b1', DEN: '#fec524', DET: '#c8102e', GSW: '#ffc72c',
  HOU: '#ce1141', IND: '#fdbb30', LAC: '#c8102e', LAL: '#552583', MEM: '#5d76a9',
  MIA: '#98002e', MIL: '#00471b', MIN: '#236192', NOP: '#b4975a', NYK: '#f58426',
  OKC: '#007ac1', ORL: '#0077c0', PHI: '#006bb6', PHX: '#e56020', POR: '#e03a3e',
  SAC: '#5a2d81', SAS: '#c4ced4', TOR: '#ce1141', UTA: '#753bbd', WAS: '#e31837',
}

export function teamColor(abbr: string | null | undefined, fallback: string): string {
  return (abbr && COLORS[abbr.toUpperCase()]) || fallback
}
