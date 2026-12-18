// Example questions for the Ask screen: a pool of templates over well-known current players,
// drawn at random so every visit shows different ones. All players exist in the live season.

const PLAYERS = [
  'Jalen Brunson', 'Shai Gilgeous-Alexander', 'Victor Wembanyama', 'Cooper Flagg', 'Luka Dončić',
  'Nikola Jokić', 'Anthony Edwards', 'Jayson Tatum', 'Stephon Castle', 'Dyson Daniels', 'Jalen Williams',
  'Paolo Banchero', 'Chet Holmgren', 'Evan Mobley', 'Devin Booker', 'Giannis Antetokounmpo',
  'Cade Cunningham', 'Alperen Sengun', 'Scottie Barnes', 'Trae Young', 'Amen Thompson', 'Franz Wagner',
  'Donovan Mitchell', 'Tyrese Haliburton', 'Jaren Jackson Jr.',
]

// One group per kind of question, so a draw covers different tasks.
const BY_PLAYER: Record<string, ((p: string) => string)[]> = {
  salary: [(p) => `Is ${p} overpaid?`, (p) => `What is a fair salary for ${p}?`, (p) => `Is ${p} underpaid?`],
  potential: [(p) => `What is ${p}'s potential?`, (p) => `Will ${p} be a starter in two years?`],
  similar: [(p) => `Who plays like ${p} but costs less?`, (p) => `Find players similar to ${p}`],
  contract: [(p) => `Is ${p}'s contract justified?`],
  explain: [(p) => `Why is ${p} valued so high?`],
}

const SEARCH = [
  'Best value guards under 25',
  'Best value centers earning less than $20M',
  'Which forwards under 23 have the highest potential?',
  'Cheapest players with a high value index',
  'Most underpaid guards this season',
  'Young centers with the best potential',
]

const DRAFT = [
  (n: number, a: number) => `Should we draft the #${n} pick at age ${a}?`,
  (n: number, a: number) => `What does a #${n} pick aged ${a} usually become?`,
]

const pickOne = <T,>(xs: T[]): T => xs[Math.floor(Math.random() * xs.length)]

function shuffle<T>(xs: T[]): T[] {
  const a = [...xs]
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[a[i], a[j]] = [a[j], a[i]]
  }
  return a
}

/** `n` questions of different kinds, with different players. */
export function samplePrompts(n = 5): string[] {
  const players = shuffle(PLAYERS)
  const kinds = shuffle(Object.keys(BY_PLAYER))
  const out = [pickOne(SEARCH)]
  for (const k of kinds.slice(0, Math.max(0, n - 2))) out.push(pickOne(BY_PLAYER[k])(players.pop()!))
  out.push(pickOne(DRAFT)(1 + Math.floor(Math.random() * 20), pickOne([19, 20, 21, 22])))
  return shuffle(out).slice(0, n)
}

/** A single question for the input's placeholder. */
export function samplePlaceholder(): string {
  return Math.random() < 0.4 ? pickOne(SEARCH) : pickOne(BY_PLAYER[pickOne(Object.keys(BY_PLAYER))])(pickOne(PLAYERS))
}
