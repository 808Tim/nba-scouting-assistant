import { Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import AskPage from './pages/AskPage'
import ComparePage from './pages/ComparePage'
import DraftPage from './pages/DraftPage'
import PlayerPage from './pages/PlayerPage'
import PlayersPage from './pages/PlayersPage'

// One route per screen. The player profile is reached from tables, answers and Compare.
export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<AskPage />} />
        <Route path="players" element={<PlayersPage />} />
        <Route path="player/:id" element={<PlayerPage />} />
        <Route path="compare" element={<ComparePage />} />
        <Route path="draft" element={<DraftPage />} />
      </Route>
    </Routes>
  )
}
