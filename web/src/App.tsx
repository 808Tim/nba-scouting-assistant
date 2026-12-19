import { Navigate, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import AskPage from './pages/AskPage'
import ComparePage from './pages/ComparePage'
import LandingPage from './pages/LandingPage'
import SimulatorPage from './pages/SimulatorPage'
import PlayerPage from './pages/PlayerPage'
import PlayersPage from './pages/PlayersPage'

// One route per screen; the landing page has no header. The player profile is reached from tables, answers and Compare.
export default function App() {
  return (
    <>
    <Routes>
      <Route index element={<LandingPage />} />
      <Route element={<Layout />}>
        <Route path="ask" element={<AskPage />} />
        <Route path="players" element={<PlayersPage />} />
        <Route path="player/:id" element={<PlayerPage />} />
        <Route path="compare" element={<ComparePage />} />
        <Route path="simulator" element={<SimulatorPage />} />
        <Route path="draft" element={<Navigate to="/simulator" replace />} />
      </Route>
    </Routes>
    </>
  )
}
