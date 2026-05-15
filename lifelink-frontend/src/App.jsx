import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { useState } from 'react'
import { AuthProvider, useAuth } from './hooks/useAuth'
import Sidebar from './components/Sidebar'
import Login from './pages/Login'
import Dashboard from './pages/Dashboard'
import Vitals from './pages/Vitals'
import Symptoms from './pages/Symptoms'
import Alerts from './pages/Alerts'
import Tools from './pages/Tools'
import Profile from './pages/Profile'

function PrivateLayout({ children }) {
  const { user } = useAuth()
  const [sidebarOpen, setSidebarOpen] = useState(false)

  if (!user) return <Navigate to="/login" replace />

  return (
    <div className="app-layout">
      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.6)', zIndex: 99 }}
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <Sidebar
        className={sidebarOpen ? 'open' : ''}
        onMobileClose={() => setSidebarOpen(false)}
      />

      {/* Mobile topbar */}
      <div className="mobile-topbar">
        <button className="btn btn-ghost btn-sm" onClick={() => setSidebarOpen(true)}>
          ☰
        </button>
        <span className="logo-name">LifeLink</span>
        <div style={{ width: 36 }} />
      </div>

      <main className="main-content">
        {children}
      </main>
    </div>
  )
}

function AppRoutes() {
  const { user } = useAuth()
  return (
    <Routes>
      <Route path="/login" element={user ? <Navigate to="/dashboard" replace /> : <Login />} />
      <Route path="/dashboard" element={<PrivateLayout><Dashboard /></PrivateLayout>} />
      <Route path="/vitals" element={<PrivateLayout><Vitals /></PrivateLayout>} />
      <Route path="/symptoms" element={<PrivateLayout><Symptoms /></PrivateLayout>} />
      <Route path="/alerts" element={<PrivateLayout><Alerts /></PrivateLayout>} />
      <Route path="/tools" element={<PrivateLayout><Tools /></PrivateLayout>} />
      <Route path="/profile" element={<PrivateLayout><Profile /></PrivateLayout>} />
      <Route path="*" element={<Navigate to={user ? "/dashboard" : "/login"} replace />} />
    </Routes>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </BrowserRouter>
  )
}
