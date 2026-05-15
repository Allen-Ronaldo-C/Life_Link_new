import { NavLink } from 'react-router-dom'
import { useAuth } from '../hooks/useAuth'
import './Sidebar.css'

const NAV_ITEMS = [
  { path: '/dashboard', label: 'Dashboard', icon: '⬡', roles: ['patient', 'caregiver', 'hospital', 'admin'] },
  { path: '/vitals', label: 'Vitals', icon: '♥', roles: ['patient'] },
  { path: '/symptoms', label: 'Symptoms', icon: '◎', roles: ['patient'] },
  { path: '/alerts', label: 'Alerts', icon: '△', roles: ['patient', 'caregiver', 'hospital', 'admin'] },
  { path: '/patients', label: 'Patients', icon: '◈', roles: ['caregiver', 'hospital'] },
  { path: '/dispatch', label: 'Dispatch', icon: '◉', roles: ['emergency_dispatch', 'admin'] },
  { path: '/tools', label: 'MCP Tools', icon: '⬕', roles: ['admin', 'hospital'] },
  { path: '/profile', label: 'Profile', icon: '◷', roles: ['patient', 'caregiver', 'hospital', 'admin', 'emergency_dispatch'] },
]

export default function Sidebar({ onMobileClose }) {
  const { user, logout } = useAuth()
  const role = user?.role || 'patient'

  const visibleItems = NAV_ITEMS.filter(item =>
    item.roles.includes(role) || role === 'admin'
  )

  return (
    <aside className="sidebar">
      {/* Logo */}
      <div className="sidebar-logo">
        <div className="logo-mark">
          <span className="logo-pulse" />
          LL
        </div>
        <div className="logo-text">
          <span className="logo-name">LifeLink</span>
          <span className="logo-version">v2.0</span>
        </div>
      </div>

      {/* User info */}
      <div className="sidebar-user">
        <div className="user-avatar">
          {user?.username?.[0]?.toUpperCase() || 'U'}
        </div>
        <div className="user-info">
          <span className="user-name">{user?.username || 'User'}</span>
          <span className={`user-role role-${role}`}>{role}</span>
        </div>
      </div>

      <div className="sidebar-divider" />

      {/* Nav */}
      <nav className="sidebar-nav">
        {visibleItems.map(item => (
          <NavLink
            key={item.path}
            to={item.path}
            className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
            onClick={onMobileClose}
          >
            <span className="nav-icon">{item.icon}</span>
            <span className="nav-label">{item.label}</span>
          </NavLink>
        ))}
      </nav>

      <div className="sidebar-footer">
        <button className="sidebar-logout btn btn-ghost btn-sm btn-full" onClick={logout}>
          <span>⎋</span> Sign Out
        </button>
      </div>
    </aside>
  )
}
