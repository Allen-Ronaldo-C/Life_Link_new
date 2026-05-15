import { useState, useEffect } from 'react'
import { useAuth } from '../hooks/useAuth'
import { api, severityColor, severityLabel } from '../utils/api'
import VitalCard from '../components/VitalCard'
import './Dashboard.css'

const MOCK_VITALS = {
  heart_rate: 74,
  spo2: 98,
  battery_level: 87,
  signal_quality: 0.95,
  motion_state: 'resting'
}

export default function Dashboard() {
  const { user } = useAuth()
  const [health, setHealth] = useState(null)
  const [recentAlert, setRecentAlert] = useState(null)
  const [vitals] = useState(MOCK_VITALS)
  const [time, setTime] = useState(new Date())

  useEffect(() => {
    api.health().then(setHealth).catch(() => {})
    const t = setInterval(() => setTime(new Date()), 1000)
    return () => clearInterval(t)
  }, [])

  const hrStatus = vitals.heart_rate > 100 || vitals.heart_rate < 50
    ? 'critical'
    : vitals.heart_rate > 90 ? 'elevated' : 'normal'

  const spo2Status = vitals.spo2 < 90 ? 'critical' : vitals.spo2 < 95 ? 'elevated' : 'normal'

  return (
    <div className="animate-fade-in">
      {/* Header */}
      <div className="dashboard-header">
        <div>
          <div className="eyebrow">Welcome back</div>
          <h1 className="page-title">
            {user?.username || 'User'}<span className="text-red">.</span>
          </h1>
          <p className="page-subtitle">
            {time.toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' })} ·{' '}
            <span className="text-red">{time.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</span>
          </p>
        </div>

        <div className="dashboard-status">
          <div className={`api-status ${health ? 'api-status--online' : 'api-status--offline'}`}>
            <span className={`pulse-dot ${health ? '' : 'red'}`} />
            <span>{health ? 'API Online' : 'API Offline'}</span>
          </div>
          {health?.retriever && (
            <span className="badge badge-info">RAG Active</span>
          )}
        </div>
      </div>

      {/* Critical alert banner */}
      {recentAlert && (
        <div className="alert-banner animate-fade-in">
          <span className="pulse-dot red" />
          <strong>Active Alert:</strong> {recentAlert} — Emergency protocol initiated
          <button className="btn btn-sm btn-danger" onClick={() => setRecentAlert(null)}>Dismiss</button>
        </div>
      )}

      {/* Vital cards */}
      <section className="mb-32">
        <div className="section-label">Live Vitals</div>
        <div className="grid-4 mt-16">
          <VitalCard
            label="Heart Rate"
            value={vitals.heart_rate}
            unit="bpm"
            status={hrStatus}
            icon="♥"
            trend="stable"
          />
          <VitalCard
            label="SpO₂"
            value={vitals.spo2}
            unit="%"
            status={spo2Status}
            icon="◎"
            trend="stable"
          />
          <VitalCard
            label="Battery"
            value={vitals.battery_level}
            unit="%"
            status={vitals.battery_level < 20 ? 'elevated' : 'normal'}
            icon="⬡"
          />
          <VitalCard
            label="Signal"
            value={Math.round(vitals.signal_quality * 100)}
            unit="%"
            status={vitals.signal_quality < 0.5 ? 'elevated' : 'normal'}
            icon="◈"
          />
        </div>
      </section>

      {/* Quick actions */}
      <section className="mb-32">
        <div className="section-label">Quick Actions</div>
        <div className="grid-3 mt-16">
          <QuickAction
            href="/vitals"
            icon="⬡"
            title="Submit Vitals"
            desc="Send sensor reading to the ML pipeline"
            color="blue"
          />
          <QuickAction
            href="/symptoms"
            icon="◎"
            title="Report Symptoms"
            desc="Describe symptoms for LLM guidance"
            color="purple"
          />
          <QuickAction
            href="/alerts"
            icon="△"
            title="View Alerts"
            desc="Review active alerts and history"
            color="orange"
          />
        </div>
      </section>

      {/* System info */}
      <section>
        <div className="section-label">System Info</div>
        <div className="card mt-16">
          <div className="system-grid">
            <SystemStat label="API Version" value={health?.version || '—'} />
            <SystemStat label="Role" value={user?.role || '—'} />
            <SystemStat label="User ID" value={user?.sub?.slice(0, 12) || '—'} />
            <SystemStat label="Knowledge Base" value={health?.retriever ? 'Loaded' : 'Offline'} />
            <SystemStat label="Motion State" value={vitals.motion_state} />
            <SystemStat label="Platform" value="LifeLink v2.0" />
          </div>
        </div>
      </section>
    </div>
  )
}

function QuickAction({ href, icon, title, desc, color }) {
  return (
    <a href={href} className={`quick-action quick-action--${color}`}>
      <div className="quick-action__icon">{icon}</div>
      <div className="quick-action__title">{title}</div>
      <div className="quick-action__desc">{desc}</div>
      <div className="quick-action__arrow">→</div>
    </a>
  )
}

function SystemStat({ label, value }) {
  return (
    <div className="system-stat">
      <div className="system-stat__label">{label}</div>
      <div className="system-stat__value">{value}</div>
    </div>
  )
}
