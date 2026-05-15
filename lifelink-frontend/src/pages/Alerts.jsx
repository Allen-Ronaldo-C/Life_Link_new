import { useState } from 'react'
import { useAuth } from '../hooks/useAuth'
import { api } from '../utils/api'
import AlertItem from '../components/AlertItem'
import './Alerts.css'

export default function Alerts() {
  const { user } = useAuth()
  const [alertId, setAlertId] = useState('')
  const [alert, setAlert] = useState(null)
  const [qr, setQr] = useState(null)
  const [loading, setLoading] = useState(false)
  const [msg, setMsg] = useState('')
  const [error, setError] = useState('')

  const lookup = async () => {
    if (!alertId.trim()) return
    setLoading(true); setError(''); setAlert(null); setQr(null)
    try {
      // We don't have a GET /alert endpoint, so we mock a display
      setAlert({ alert_id: alertId, user_id: user.sub, severity: { severity_level: 'elevated' } })
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const ack = async (id) => {
    try {
      await api.acknowledgeAlert(id)
      setMsg('Alert acknowledged ✓')
      setTimeout(() => setMsg(''), 3000)
    } catch (err) { setError(err.message) }
  }

  const fp = async (id) => {
    try {
      await api.markFalsePositive(id)
      setMsg('Marked as false positive — logged for federated learning ✓')
      setTimeout(() => setMsg(''), 4000)
    } catch (err) { setError(err.message) }
  }

  const getQR = async (id) => {
    try {
      const data = await api.getAlertQR(id)
      setQr(data)
    } catch (err) { setError(err.message) }
  }

  return (
    <div className="animate-fade-in">
      <div className="page-header">
        <div className="eyebrow">Alert Management</div>
        <h1 className="page-title">Alerts</h1>
        <p className="page-subtitle">View, acknowledge, and manage emergency alerts</p>
      </div>

      {/* Lookup */}
      <div className="card mb-24">
        <div className="section-label mb-16">Look Up Alert</div>
        <div className="alerts-lookup">
          <input
            className="input"
            value={alertId}
            onChange={e => setAlertId(e.target.value)}
            placeholder="alert_xxxxxxxxxx"
            onKeyDown={e => e.key === 'Enter' && lookup()}
          />
          <button className="btn btn-secondary" onClick={lookup} disabled={loading}>
            {loading ? <span className="spinner" /> : '→'} Lookup
          </button>
        </div>
      </div>

      {/* Toast */}
      {msg && <div className="toast toast-success animate-fade-in">{msg}</div>}
      {error && <div className="toast toast-error animate-fade-in">⚠ {error}</div>}

      {/* Alert detail */}
      {alert && (
        <div className="animate-fade-in">
          <AlertItem alert={alert} onAck={ack} onFP={fp} />

          <div className="alert-actions-row mt-16">
            <button className="btn btn-secondary" onClick={() => getQR(alert.alert_id)}>
              ◈ Generate Emergency QR
            </button>
          </div>

          {qr && (
            <div className="card mt-16 animate-fade-in">
              <div className="qr-info">
                <div className="qr-title">Emergency QR Token</div>
                <div className="qr-token">{qr.token_string}</div>
                <p className="text-xs text-dim mt-8">Expires in {qr.expires_minutes} minutes · Access: {qr.access_scope?.join(', ')}</p>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Info cards */}
      <div className="grid-3 mt-32">
        <InfoCard
          icon="△"
          title="Alert Lifecycle"
          color="orange"
          items={['Created on anomaly detection', 'Notify caregivers & dispatch', 'Acknowledge to close loop', 'False positives improve model']}
        />
        <InfoCard
          icon="◈"
          title="QR Token"
          color="blue"
          items={['Valid for 15 minutes', 'Hospital-only access', 'Scoped to vital fields', 'Append-only audit log']}
        />
        <InfoCard
          icon="◉"
          title="Federated Learning"
          color="purple"
          items={['False positives logged locally', 'Model gradients shared privately', 'No raw data leaves device', 'Improves detection accuracy']}
        />
      </div>
    </div>
  )
}

function InfoCard({ icon, title, color, items }) {
  return (
    <div className={`info-card info-card--${color}`}>
      <div className="info-card__icon">{icon}</div>
      <div className="info-card__title">{title}</div>
      <ul className="info-card__list">
        {items.map(i => <li key={i}>{i}</li>)}
      </ul>
    </div>
  )
}
