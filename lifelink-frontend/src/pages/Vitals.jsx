import { useState } from 'react'
import { useAuth } from '../hooks/useAuth'
import { api, severityColor, severityLabel } from '../utils/api'
import './Vitals.css'

const DEFAULTS = {
  heart_rate: 72,
  spo2: 98,
  ax: 0.1, ay: 0.3, az: 9.8,
  battery_level: 90,
  signal_quality: 0.95,
  motion_state: 'resting',
}

export default function Vitals() {
  const { user } = useAuth()
  const [form, setForm] = useState(DEFAULTS)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const set = (k, v) => setForm(f => ({ ...f, [k]: v }))

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true); setError(''); setResult(null)
    try {
      const payload = {
        user_id: user.sub,
        heart_rate: parseFloat(form.heart_rate),
        spo2: parseFloat(form.spo2),
        acceleration: { x: parseFloat(form.ax), y: parseFloat(form.ay), z: parseFloat(form.az) },
        battery_level: parseFloat(form.battery_level),
        signal_quality: parseFloat(form.signal_quality),
        motion_state: form.motion_state,
      }
      const data = await api.submitVitals(payload)
      setResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const severity = result?.severity?.severity_level
  const color = severity ? severityColor(severity) : null

  return (
    <div className="animate-fade-in">
      <div className="page-header">
        <div className="eyebrow">Passive Mode</div>
        <h1 className="page-title">Submit Vitals</h1>
        <p className="page-subtitle">Send sensor data through the ML pipeline for anomaly detection</p>
      </div>

      <div className="vitals-layout">
        <form className="card" onSubmit={handleSubmit}>
          <div className="vitals-section-label">Biometrics</div>
          <div className="grid-2 mt-16">
            <div className="input-group">
              <label className="input-label">Heart Rate (bpm)</label>
              <input className="input" type="number" step="0.1" min="20" max="300"
                value={form.heart_rate} onChange={e => set('heart_rate', e.target.value)} />
            </div>
            <div className="input-group">
              <label className="input-label">SpO₂ (%)</label>
              <input className="input" type="number" step="0.1" min="50" max="100"
                value={form.spo2} onChange={e => set('spo2', e.target.value)} />
            </div>
          </div>

          <div className="vitals-section-label mt-24">Acceleration (m/s²)</div>
          <div className="grid-3 mt-16">
            {['ax', 'ay', 'az'].map(k => (
              <div className="input-group" key={k}>
                <label className="input-label">{k.toUpperCase()}</label>
                <input className="input" type="number" step="0.01"
                  value={form[k]} onChange={e => set(k, e.target.value)} />
              </div>
            ))}
          </div>

          <div className="vitals-section-label mt-24">Device</div>
          <div className="grid-2 mt-16">
            <div className="input-group">
              <label className="input-label">Battery (%)</label>
              <input className="input" type="number" step="1" min="0" max="100"
                value={form.battery_level} onChange={e => set('battery_level', e.target.value)} />
            </div>
            <div className="input-group">
              <label className="input-label">Signal Quality (0–1)</label>
              <input className="input" type="number" step="0.01" min="0" max="1"
                value={form.signal_quality} onChange={e => set('signal_quality', e.target.value)} />
            </div>
          </div>

          <div className="input-group mt-16">
            <label className="input-label">Motion State</label>
            <select className="input" value={form.motion_state} onChange={e => set('motion_state', e.target.value)}>
              {['resting', 'walking', 'running', 'sleeping', 'unknown'].map(s => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </div>

          {error && (
            <div className="vitals-error animate-fade-in">⚠ {error}</div>
          )}

          <button className="btn btn-primary btn-lg btn-full mt-24" type="submit" disabled={loading}>
            {loading ? <><span className="spinner" /> Processing…</> : '⬡ Submit to ML Pipeline'}
          </button>
        </form>

        {/* Result panel */}
        {result && (
          <div className={`vitals-result animate-fade-in vitals-result--${color}`}>
            <div className="vitals-result__header">
              <span className={`pulse-dot ${color}`} />
              <span className={`badge badge-${color === 'red' ? 'critical' : color === 'orange' ? 'elevated' : 'normal'}`}>
                {severityLabel(severity)}
              </span>
              {result.alert_id && (
                <span className="badge badge-warning">Alert: {result.alert_id}</span>
              )}
            </div>

            <div className="vitals-result__blocks mt-16">
              <ResultBlock title="Severity" data={result.severity} />
              <ResultBlock title="Anomaly" data={result.anomaly} />
              <ResultBlock title="Guardrail" data={result.guardrail} />
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

function ResultBlock({ title, data }) {
  if (!data) return null
  return (
    <div className="result-block">
      <div className="result-block__title">{title}</div>
      {Object.entries(data).map(([k, v]) => (
        <div className="result-row" key={k}>
          <span className="result-key">{k}</span>
          <span className={`result-val ${String(v) === 'true' ? 'text-red' : ''}`}>
            {typeof v === 'number' ? v.toFixed(3) : String(v)}
          </span>
        </div>
      ))}
    </div>
  )
}
