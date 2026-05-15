import { useState } from 'react'
import { useAuth } from '../hooks/useAuth'
import { api } from '../utils/api'
import './Symptoms.css'

const QUICK_SYMPTOMS = [
  'Chest pain radiating to left arm',
  'Shortness of breath at rest',
  'Sudden severe headache',
  'Irregular heartbeat / palpitations',
  'Dizziness and confusion',
  'Numbness in face or arm',
]

export default function Symptoms() {
  const { user } = useAuth()
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleSubmit = async (e) => {
    e?.preventDefault()
    if (!text.trim()) { setError('Please describe your symptoms'); return }
    setLoading(true); setError(''); setResult(null)
    try {
      const data = await api.reportSymptoms({ user_id: user.sub, text })
      setResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="animate-fade-in">
      <div className="page-header">
        <div className="eyebrow">Active Mode</div>
        <h1 className="page-title">Symptom Report</h1>
        <p className="page-subtitle">Describe your symptoms for AI-powered clinical guidance backed by medical guidelines</p>
      </div>

      <div className="symptoms-layout">
        {/* Input */}
        <div>
          <div className="card mb-16">
            <form onSubmit={handleSubmit}>
              <div className="input-group">
                <label className="input-label">Describe Your Symptoms</label>
                <textarea
                  className="input symptoms-textarea"
                  value={text}
                  onChange={e => setText(e.target.value)}
                  placeholder="e.g., I'm experiencing chest tightness and shortness of breath that started 20 minutes ago..."
                  rows={5}
                />
              </div>

              {error && <div className="vitals-error mt-16">{error}</div>}

              <button className="btn btn-primary btn-lg btn-full mt-16" type="submit" disabled={loading || !text.trim()}>
                {loading ? <><span className="spinner" /> Analyzing…</> : '◎ Get Clinical Guidance'}
              </button>
            </form>
          </div>

          {/* Quick select */}
          <div className="card card-sm">
            <div className="quick-label">Common Symptoms</div>
            <div className="quick-list mt-12">
              {QUICK_SYMPTOMS.map(s => (
                <button
                  key={s}
                  className={`quick-chip ${text === s ? 'active' : ''}`}
                  onClick={() => setText(s)}
                  type="button"
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Guidance result */}
        <div>
          {loading && (
            <div className="guidance-loading">
              <div className="spinner" />
              <span>Querying knowledge base and LLM…</span>
            </div>
          )}

          {result && (
            <div className="guidance-result animate-fade-in">
              <div className="guidance-header">
                <div className="guidance-title">Clinical Guidance</div>
                <span className="badge badge-info">RAG-grounded</span>
              </div>

              <div className="guidance-body">
                {result.guidance?.response && (
                  <div className="guidance-text">{result.guidance.response}</div>
                )}
                {result.guidance?.actions?.length > 0 && (
                  <div className="guidance-section mt-16">
                    <div className="guidance-section-title">Recommended Actions</div>
                    <ul className="guidance-actions">
                      {result.guidance.actions.map((a, i) => (
                        <li key={i}>{a}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {result.guidance?.escalate && (
                  <div className="guidance-escalate mt-16">
                    <span>⚠</span>
                    <strong>Escalation Recommended</strong> — Contact emergency services or proceed to nearest emergency room
                  </div>
                )}
              </div>

              {result.severity && (
                <div className="guidance-footer">
                  <span className="text-dim text-xs">
                    Severity score: {JSON.stringify(result.severity.severity_level)}
                  </span>
                  <span className="text-dim text-xs">Not a substitute for professional medical advice</span>
                </div>
              )}
            </div>
          )}

          {!result && !loading && (
            <div className="guidance-empty">
              <div className="guidance-empty__icon">◎</div>
              <p>Your clinical guidance will appear here after you describe your symptoms and submit.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
