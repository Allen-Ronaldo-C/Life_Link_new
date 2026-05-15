import { useState, useEffect } from 'react'
import { useAuth } from '../hooks/useAuth'
import { api } from '../utils/api'
import './Profile.css'

export default function Profile() {
  const { user } = useAuth()
  const [profile, setProfile] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!user?.sub) return
    api.getProfile(user.sub)
      .then(setProfile)
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [user])

  return (
    <div className="animate-fade-in">
      <div className="page-header">
        <div className="eyebrow">Account</div>
        <h1 className="page-title">Profile</h1>
        <p className="page-subtitle">Your medical profile and emergency contacts</p>
      </div>

      {loading && <div className="flex items-center gap-12"><span className="spinner" /><span className="text-muted">Loading profile…</span></div>}
      {error && <div className="toast toast-error mt-16">⚠ {error} — ensure you are authenticated</div>}

      {profile ? (
        <div className="profile-layout">
          {/* Identity */}
          <div className="card">
            <div className="profile-avatar">{user?.username?.[0]?.toUpperCase()}</div>
            <div className="profile-name">{user?.username}</div>
            <div className="profile-uid">{user?.sub}</div>
            <span className={`badge badge-info mt-8`}>{user?.role}</span>

            <div className="divider" />

            <div className="profile-field">
              <span>Age</span><span>{profile.age ?? '—'}</span>
            </div>
            <div className="profile-field">
              <span>Blood Type</span>
              <span>{profile.medical_history?.blood_type || '—'}</span>
            </div>
          </div>

          {/* Medical history */}
          <div>
            <div className="card mb-16">
              <div className="profile-section-title">Medical History</div>
              <div className="mt-16">
                {profile.medical_history && Object.entries(profile.medical_history)
                  .filter(([k]) => k.startsWith('has_') || k === 'on_beta_blockers')
                  .map(([k, v]) => (
                    <div className="condition-row" key={k}>
                      <span className={`condition-dot ${v ? 'active' : ''}`} />
                      <span>{k.replace(/_/g, ' ').replace('has ', '')}</span>
                      <span className={v ? 'text-orange' : 'text-dim'}>{v ? 'Yes' : 'No'}</span>
                    </div>
                  ))
                }
              </div>
            </div>

            {profile.medical_history?.medications?.length > 0 && (
              <div className="card mb-16">
                <div className="profile-section-title">Medications</div>
                <div className="tag-list mt-16">
                  {profile.medical_history.medications.map(m => (
                    <span key={m} className="tag">{m}</span>
                  ))}
                </div>
              </div>
            )}

            {profile.medical_history?.allergies?.length > 0 && (
              <div className="card mb-16">
                <div className="profile-section-title">Allergies</div>
                <div className="tag-list mt-16">
                  {profile.medical_history.allergies.map(a => (
                    <span key={a} className="tag tag-red">{a}</span>
                  ))}
                </div>
              </div>
            )}

            <div className="card">
              <div className="profile-section-title">Baseline Vitals</div>
              <div className="baseline-grid mt-16">
                {profile.baseline && Object.entries(profile.baseline).map(([k, v]) => (
                  <div key={k} className="baseline-item">
                    <div className="baseline-key">{k}</div>
                    <div className="baseline-val">{typeof v === 'number' ? v.toFixed(1) : v}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      ) : !loading && !error && (
        <div className="card text-center text-dim">No profile data available.</div>
      )}
    </div>
  )
}
