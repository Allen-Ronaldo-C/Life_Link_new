import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useAuth } from '../hooks/useAuth'
import './Login.css'

// ─────────────────────────────────────────────────────────────────
// Demo accounts matched to backend roles.
// Role must be "patient" | "caregiver" | "hospital" (backend Literal).
// "admin" cannot self-register via the API — not included.
// On first click: tries login → if account missing, auto-registers.
// On repeat clicks: just logs straight in (account already exists).
// ─────────────────────────────────────────────────────────────────
const DEMO_ACCOUNTS = [
  {
    label:    'Patient',
    email:    'patient@demo.lifelink',
    password: 'Demo1234!',
    name:     'Demo Patient',
    role:     'patient',
    icon:     '♥',
    hint:     'Submit vitals · Report symptoms · Manage alerts',
  },
  {
    label:    'Caregiver',
    email:    'caregiver@demo.lifelink',
    password: 'Demo1234!',
    name:     'Demo Caregiver',
    role:     'caregiver',
    icon:     '◈',
    hint:     'View assigned patients · Monitor vitals',
  },
  {
    label:    'Hospital',
    email:    'hospital@demo.lifelink',
    password: 'Demo1234!',
    name:     'Demo Hospital Staff',
    role:     'hospital',
    icon:     '◉',
    hint:     'Validate QR tokens · Access medical records',
  },
]

export default function Login() {
  const navigate = useNavigate()
  const { login, register, loading } = useAuth()

  // Tab: 'login' | 'register'
  const [tab, setTab] = useState('login')

  // Sign-in fields
  const [email,    setEmail]    = useState('')
  const [password, setPassword] = useState('')

  // Register fields
  const [regName,     setRegName]     = useState('')
  const [regEmail,    setRegEmail]    = useState('')
  const [regRole,     setRegRole]     = useState('patient')
  const [regPassword, setRegPassword] = useState('')
  const [regConfirm,  setRegConfirm]  = useState('')

  // Feedback
  const [error,       setError]       = useState('')
  const [info,        setInfo]        = useState('')
  const [demoLoading, setDemoLoading] = useState(null) // which demo label is spinning

  const busy = loading || !!demoLoading

  // ── Helpers ───────────────────────────────────────────
  const clear = () => { setError(''); setInfo('') }

  const switchTab = (t) => { setTab(t); clear(); setDemoLoading(null) }

  // ── Normal sign-in ────────────────────────────────────
  const handleLogin = async (e) => {
    e?.preventDefault()
    clear()
    if (!email.trim() || !password) {
      setError('Email and password are required.')
      return
    }
    const res = await login(email.trim(), password)
    if (res.ok) navigate('/dashboard')
    else setError(res.error || 'Authentication failed. Check your credentials.')
  }

  // ── Normal register ───────────────────────────────────
  const handleRegister = async (e) => {
    e?.preventDefault()
    clear()
    if (!regName.trim() || !regEmail.trim() || !regPassword) {
      setError('All fields are required.')
      return
    }
    if (regPassword !== regConfirm) {
      setError('Passwords do not match.')
      return
    }
    if (regPassword.length < 8) {
      setError('Password must be at least 8 characters.')
      return
    }
    const res = await register({
      email:            regEmail.trim(),
      password:         regPassword,
      confirm_password: regConfirm,
      name:             regName.trim(),
      role:             regRole,
    })
    if (res.ok) navigate('/dashboard')
    else setError(res.error || 'Registration failed.')
  }

  // ── Demo login ────────────────────────────────────────
  // Flow:
  //   1. POST /auth/login  → success → done
  //   2. Got "Invalid email or password" (401) → account not yet created
  //      → POST /auth/register → success → done
  //   3. Register returned "Email already registered" (400) → race condition
  //      → retry login once
  //   4. Anything else → show error
  const handleDemo = async (account) => {
    if (busy) return
    clear()
    setDemoLoading(account.label)
    setInfo(`Signing in as ${account.label}…`)

    // Step 1 — try login
    const loginRes = await login(account.email, account.password)
    if (loginRes.ok) { navigate('/dashboard'); return }

    // Step 2 — register if account doesn't exist yet
    const err1 = (loginRes.error || '').toLowerCase()
    const notFound = err1.includes('invalid') || err1.includes('401') || err1.includes('not found')

    if (notFound) {
      setInfo(`Creating demo ${account.label} account…`)

      const regRes = await register({
        email:            account.email,
        password:         account.password,
        confirm_password: account.password,
        name:             account.name,
        role:             account.role,
      })

      if (regRes.ok) { navigate('/dashboard'); return }

      // Step 3 — already registered (race), retry login
      const err2 = (regRes.error || '').toLowerCase()
      if (err2.includes('already')) {
        setInfo(`Retrying login…`)
        const retry = await login(account.email, account.password)
        if (retry.ok) { navigate('/dashboard'); return }
        setError(`Demo login failed: ${retry.error}`)
      } else {
        setError(`Demo setup failed: ${regRes.error}`)
      }
    } else {
      setError(`Demo login failed: ${loginRes.error}`)
    }

    setDemoLoading(null)
    setInfo('')
  }

  // ─────────────────────────────────────────────────────
  return (
    <div className="login-page">
      <div className="login-bg" aria-hidden="true" />

      <div className="login-container animate-fade-in">

        {/* Brand */}
        <div className="login-brand">
          <div className="login-logo">
            <span className="login-logo-pulse" />
            LL
          </div>
          <div>
            <h1 className="login-title">LifeLink</h1>
            <p className="login-subtitle">Emergency Intelligence Platform</p>
          </div>
        </div>

        {/* ── Demo cards (always visible) ── */}
        <div className="demo-section">
          <p className="demo-section-label">Quick Demo Access</p>
          <div className="demo-cards">
            {DEMO_ACCOUNTS.map((a) => (
              <button
                key={a.label}
                className={`demo-card ${demoLoading === a.label ? 'demo-card--loading' : ''}`}
                onClick={() => handleDemo(a)}
                disabled={busy}
                type="button"
              >
                <span className="demo-card__icon">{a.icon}</span>
                <span className="demo-card__label">{a.label}</span>
                <span className="demo-card__hint">{a.hint}</span>
                {demoLoading === a.label && (
                  <span className="demo-card__spinner">
                    <span className="spinner" />
                  </span>
                )}
              </button>
            ))}
          </div>

          {/* Status/error messages for demo flow */}
          {info  && <div className="login-info animate-fade-in">◎ {info}</div>}
          {error && !tab && <div className="login-error animate-fade-in">⚠ {error}</div>}
        </div>

        {/* Divider */}
        <div className="login-divider">
          <span>or sign in manually</span>
        </div>

        {/* ── Manual auth card ── */}
        <div className="card login-form">

          {/* Tabs */}
          <div className="login-tabs">
            <button
              className={`login-tab ${tab === 'login' ? 'active' : ''}`}
              onClick={() => switchTab('login')}
              type="button"
            >Sign In</button>
            <button
              className={`login-tab ${tab === 'register' ? 'active' : ''}`}
              onClick={() => switchTab('register')}
              type="button"
            >Register</button>
          </div>

          {/* Sign-in form */}
          {tab === 'login' && (
            <form onSubmit={handleLogin} noValidate>
              <div className="input-group">
                <label className="input-label">Email</label>
                <input
                  className="input"
                  type="email"
                  value={email}
                  onChange={e => setEmail(e.target.value)}
                  placeholder="you@example.com"
                  autoComplete="email"
                  autoFocus
                  disabled={busy}
                />
              </div>

              <div className="input-group mt-16">
                <label className="input-label">Password</label>
                <input
                  className="input"
                  type="password"
                  value={password}
                  onChange={e => setPassword(e.target.value)}
                  placeholder="••••••••"
                  autoComplete="current-password"
                  disabled={busy}
                />
              </div>

              {error && <div className="login-error animate-fade-in">⚠ {error}</div>}

              <button
                className="btn btn-primary btn-full btn-lg mt-16"
                type="submit"
                disabled={busy}
              >
                {loading && !demoLoading
                  ? <><span className="spinner" /> Signing in…</>
                  : 'Sign In →'
                }
              </button>
            </form>
          )}

          {/* Register form */}
          {tab === 'register' && (
            <form onSubmit={handleRegister} noValidate>
              <div className="input-group">
                <label className="input-label">Full Name</label>
                <input
                  className="input"
                  type="text"
                  value={regName}
                  onChange={e => setRegName(e.target.value)}
                  placeholder="Jane Smith"
                  autoFocus
                  disabled={busy}
                />
              </div>

              <div className="input-group mt-16">
                <label className="input-label">Email</label>
                <input
                  className="input"
                  type="email"
                  value={regEmail}
                  onChange={e => setRegEmail(e.target.value)}
                  placeholder="you@example.com"
                  disabled={busy}
                />
              </div>

              <div className="input-group mt-16">
                <label className="input-label">Role</label>
                <select
                  className="input"
                  value={regRole}
                  onChange={e => setRegRole(e.target.value)}
                  disabled={busy}
                >
                  <option value="patient">Patient</option>
                  <option value="caregiver">Caregiver</option>
                  <option value="hospital">Hospital Staff</option>
                </select>
              </div>

              <div className="input-group mt-16">
                <label className="input-label">Password</label>
                <input
                  className="input"
                  type="password"
                  value={regPassword}
                  onChange={e => setRegPassword(e.target.value)}
                  placeholder="Min. 8 characters"
                  disabled={busy}
                />
              </div>

              <div className="input-group mt-16">
                <label className="input-label">Confirm Password</label>
                <input
                  className="input"
                  type="password"
                  value={regConfirm}
                  onChange={e => setRegConfirm(e.target.value)}
                  placeholder="Repeat password"
                  disabled={busy}
                />
              </div>

              {error && <div className="login-error animate-fade-in">⚠ {error}</div>}

              <button
                className="btn btn-primary btn-full btn-lg mt-16"
                type="submit"
                disabled={busy}
              >
                {loading && !demoLoading
                  ? <><span className="spinner" /> Creating account…</>
                  : 'Create Account →'
                }
              </button>
            </form>
          )}
        </div>

        <p className="login-footer">
          Secured with TOTP · AES-256 encrypted · HIPAA compliant
        </p>
      </div>
    </div>
  )
}
