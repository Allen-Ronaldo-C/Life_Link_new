// src/utils/api.js
// Central API client for LifeLink backend

const BASE_URL = import.meta.env.VITE_API_URL || '/api'

function getToken() {
  return localStorage.getItem('ll_token')
}

export function setToken(token) {
  localStorage.setItem('ll_token', token)
}

export function clearToken() {
  localStorage.removeItem('ll_token')
  localStorage.removeItem('ll_user')
}

async function request(path, options = {}) {
  const token = getToken()
  const headers = {
    'Content-Type': 'application/json',
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...options.headers,
  }

  const res = await fetch(`${BASE_URL}${path}`, {
    ...options,
    headers,
  })

  if (res.status === 401) {
    clearToken()
    window.location.href = '/login'
    throw new Error('Unauthorized')
  }

  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`)
  }
  return data
}

export const api = {
  // ── Auth ────────────────────────────────────────────
  login: (username, password) =>
    request('/auth/token', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    }),

  register: (payload) =>
    request('/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // ── Health ──────────────────────────────────────────
  health: () => request('/health'),

  // ── Vitals ──────────────────────────────────────────
  submitVitals: (data) =>
    request('/vitals', { method: 'POST', body: JSON.stringify(data) }),

  // ── Symptoms ────────────────────────────────────────
  reportSymptoms: (data) =>
    request('/symptoms', { method: 'POST', body: JSON.stringify(data) }),

  // ── Alerts ──────────────────────────────────────────
  acknowledgeAlert: (alertId) =>
    request(`/alert/${alertId}/ack`, { method: 'POST' }),

  markFalsePositive: (alertId) =>
    request(`/alert/${alertId}/fp`, { method: 'POST' }),

  getAlertQR: (alertId) =>
    request(`/alert/${alertId}/qr`),

  // ── Profile ──────────────────────────────────────────
  getProfile: (userId) => request(`/profile/${userId}`),

  // ── Caregiver ────────────────────────────────────────
  getPatients: () => request('/caregiver/patients'),
  getPatientVitals: (patientId) =>
    request(`/caregiver/patient/${patientId}/vitals`),

  // ── Dispatch ─────────────────────────────────────────
  getCriticalAlerts: () => request('/dispatch/critical'),

  // ── MCP Tools ────────────────────────────────────────
  getMCPTools: () => request('/mcp/tools'),
  orchestrate: (data) =>
    request('/orchestrate', { method: 'POST', body: JSON.stringify(data) }),

  // ── Admin ─────────────────────────────────────────────
  getUsers: () => request('/admin/users'),
}

// ── Format helpers ────────────────────────────────────
export function severityColor(level) {
  const l = String(level).toLowerCase()
  if (l.includes('critical')) return 'red'
  if (l.includes('elevated')) return 'orange'
  return 'green'
}

export function severityLabel(level) {
  const l = String(level).toLowerCase()
  if (l.includes('critical')) return 'Critical'
  if (l.includes('elevated')) return 'Elevated'
  return 'Normal'
}

export function relativeTime(iso) {
  if (!iso) return '—'
  const diff = Date.now() - new Date(iso).getTime()
  const secs = Math.floor(diff / 1000)
  if (secs < 60) return `${secs}s ago`
  if (secs < 3600) return `${Math.floor(secs / 60)}m ago`
  if (secs < 86400) return `${Math.floor(secs / 3600)}h ago`
  return new Date(iso).toLocaleDateString()
}
