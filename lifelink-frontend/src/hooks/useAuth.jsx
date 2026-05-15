import { createContext, useContext, useState } from 'react'
import { api, setToken, clearToken, getRefreshToken } from '../utils/api'

const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(() => {
    try { return JSON.parse(localStorage.getItem('ll_user')) } catch { return null }
  })
  const [loading, setLoading] = useState(false)

  // Safely decode JWT payload without external lib
  function decodeJWT(token) {
    try {
      const base64 = token.split('.')[1].replace(/-/g, '+').replace(/_/g, '/')
      return JSON.parse(atob(base64))
    } catch {
      return null
    }
  }

  // POST /auth/login  { email, password }
  // Backend returns: { access_token, refresh_token, role, user_id }
  const login = async (email, password) => {
    setLoading(true)
    try {
      const data = await api.login(email, password)
      setToken(data.access_token, data.refresh_token)

      // Prefer fields the backend returns directly (role, user_id)
      // Fall back to decoding the JWT if needed
      const payload = decodeJWT(data.access_token)
      const userInfo = {
        sub:   data.user_id  || payload?.sub,
        role:  data.role     || payload?.role,
        email: payload?.email || email,
      }
      setUser(userInfo)
      localStorage.setItem('ll_user', JSON.stringify(userInfo))
      return { ok: true }
    } catch (err) {
      return { ok: false, error: err.message }
    } finally {
      setLoading(false)
    }
  }

  // POST /auth/register  { email, password, confirm_password, name, role }
  // Backend returns same shape as login
  const register = async (payload) => {
    setLoading(true)
    try {
      const data = await api.register(payload)
      setToken(data.access_token, data.refresh_token)

      const decoded = decodeJWT(data.access_token)
      const userInfo = {
        sub:   data.user_id  || decoded?.sub,
        role:  data.role     || decoded?.role,
        email: decoded?.email || payload.email,
      }
      setUser(userInfo)
      localStorage.setItem('ll_user', JSON.stringify(userInfo))
      return { ok: true }
    } catch (err) {
      return { ok: false, error: err.message }
    } finally {
      setLoading(false)
    }
  }

  // POST /auth/logout  { refresh_token }
  const logout = async () => {
    try {
      const rt = getRefreshToken()
      if (rt) await api.logout(rt).catch(() => {})
    } finally {
      clearToken()
      setUser(null)
    }
  }

  return (
    <AuthContext.Provider value={{ user, login, register, logout, loading }}>
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  return useContext(AuthContext)
}
