import { useState, useEffect } from 'react'
import { api } from '../utils/api'
import './Tools.css'

export default function Tools() {
  const [tools, setTools] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    api.getMCPTools()
      .then(setTools)
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  return (
    <div className="animate-fade-in">
      <div className="page-header">
        <div className="eyebrow">Orchestration</div>
        <h1 className="page-title">MCP Tools</h1>
        <p className="page-subtitle">Registered tool registry for AI-driven emergency orchestration</p>
      </div>

      {loading && <div className="flex items-center gap-12"><span className="spinner" /><span className="text-muted">Loading tool registry…</span></div>}
      {error && <div className="toast toast-error">⚠ {error}</div>}

      {tools && (
        <>
          <div className="tools-stats mb-24">
            <div className="tools-stat">
              <span className="tools-stat__num">{tools.tool_count}</span>
              <span className="tools-stat__label">Registered Tools</span>
            </div>
            <div className="tools-stat">
              <span className="tools-stat__num">{tools.tools?.filter(t => t.rollback_supported).length}</span>
              <span className="tools-stat__label">Rollback-Capable</span>
            </div>
            <div className="tools-stat">
              <span className="tools-stat__num">{tools.tools?.length > 0 ? Math.max(...tools.tools.map(t => t.priority_weight)).toFixed(1) : '—'}</span>
              <span className="tools-stat__label">Max Priority</span>
            </div>
          </div>

          <div className="tools-grid">
            {tools.tools?.map((tool, i) => (
              <div key={tool.tool_id} className="tool-card animate-fade-in" style={{ animationDelay: `${i * 40}ms` }}>
                <div className="tool-card__head">
                  <div className="tool-card__name">{tool.name}</div>
                  <div className="flex items-center gap-8">
                    <span className="badge badge-info">{tool.priority_weight}</span>
                    {tool.rollback_supported && (
                      <span className="badge badge-normal">rollback</span>
                    )}
                  </div>
                </div>
                <div className="tool-card__id">{tool.tool_id}</div>
                {tool.trigger_conditions?.length > 0 && (
                  <div className="tool-card__triggers">
                    {tool.trigger_conditions.map(c => (
                      <span key={c} className="trigger-tag">{c}</span>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  )
}
