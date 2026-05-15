import { severityColor, severityLabel } from '../utils/api'
import './AlertItem.css'

export default function AlertItem({ alert, onAck, onFP }) {
  const level = alert?.severity?.severity_level
  const color = severityColor(level)
  const label = severityLabel(level)

  return (
    <div className={`alert-item alert-item--${color}`}>
      <div className="alert-item__head">
        <div className="flex items-center gap-8">
          <span className={`pulse-dot ${color}`} />
          <span className={`badge badge-${color === 'red' ? 'critical' : color === 'orange' ? 'elevated' : 'normal'}`}>
            {label}
          </span>
        </div>
        <span className="alert-item__id">{alert.alert_id}</span>
      </div>

      <div className="alert-item__body">
        <div className="alert-item__vitals">
          {alert.vitals && (
            <>
              <span>HR: <strong>{alert.vitals.heart_rate ?? '—'}</strong></span>
              <span>SpO₂: <strong>{alert.vitals.spo2 ?? '—'}%</strong></span>
            </>
          )}
        </div>
        {alert.guidance && (
          <p className="alert-item__guidance">{alert.guidance}</p>
        )}
      </div>

      {(onAck || onFP) && (
        <div className="alert-item__actions">
          {onAck && (
            <button className="btn btn-sm btn-success" onClick={() => onAck(alert.alert_id)}>
              ✓ Acknowledge
            </button>
          )}
          {onFP && (
            <button className="btn btn-sm btn-ghost" onClick={() => onFP(alert.alert_id)}>
              Mark False Positive
            </button>
          )}
        </div>
      )}
    </div>
  )
}
