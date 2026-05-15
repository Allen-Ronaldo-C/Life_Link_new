import './VitalCard.css'

export default function VitalCard({ label, value, unit, status = 'normal', icon, trend }) {
  return (
    <div className={`vital-card vital-card--${status}`}>
      <div className="vital-card__header">
        <span className="vital-card__icon">{icon}</span>
        <span className="vital-card__label">{label}</span>
        {trend && <span className={`vital-trend vital-trend--${trend}`}>{trend === 'up' ? '↑' : trend === 'down' ? '↓' : '→'}</span>}
      </div>
      <div className="vital-card__value">
        <span className="vital-number">{value ?? '—'}</span>
        {unit && <span className="vital-unit">{unit}</span>}
      </div>
      <div className={`vital-bar`}>
        <div className={`vital-bar__fill vital-bar__fill--${status}`} />
      </div>
    </div>
  )
}
