import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from enum import Enum
from datetime import datetime, timedelta
from typing import List, Tuple, Optional
from loguru import logger

try:
    import flwr as fl
    FLWR_AVAILABLE = True
except ImportError:
    FLWR_AVAILABLE = False


# ════════════════════════════════════════════════════════════
# SHARED ENUMS
# ════════════════════════════════════════════════════════════

class SeverityLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    ELEVATED = "elevated"
    CRITICAL = "critical"


class FallState(str, Enum):
    NORMAL = "normal"
    IMPACT_DETECTED = "impact_detected"
    AWAITING_RECOVERY = "awaiting_recovery"
    CONFIRMED_FALL = "confirmed_fall"
    FALSE_POSITIVE = "false_positive"


# ════════════════════════════════════════════════════════════
# 1. VITAL SIGN ANOMALY DETECTOR
# ════════════════════════════════════════════════════════════

class TemporalAttention(nn.Module):
    """Shows WHICH timesteps triggered the anomaly — makes alerts explainable."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.w = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_out: torch.Tensor):
        weights = F.softmax(self.w(lstm_out), dim=1)
        context = torch.sum(weights * lstm_out, dim=1)
        return context, weights.squeeze(-1)


class VitalSignAnomalyDetector(nn.Module):
    def __init__(
        self,
        n_features=4,
        seq_len=30,
        cnn_channels=None,
        lstm_hidden=128,
        dropout=0.3
    ):
        super().__init__()
        if cnn_channels is None:
            cnn_channels = [32, 64, 128]
        self.n_features = n_features
        self.seq_len = seq_len

        layers, in_ch = [], n_features
        for out_ch in cnn_channels:
            layers += [
                nn.Conv1d(in_ch, out_ch, 2, padding=1),
                nn.ReLU(),
                nn.BatchNorm1d(out_ch),
                nn.Dropout(dropout * 0.5)
            ]
            in_ch = out_ch
        self.cnn = nn.Sequential(*layers)
        self.pool = nn.MaxPool1d(2, stride=1, padding=1)

        self.bilstm = nn.LSTM(
            cnn_channels[-1],
            lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        self.attn = TemporalAttention(lstm_hidden * 2)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.cnn(x.permute(0, 2, 1))
        x = self.pool(x).permute(0, 2, 1)
        lstm_out, _ = self.bilstm(x)
        context, attn_w = self.attn(lstm_out)
        return self.head(context), attn_w


class MedicalGuardrail:
    """Non-negotiable rule thresholds."""

    CRITICAL = [
        (lambda r: r['spo2'] < 88, "SpO2 critically low (<88%)"),
        (lambda r: r['heart_rate'] < 40, "Heart rate critically low (<40 BPM)"),
        (lambda r: r['heart_rate'] > 160, "Heart rate critically high (>160 BPM)"),
    ]
    ELEVATED = [
        (lambda r: 88 <= r['spo2'] < 93, "SpO2 low (88-93%)"),
        (lambda r: 40 <= r['heart_rate'] < 50, "Heart rate low (40-50 BPM)"),
        (lambda r: 130 < r['heart_rate'] <= 160, "Heart rate elevated (130-160 BPM)"),
    ]

    def evaluate(self, reading: dict) -> dict:
        for check, msg in self.CRITICAL:
            if check(reading):
                return {"severity": "critical", "triggered": True, "reason": msg}
        for check, msg in self.ELEVATED:
            if check(reading):
                return {"severity": "elevated", "triggered": True, "reason": msg}
        return {"severity": "normal", "triggered": False, "reason": None}


class AnomalyDetectionEngine:
    """Wraps VitalSignAnomalyDetector with quality-aware inference."""

    RISK_THRESHOLD = 0.65
    SIGNAL_THRESHOLD = 0.5

    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = VitalSignAnomalyDetector().to(self.device)
        if model_path:
            self.model.load_state_dict(
                torch.load(model_path, map_location=self.device)
            )
        else:
            logger.warning("No model path — untrained weights (demo/test mode)")
        self.model.eval()
        self._buf: list = []
        self._confirm = 1

    def preprocess(self, readings: list, baseline: dict) -> torch.Tensor:
        feats = []
        for r in readings:
            a = r.get('acceleration', {'x': 0, 'y': 0, 'z': 9.81})
            feats.append([
                (r['heart_rate'] - baseline['hr_mean']) / (baseline['hr_std'] + 1e-8),
                (r['spo2'] - baseline['spo2_mean']) / (baseline['spo2_std'] + 1e-8),
                (a['x']**2 + a['y']**2 + a['z']**2) ** 0.5,
                r.get('signal_quality', 1.0)
            ])
        while len(feats) < 30:
            feats.insert(0, [0.0, 0.0, 9.81, 1.0])
        return torch.tensor(feats[:30], dtype=torch.float32).unsqueeze(0).to(self.device)

    def predict(self, readings: list, baseline: dict, current_signal_quality: float) -> dict:
        x = self.preprocess(readings, baseline)
        with torch.no_grad():
            risk_prob, attn_w = self.model(x)
        risk_prob = risk_prob.item()
        attn_w = attn_w.squeeze().tolist()

        if current_signal_quality < self.SIGNAL_THRESHOLD:
            confidence = risk_prob * current_signal_quality
            self._confirm = 3
        else:
            confidence = risk_prob
            self._confirm = 1

        flagged = risk_prob > self.RISK_THRESHOLD
        self._buf.append(flagged)
        if len(self._buf) > self._confirm:
            self._buf.pop(0)
        confirmed = (len(self._buf) >= self._confirm and
                     all(self._buf[-self._confirm:]))

        top_idx = sorted(
            range(len(attn_w)),
            key=lambda i: attn_w[i],
            reverse=True
        )[:3]
        factors = [
            f"T+{i+1}s: HR={readings[i].get('heart_rate')}bpm, SpO2={readings[i].get('spo2')}%"
            for i in top_idx if i < len(readings)
        ]
        return {
            "risk_probability": round(risk_prob, 4),
            "anomaly_detected": confirmed,
            "raw_anomaly_flag": flagged,
            "confidence": round(confidence, 4),
            "attention_weights": attn_w,
            "contributing_factors": factors,
            "needs_confirmation": not confirmed and flagged,
            "signal_quality": current_signal_quality
        }


# ════════════════════════════════════════════════════════════
# 2. FALL DETECTOR
# ════════════════════════════════════════════════════════════

FALL_CLASSES = ["resting", "walking", "exercising", "falling", "fallen_no_recovery"]


class MultiScaleFallDetector(nn.Module):
    def __init__(self, n_classes: int = 5, dropout: float = 0.3):
        super().__init__()
        self.b3 = self._branch(3, 64)
        self.b7 = self._branch(7, 64)
        self.b15 = self._branch(15, 64)
        self.fusion = nn.Sequential(
            nn.Linear(192, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, n_classes)
        )

    def _branch(self, k: int, out: int) -> nn.Sequential:
        p = k // 2
        return nn.Sequential(
            nn.Conv1d(3, 32, k, padding=p),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Conv1d(32, out, k, padding=p),
            nn.ReLU(),
            nn.BatchNorm1d(out),
            nn.AdaptiveAvgPool1d(1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.permute(0, 2, 1)
        fused = torch.cat([
            self.b3(t).squeeze(-1),
            self.b7(t).squeeze(-1),
            self.b15(t).squeeze(-1)
        ], dim=1)
        return self.fusion(fused)


class FallDetectionStateMachine:
    """Eliminates false positives via recovery window logic."""

    RECOVERY_WINDOW = 30
    IMPACT_THRESHOLD = 20.0

    def __init__(self):
        self.state = FallState.NORMAL
        self.impact_time: Optional[datetime] = None
        self.post_impact: list = []

    def update(self, prediction: str, magnitude: float, ts: datetime) -> dict:
        if self.state == FallState.NORMAL:
            if prediction == "falling" and magnitude > self.IMPACT_THRESHOLD:
                self.state = FallState.IMPACT_DETECTED
                self.impact_time = ts
                self.post_impact = []
                return {
                    "state": self.state,
                    "action_required": False,
                    "message": "Impact detected — monitoring for recovery"
                }

        elif self.state == FallState.IMPACT_DETECTED:
            self.state = FallState.AWAITING_RECOVERY
            return self.update(prediction, magnitude, ts)

        elif self.state == FallState.AWAITING_RECOVERY:
            self.post_impact.append(magnitude)
            elapsed = (ts - self.impact_time).total_seconds()

            if magnitude > 5.0 and prediction in ["walking", "resting"]:
                self._reset()
                return {
                    "state": FallState.FALSE_POSITIVE,
                    "action_required": False,
                    "message": "False positive — normal motion resumed"
                }

            if len(self.post_impact) >= 5:
                if (np.var(self.post_impact[-5:]) > 2.0 and
                        prediction == "fallen_no_recovery"):
                    self.state = FallState.CONFIRMED_FALL
                    return {
                        "state": self.state,
                        "action_required": True,
                        "message": "Fall confirmed — erratic post-impact motion"
                    }

            if elapsed >= self.RECOVERY_WINDOW:
                self.state = FallState.CONFIRMED_FALL
                return {
                    "state": self.state,
                    "action_required": True,
                    "message": f"Fall confirmed — no recovery in {self.RECOVERY_WINDOW}s"
                }

        return {
            "state": self.state,
            "action_required": self.state == FallState.CONFIRMED_FALL,
            "message": f"State: {self.state.value}"
        }

    def _reset(self):
        self.state = FallState.NORMAL
        self.impact_time = None
        self.post_impact = []


class FallDetectionEngine:
    """Feed single accelerometer readings; returns result when window is complete."""

    WINDOW = 50

    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = MultiScaleFallDetector(n_classes=len(FALL_CLASSES)).to(self.device)
        if model_path:
            self.model.load_state_dict(
                torch.load(model_path, map_location=self.device)
            )
        self.model.eval()
        self.sm = FallDetectionStateMachine()
        self._buf: list = []

    def update(self, ax: float, ay: float, az: float) -> Optional[dict]:
        self._buf.append([ax, ay, az])
        if len(self._buf) < self.WINDOW:
            return None
        window = self._buf[-self.WINDOW:]
        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = F.softmax(self.model(x), dim=1).squeeze()
        idx = probs.argmax().item()
        result = self.sm.update(
            FALL_CLASSES[idx],
            (ax**2 + ay**2 + az**2) ** 0.5,
            datetime.utcnow()
        )
        result.update({
            "model_prediction": FALL_CLASSES[idx],
            "confidence": probs[idx].item()
        })
        self._buf = self._buf[self.WINDOW // 2:]
        return result


# ════════════════════════════════════════════════════════════
# 3. HYBRID SEVERITY ENGINE
# ════════════════════════════════════════════════════════════

class SeverityMLP(nn.Module):
    """12 input features MLP for severity refinement."""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(dropout * 0.7),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RuleGuardrail:
    """Non-negotiable thresholds. locked=True blocks MLP override."""

    def evaluate(self, reading: dict, fall_confirmed: bool = False) -> dict:
        crits = [
            (reading.get('spo2', 100) < 88, "SpO2 critically low (<88%)"),
            (reading.get('heart_rate', 72) < 40, "Heart rate critically low (<40 BPM)"),
            (reading.get('heart_rate', 72) > 160, "Heart rate critically high (>160 BPM)"),
            (fall_confirmed, "Confirmed fall with no recovery"),
        ]
        for cond, reason in crits:
            if cond:
                return {
                    "level": SeverityLevel.CRITICAL,
                    "triggered": True,
                    "reason": reason,
                    "locked": True
                }
        elevs = [
            (88 <= reading.get('spo2', 100) < 93, "SpO2 low (88-93%)"),
            (40 <= reading.get('heart_rate', 72) < 50, "Heart rate low (40-50 BPM)"),
            (130 < reading.get('heart_rate', 72) <= 160, "Heart rate elevated (130-160 BPM)"),
        ]
        for cond, reason in elevs:
            if cond:
                return {
                    "level": SeverityLevel.ELEVATED,
                    "triggered": True,
                    "reason": reason,
                    "locked": False
                }
        return {
            "level": SeverityLevel.LOW,
            "triggered": False,
            "reason": None,
            "locked": False
        }


class ContextualModifier:
    """Selects escalation action based on context. Does NOT change severity band."""

    PATHS = {
        SeverityLevel.CRITICAL: ["device_alert", "caregiver_sms", "ems_call", "hospital_dashboard"],
        SeverityLevel.ELEVATED: ["device_alert", "caregiver_sms", "emergency_contact_call"],
        SeverityLevel.MODERATE: ["device_alert", "user_notification"],
        SeverityLevel.LOW: ["log_only"],
    }

    def select_action(self, severity: SeverityLevel, ctx: dict) -> dict:
        caregiver = ctx.get('caregiver_nearby', False)
        exercising = ctx.get('is_exercising', False)
        hour = ctx.get('hour_of_day', 12)
        mods, action = [], "monitor"

        if severity == SeverityLevel.CRITICAL:
            action = "alert_caregiver_and_ems_parallel" if caregiver else "call_ems_immediately"
            if ctx.get('location_type') == 'remote':
                action = "call_ems_immediately"
                mods.append("Remote location — direct EMS, no delay")
        elif severity == SeverityLevel.ELEVATED:
            if exercising:
                action = "recheck_60s"
                mods.append("Exercise context — recheck before escalating")
            else:
                action = "alert_caregiver" if caregiver else "notify_emergency_contact"
            if hour < 6 or hour > 22:
                mods.append("Night-time — elevated vigilance")
        elif severity == SeverityLevel.MODERATE:
            action = "notify_user_and_monitor"

        return {
            "action": action,
            "modifiers": mods,
            "escalation_path": self.PATHS.get(severity, ["log_only"])
        }


class HybridSeverityEngine:
    """Single entry point for severity assessment."""

    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        self.guardrail = RuleGuardrail()
        self.modifier = ContextualModifier()
        self.device = torch.device(device)
        self.mlp = SeverityMLP().to(self.device)
        if model_path:
            self.mlp.load_state_dict(
                torch.load(model_path, map_location=self.device)
            )
        else:
            logger.warning("SeverityMLP untrained — rule-based only until trained")
        self.mlp.eval()

    def assess(
        self,
        reading: dict,
        user_profile: dict,
        anomaly_result: dict,
        fall_confirmed: bool = False,
        context: dict = None
    ) -> dict:
        ctx = context or {}

        rule = self.guardrail.evaluate(reading, fall_confirmed)
        if rule['locked']:
            ctx_out = self.modifier.select_action(SeverityLevel.CRITICAL, ctx)
            return {
                "severity_level": SeverityLevel.CRITICAL,
                "severity_score": 100.0,
                "rule_triggered": True,
                "rule_trigger_reason": rule['reason'],
                "mlp_score": None,
                **ctx_out,
                "confidence": 1.0
            }

        try:
            feats = self._features(reading, user_profile, anomaly_result, ctx)
            x = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(self.device)
            with torch.no_grad():
                mlp_score = self.mlp(x).item()
        except Exception as e:
            logger.warning(f"MLP inference failed: {e} — using fallback")
            mlp_score = 0.5 if rule['triggered'] else 0.2

        score = mlp_score * 100
        if rule['level'] == SeverityLevel.ELEVATED or score > 70:
            severity = SeverityLevel.ELEVATED
        elif score > 40:
            severity = SeverityLevel.MODERATE
        else:
            severity = SeverityLevel.LOW

        ctx_out = self.modifier.select_action(severity, ctx)
        return {
            "severity_level": severity,
            "severity_score": round(score, 2),
            "rule_triggered": rule['triggered'],
            "rule_trigger_reason": rule.get('reason'),
            "mlp_score": round(mlp_score, 4),
            **ctx_out,
            "confidence": round(anomaly_result.get('confidence', 0.8), 4)
        }

    def _features(self, reading, profile, anomaly, ctx) -> list:
        bl = profile.get('baseline', {
            'hr_mean': 72,
            'hr_std': 10,
            'spo2_mean': 98,
            'spo2_std': 1.5
        })
        acc = reading.get('acceleration', {'x': 0, 'y': 0, 'z': 9.81})
        med = profile.get('medical_history', {})
        age = profile.get('age', 40)
        h = ctx.get('hour_of_day', 12)
        return [
            min(abs(reading['heart_rate'] - bl['hr_mean']) / (bl['hr_mean'] + 1e-8) * 100 / 50, 1.0),
            min(abs(reading['spo2'] - bl['spo2_mean']) / (bl['spo2_mean'] + 1e-8) * 100 / 10, 1.0),
            min((acc['x']**2 + acc['y']**2 + acc['z']**2)**0.5 / 30, 1.0),
            min(ctx.get('time_since_normal_s', 0) / 300, 1.0),
            {'resting': 0, 'walking': 1, 'exercising': 2}.get(
                reading.get('motion_state', 'resting'), 0) / 2,
            reading.get('signal_quality', 1.0),
            (0 if age < 18 else (2 if age > 65 else 1)) / 2,
            float(med.get('has_cardiac_condition', False)),
            float(med.get('has_respiratory_condition', False)),
            float(med.get('on_beta_blockers', False)),
            math.sin(2 * math.pi * h / 24),
            min(ctx.get('anomaly_frequency_7d', 0) / 10, 1.0)
        ]


# ════════════════════════════════════════════════════════════
# 4. FEDERATED LEARNING
# ════════════════════════════════════════════════════════════

class DifferentialPrivacy:
    """Gaussian mechanism for gradient privacy."""

    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        max_grad_norm: float = 1.0
    ):
        self.epsilon = epsilon
        self.delta = delta
        self.clip = max_grad_norm
        self.sigma = math.sqrt(2 * math.log(1.25 / delta)) / epsilon
        logger.info(f"DP: epsilon={epsilon}, delta={delta}, sigma={self.sigma:.4f}")

    def privatize(self, grads: List[Optional[torch.Tensor]]) -> List[Optional[torch.Tensor]]:
        result = []
        for g in grads:
            if g is None:
                result.append(None)
                continue
            clipped = g * min(1.0, self.clip / (g.norm(2) + 1e-8))
            result.append(
                clipped + torch.normal(0, self.sigma * self.clip, size=g.shape)
            )
        return result


class LocalTrainer:
    """Trains on device-local data only. Transmits weight deltas."""

    def __init__(
        self,
        model: nn.Module,
        dp: Optional[DifferentialPrivacy] = None,
        lr: float = 0.001,
        epochs: int = 5,
        device: str = "cpu"
    ):
        self.model = model.to(torch.device(device))
        self.dp = dp or DifferentialPrivacy()
        self.opt = torch.optim.Adam(model.parameters(), lr=lr)
        self.loss_fn = nn.BCELoss()
        self.epochs = epochs
        self.device = torch.device(device)

    def get_params(self) -> List[np.ndarray]:
        return [v.cpu().numpy() for v in self.model.state_dict().values()]

    def set_params(self, params: List[np.ndarray]):
        sd = {k: torch.tensor(v) for k, v in zip(self.model.state_dict().keys(), params)}
        self.model.load_state_dict(sd, strict=True)

    def train(self, data: List[Tuple], apply_dp: bool = True) -> dict:
        if not data:
            return {
                "weight_delta": None,
                "loss": None,
                "samples": 0,
                "dp_applied": False
            }
        init = self.get_params()
        total_loss, n = 0.0, 0
        self.model.train()
        for _ in range(self.epochs):
            for X, y in data:
                X, y = X.to(self.device), y.to(self.device).float()
                self.opt.zero_grad()
                pred, _ = self.model(X)
                loss = self.loss_fn(pred.squeeze(), y)
                loss.backward()
                if apply_dp:
                    pvt = self.dp.privatize([p.grad for p in self.model.parameters()])
                    for p, g in zip(self.model.parameters(), pvt):
                        if p.grad is not None and g is not None:
                            p.grad.data = g
                self.opt.step()
                total_loss += loss.item()
                n += len(y)
        final = self.get_params()
        return {
            "weight_delta": [f - i for i, f in zip(init, final)],
            "loss": total_loss / self.epochs,
            "samples": n,
            "dp_applied": apply_dp,
            "dp_epsilon": self.dp.epsilon,
            "dp_delta": self.dp.delta
        }


class FedAvgAggregator:
    """Server-side: w_global = sum(n_i/N * w_i)"""

    def aggregate(self, updates: List[dict]) -> Optional[List[np.ndarray]]:
        valid = [u for u in updates if u.get('weight_delta')]
        if not valid:
            logger.warning("No valid client updates")
            return None
        N = sum(u['samples'] for u in valid)
        agg = None
        for u in valid:
            w = u['samples'] / N
            if agg is None:
                agg = [d * w for d in u['weight_delta']]
            else:
                agg = [a + d * w for a, d in zip(agg, u['weight_delta'])]
        logger.success(f"FedAvg: {len(valid)} clients, {N} samples")
        return agg


if FLWR_AVAILABLE:
    class LifeLinkFLClient(fl.client.NumPyClient):
        def __init__(self, model: nn.Module, data: List[Tuple]):
            self.trainer = LocalTrainer(model)
            self.data = data

        def get_parameters(self, config):
            return self.trainer.get_params()

        def fit(self, params, config):
            self.trainer.set_params(params)
            r = self.trainer.train(self.data, apply_dp=True)
            return self.trainer.get_params(), r['samples'], {"loss": r['loss']}

        def evaluate(self, params, config):
            return 0.0, len(self.data), {"accuracy": 0.0}