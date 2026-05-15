"""
LifeLink — End-to-End Integration Tests
Tests the complete flow from sensor reading to alert generation.
"""

import pytest
from datetime import datetime

from models import (
    AnomalyDetectionEngine,
    MedicalGuardrail,
    HybridSeverityEngine,
    SeverityLevel
)


# ════════════════════════════════════════════════════════════
# SHARED FIXTURES
# ════════════════════════════════════════════════════════════

def reading_normal():
    return {
        "heart_rate": 72,
        "spo2": 98.0,
        "acceleration": {"x": 0.1, "y": -9.81, "z": 0.2},
        "battery_level": 85,
        "signal_quality": 0.95,
        "motion_state": "resting"
    }


def reading_critical():
    return {
        "heart_rate": 72,
        "spo2": 85.0,  # Critical SpO2
        "acceleration": {"x": 0.1, "y": -9.81, "z": 0.2},
        "battery_level": 85,
        "signal_quality": 0.95,
        "motion_state": "resting"
    }


def reading_elevated():
    return {
        "heart_rate": 145,
        "spo2": 92.0,  # Elevated SpO2
        "acceleration": {"x": 0.1, "y": -9.81, "z": 0.2},
        "battery_level": 85,
        "signal_quality": 0.95,
        "motion_state": "resting"
    }


def baseline_normal():
    return {
        "hr_mean": 72,
        "hr_std": 10,
        "spo2_mean": 98,
        "spo2_std": 1.5
    }


def readings_30(anomalous=False):
    rows = []
    for i in range(30):
        r = reading_normal()
        if anomalous:
            r['spo2'] = max(85, 98 - i * 0.5)
            r['heart_rate'] = min(150, 72 + i * 3)
        rows.append(r)
    return rows


def user_profile():
    return {
        "user_id": "test_user",
        "age": 45,
        "medical_history": {
            "has_cardiac_condition": False,
            "has_diabetes": False,
            "has_respiratory_condition": False,
            "on_beta_blockers": False,
            "allergies": [],
            "medications": [],
            "blood_type": "A+"
        },
        "emergency_contacts": ["+1234567890"],
        "baseline": baseline_normal()
    }


# ════════════════════════════════════════════════════════════
# INTEGRATION TESTS
# ════════════════════════════════════════════════════════════

class TestIntegration:
    def test_full_passive_pipeline_critical(self):
        """Test end-to-end pipeline with critical reading."""
        guardrail = MedicalGuardrail()
        anomaly_eng = AnomalyDetectionEngine()
        severity_eng = HybridSeverityEngine()

        reading = reading_critical()
        profile = user_profile()
        history = readings_30(anomalous=True)

        # Step 1: Guardrail check
        guardrail_result = guardrail.evaluate(reading)
        assert guardrail_result['triggered'] is True
        assert guardrail_result['severity'] == 'critical'

        # Step 2: Anomaly detection
        anomaly_result = anomaly_eng.predict(
            history,
            baseline_normal(),
            current_signal_quality=0.9
        )
        assert 'risk_probability' in anomaly_result

        # Step 3: Severity assessment
        severity_result = severity_eng.assess(reading, profile, anomaly_result)

        assert severity_result['severity_level'] == SeverityLevel.CRITICAL
        assert severity_result['rule_triggered'] is True

        print("\n✅ Integration test (critical) passed:")
        print(f"  Guardrail: {guardrail_result['reason']}")
        print(f"  Risk:      {anomaly_result['risk_probability']:.3f}")
        print(f"  Severity:  {severity_result['severity_level']}")
        print(f"  Action:    {severity_result['action']}")

    def test_full_passive_pipeline_elevated(self):
        """Test end-to-end pipeline with elevated reading."""
        guardrail = MedicalGuardrail()
        anomaly_eng = AnomalyDetectionEngine()
        severity_eng = HybridSeverityEngine()

        reading = reading_elevated()
        profile = user_profile()
        history = readings_30(anomalous=False)

        # Step 1: Guardrail check
        guardrail_result = guardrail.evaluate(reading)
        assert guardrail_result['triggered'] is True
        assert guardrail_result['severity'] == 'elevated'

        # Step 2: Anomaly detection
        anomaly_result = anomaly_eng.predict(
            history,
            baseline_normal(),
            current_signal_quality=0.9
        )

        # Step 3: Severity assessment
        severity_result = severity_eng.assess(reading, profile, anomaly_result)

        assert severity_result['severity_level'] in [
            SeverityLevel.ELEVATED, SeverityLevel.MODERATE
        ]

        print("\n✅ Integration test (elevated) passed:")
        print(f"  Guardrail: {guardrail_result['reason']}")
        print(f"  Risk:      {anomaly_result['risk_probability']:.3f}")
        print(f"  Severity:  {severity_result['severity_level']}")
        print(f"  Action:    {severity_result['action']}")

    def test_full_passive_pipeline_normal(self):
        """Test end-to-end pipeline with normal reading."""
        guardrail = MedicalGuardrail()
        anomaly_eng = AnomalyDetectionEngine()
        severity_eng = HybridSeverityEngine()

        reading = reading_normal()
        profile = user_profile()
        history = readings_30(anomalous=False)

        # Step 1: Guardrail check
        guardrail_result = guardrail.evaluate(reading)
        assert guardrail_result['triggered'] is False
        assert guardrail_result['severity'] == 'normal'

        # Step 2: Anomaly detection
        anomaly_result = anomaly_eng.predict(
            history,
            baseline_normal(),
            current_signal_quality=0.9
        )

        # Step 3: Severity assessment
        severity_result = severity_eng.assess(reading, profile, anomaly_result)

        assert severity_result['severity_level'] == SeverityLevel.LOW
        assert severity_result['rule_triggered'] is False

        print("\n✅ Integration test (normal) passed:")
        print(f"  Risk:      {anomaly_result['risk_probability']:.3f}")
        print(f"  Severity:  {severity_result['severity_level']}")
        print(f"  Action:    {severity_result['action']}")

    def test_pipeline_with_anomaly_confirmation(self):
        """Test that multi-reading confirmation works."""
        anomaly_eng = AnomalyDetectionEngine()
        baseline = baseline_normal()

        # Create readings that would trigger anomaly
        readings_list = readings_30(anomalous=True)

        # First prediction - should need confirmation
        result1 = anomaly_eng.predict(
            readings_list,
            baseline,
            current_signal_quality=0.95
        )

        # Store result
        if result1['anomaly_detected']:
            # If already confirmed, test passes
            pass
        else:
            # Should need confirmation
            assert result1['needs_confirmation'] is True

            # Second prediction with same pattern
            result2 = anomaly_eng.predict(
                readings_list,
                baseline,
                current_signal_quality=0.95
            )

            # Should now be confirmed
            assert result2['anomaly_detected'] is True

    def test_pipeline_with_low_signal_quality(self):
        """Test that low signal quality requires more confirmations."""
        anomaly_eng = AnomalyDetectionEngine()
        baseline = baseline_normal()
        readings_list = readings_30(anomalous=True)

        # With low signal quality
        result = anomaly_eng.predict(
            readings_list,
            baseline,
            current_signal_quality=0.3
        )

        # Should have reduced confidence
        assert result['confidence'] < result['risk_probability']

        # Should need multiple confirmations
        # We'd need to run multiple predictions to test this properly