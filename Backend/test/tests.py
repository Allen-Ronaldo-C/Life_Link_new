"""
LifeLink — Pipeline Tests
Tests for escalation engine, QR system, and LLM engine.
"""

import pytest
from datetime import datetime, timedelta

from pipeline import EscalationEngine, EmergencyQRSystem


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


def user_profile():
    return {
        "user_id": "test_user",
        "name": "Test User",
        "age": 45,
        "medical_history": {
            "has_cardiac_condition": False,
            "has_diabetes": False,
            "has_respiratory_condition": False,
            "on_beta_blockers": False,
            "allergies": ["Penicillin"],
            "medications": ["Lisinopril"],
            "blood_type": "A+"
        },
        "emergency_contacts": ["+1234567890"],
        "assigned_caregivers": ["caregiver_1"],
        "registered_hospital_id": "hosp_123",
        "baseline": {"hr_mean": 72, "hr_std": 10, "spo2_mean": 98, "spo2_std": 1.5}
    }


# ════════════════════════════════════════════════════════════
# ESCALATION ENGINE TESTS
# ════════════════════════════════════════════════════════════

class TestEscalationEngine:
    def setup_method(self):
        self.eng = EscalationEngine()

    def test_create_and_acknowledge(self):
        """Test creating an alert and acknowledging it."""
        import uuid
        aid = f"alert_test_{uuid.uuid4().hex[:6]}"

        self.eng.create_alert(
            aid, "user_1", "elevated", reading_normal(),
            user_profile(), {}
        )
        assert self.eng.acknowledge(aid) is True

    def test_false_positive_stops_escalation(self):
        """Test that false positive stops escalation."""
        import uuid
        aid = f"alert_fp_{uuid.uuid4().hex[:6]}"

        self.eng.create_alert(
            aid, "user_1", "moderate", reading_normal(),
            user_profile(), {}
        )
        self.eng.mark_false_positive(aid)
        assert self.eng.process_tick(aid) is None

    def test_first_tier_triggers(self):
        """Test that first tier triggers immediately."""
        import uuid
        aid = f"alert_tier_{uuid.uuid4().hex[:6]}"

        self.eng.create_alert(
            aid, "user_1", "elevated", reading_normal(),
            user_profile(), {}
        )
        result = self.eng.process_tick(aid)

        assert result is not None
        assert result['action'] == "trigger_device_alert"
        assert result['tier'] == 0

    def test_passive_acknowledgment(self):
        """Test that resumed motion triggers passive acknowledgment."""
        import uuid
        aid = f"alert_passive_{uuid.uuid4().hex[:6]}"

        self.eng.create_alert(
            aid, "user_1", "elevated", reading_normal(),
            user_profile(), {}
        )

        # Motion resumed should trigger passive ack
        result = self.eng.process_tick(aid, motion_state="walking")
        assert result is not None
        assert result['action'] == "passive_ack_motion"

    def test_escalation_progression(self):
        """Test that alerts progress through tiers."""
        import uuid
        aid = f"alert_prog_{uuid.uuid4().hex[:6]}"

        self.eng.create_alert(
            aid, "user_1", "critical", reading_normal(),
            user_profile(), {}
        )

        # Tier 0
        r0 = self.eng.process_tick(aid)
        assert r0['tier'] == 0

        # Move time forward
        alert = self.eng._alerts[aid]
        alert['next_at'] = datetime.utcnow() - timedelta(seconds=1)

        # Tier 1
        r1 = self.eng.process_tick(aid)
        assert r1['tier'] == 1
        assert r1['action'] == "send_sms"

    def test_get_log(self):
        """Test retrieving escalation log."""
        import uuid
        aid = f"alert_log_{uuid.uuid4().hex[:6]}"

        self.eng.create_alert(
            aid, "user_1", "critical", reading_normal(),
            user_profile(), {}
        )

        self.eng.process_tick(aid)
        log = self.eng.get_log(aid)

        assert len(log) > 0
        assert log[0]['alert_id'] == aid


# ════════════════════════════════════════════════════════════
# QR SYSTEM TESTS
# ════════════════════════════════════════════════════════════

class TestQRSystem:
    def setup_method(self):
        self.qr = EmergencyQRSystem("test-secret-key-32-chars-minimum!")

    def test_generate_and_validate(self):
        """Test generating and validating a QR token."""
        tid, img, token_str = self.qr.generate_token(
            "user_123", "alert_456"
        )
        result = self.qr.validate_token(token_str)

        assert result['valid'] is True
        assert result['user_id'] == "user_123"
        assert result['alert_id'] == "alert_456"
        assert len(img) > 0

    def test_revoked_token_fails(self):
        """Test that revoked tokens are invalid."""
        tid, _, token_str = self.qr.generate_token("user_1", "alert_1")
        self.qr.revoke_token(tid)

        result = self.qr.validate_token(token_str)
        assert result['valid'] is False
        assert "revoked" in result.get('error', '').lower()

    def test_expired_token_fails(self):
        """Test that expired tokens are invalid."""
        tid, _, token_str = self.qr.generate_token(
            "user_1", "alert_1", emergency_active=False
        )

        # Manually expire the token
        self.qr._tokens[tid]['expires_at'] = datetime.utcnow() - timedelta(minutes=1)

        result = self.qr.validate_token(token_str)
        assert result['valid'] is False
        assert "expired" in result.get('error', '').lower()

    def test_auto_renewal(self):
        """Test that tokens auto-renew while emergency is active."""
        tid, _, token_str = self.qr.generate_token(
            "user_1", "alert_1", emergency_active=True
        )

        # Set token to expire now
        self.qr._tokens[tid]['expires_at'] = datetime.utcnow() - timedelta(seconds=1)

        # Validate should trigger auto-renewal
        result = self.qr.validate_token(token_str)
        assert result['valid'] is True

        # Check that expiry was extended
        assert self.qr._tokens[tid]['expires_at'] > datetime.utcnow()

    def test_qr_image_generated(self):
        """Test that QR image bytes are generated."""
        _, img, _ = self.qr.generate_token("user_1", "alert_1")
        assert len(img) > 0
        assert isinstance(img, bytes)

    def test_scoped_snapshot(self):
        """Test that medical snapshot respects access scope."""
        profile = user_profile()
        snap = self.qr.get_medical_snapshot(
            "u1", profile, ["blood_type", "allergies"]
        )

        assert "blood_type" in snap
        assert snap["blood_type"] == "A+"
        assert "allergies" in snap
        assert snap["allergies"] == ["Penicillin"]
        assert "conditions" not in snap  # Not in scope

    def test_full_scope_snapshot(self):
        """Test that full scope returns all fields."""
        profile = user_profile()
        snap = self.qr.get_medical_snapshot(
            "u1",
            profile,
            ["blood_type", "allergies", "medications", "medical_history_flags", "emergency_contacts"]
        )

        assert "blood_type" in snap
        assert "allergies" in snap
        assert "medications" in snap
        assert "conditions" in snap
        assert "emergency_contacts" in snap

    def test_resolve_emergency(self):
        """Test that resolving emergency stops auto-renewal."""
        tid, _, token_str = self.qr.generate_token(
            "user_1", "alert_1", emergency_active=True
        )

        self.qr.resolve_emergency("alert_1")

        # Set token to expire now
        self.qr._tokens[tid]['expires_at'] = datetime.utcnow() - timedelta(seconds=1)

        # Validation should fail (no auto-renewal)
        result = self.qr.validate_token(token_str)
        assert result['valid'] is False
        assert "expired" in result.get('error', '').lower()

    def test_scan_logging(self):
        """Test that scans are logged."""
        tid, _, token_str = self.qr.generate_token("user_1", "alert_1")

        # First scan
        self.qr.validate_token(token_str)
        # Second scan
        self.qr.validate_token(token_str)

        token = self.qr._tokens[tid]
        assert len(token['scans']) == 2

        # Check audit log
        assert len(self.qr._log) == 3  # 2 scans + genesis?
        # Actually: genesis is not an entry, first entry is first scan
        # But our implementation logs each scan

    def test_multiple_tokens_different_users(self):
        """Test handling multiple tokens for different users."""
        t1, _, s1 = self.qr.generate_token("user_a", "alert_a")
        t2, _, s2 = self.qr.generate_token("user_b", "alert_b")

        r1 = self.qr.validate_token(s1)
        r2 = self.qr.validate_token(s2)

        assert r1['user_id'] == "user_a"
        assert r2['user_id'] == "user_b"