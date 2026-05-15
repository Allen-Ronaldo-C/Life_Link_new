"""
LifeLink — MCP Orchestration Tests
Tests for RAG tool selector, planner, executor, and audit logger.
"""

import asyncio
import pytest
from datetime import datetime

from mcp_orchestrator import (
    RAGToolSelector,
    MCPPlanner,
    MCPExecutor,
    MCPOrchestrationPipeline,
    OrchestrationAuditLogger,
    MCP_TOOL_REGISTRY
)


# ════════════════════════════════════════════════════════════
# TEST FIXTURES
# ════════════════════════════════════════════════════════════

def severity_critical():
    return {
        "severity_level": "critical",
        "severity_score": 95.0,
        "rule_triggered": True,
        "rule_trigger_reason": "SpO2 critically low (<88%)",
        "action": "call_ems_immediately",
        "modifiers": [],
        "escalation_path": [],
        "confidence": 0.98
    }


def severity_elevated():
    return {
        "severity_level": "elevated",
        "severity_score": 65.0,
        "rule_triggered": True,
        "rule_trigger_reason": "Heart rate elevated (130-160 BPM)",
        "action": "notify_emergency_contact",
        "modifiers": [],
        "escalation_path": [],
        "confidence": 0.85
    }


def anomaly_positive():
    return {
        "risk_probability": 0.87,
        "anomaly_detected": True,
        "confidence": 0.9
    }


def user_profile():
    return {
        "user_id": "test_patient_01",
        "age": 68,
        "medical_history": {
            "has_cardiac_condition": True,
            "has_diabetes": False,
            "has_respiratory_condition": False,
            "on_beta_blockers": True,
            "medications": ["Metoprolol 25mg"],
            "allergies": ["Penicillin"],
            "blood_type": "O+"
        },
        "emergency_contacts": ["+91987654321"],
        "assigned_caregivers": ["caregiver_priya_01"],
        "registered_hospital_id": "hosp_city_general",
        "baseline": {"hr_mean": 72, "hr_std": 10, "spo2_mean": 98, "spo2_std": 1.5}
    }


def reading():
    return {
        "heart_rate": 145,
        "spo2": 85.0,
        "acceleration": {"x": 0.1, "y": -9.81, "z": 0.2},
        "signal_quality": 0.92,
        "motion_state": "resting"
    }


# ════════════════════════════════════════════════════════════
# RAG TOOL SELECTOR TESTS
# ════════════════════════════════════════════════════════════

class TestRAGToolSelector:
    def test_registry_has_expected_tools(self):
        """Test that tool registry contains all expected tools."""
        ids = {t['tool_id'] for t in MCP_TOOL_REGISTRY}
        expected = {
            "ems_dispatch", "hospital_dashboard", "ehr_lookup",
            "sms_gateway", "fl_coordinator", "qr_issuer", "checkin_ping"
        }
        assert expected == ids

    def test_keyword_select_critical_returns_ems(self):
        """Test keyword selection returns EMS for critical severity."""
        sel = RAGToolSelector(embed_model="dummy-no-model")  # Forces keyword fallback
        tools = sel.select_tools(
            "Patient has critically low SpO2 and no caregiver nearby",
            severity_level="critical",
            active_conditions=["critical_vitals", "no_caregiver"],
            top_k=4
        )
        tool_ids = [t['tool_id'] for t in tools]
        assert "ems_dispatch" in tool_ids

    def test_elevated_selects_sms_not_ems(self):
        """Test elevated severity selects SMS but not EMS."""
        sel = RAGToolSelector(embed_model="dummy-no-model")
        tools = sel.select_tools(
            "Patient has elevated heart rate, caregiver assigned",
            severity_level="elevated",
            active_conditions=["elevated_not_critical", "caregiver_assigned"],
            top_k=4
        )
        tool_ids = [t['tool_id'] for t in tools]
        assert "sms_gateway" in tool_ids
        assert "ems_dispatch" not in tool_ids

    def test_tool_context_for_llm_contains_schema(self):
        """Test that tool context includes schema information."""
        sel = RAGToolSelector(embed_model="dummy")
        tools = sel.select_tools(
            "test", "critical", ["critical_vitals"], top_k=2
        )
        ctx = sel.get_tool_context_for_llm(tools)

        assert "tool_id" in ctx
        assert "input_schema" in ctx.lower() or "Input" in ctx
        assert "output_schema" in ctx.lower() or "Output" in ctx

    def test_relevance_scores_are_sorted(self):
        """Test that tools are returned in descending relevance order."""
        sel = RAGToolSelector(embed_model="dummy-no-model")
        tools = sel.select_tools(
            "test", "critical", ["critical_vitals", "ems_dispatched"], top_k=4
        )

        scores = [t.get('relevance_score', 0) for t in tools]
        assert scores == sorted(scores, reverse=True)


# ════════════════════════════════════════════════════════════
# MCP PLANNER TESTS (fallback mode)
# ════════════════════════════════════════════════════════════

class TestMCPPlanner:
    def setup_method(self):
        self.planner = MCPPlanner(llm_client=None)  # No LLM — uses fallback
        self.selector = RAGToolSelector(embed_model="dummy")

    def test_fallback_plan_critical_includes_ems(self):
        """Test that critical severity fallback plan includes EMS."""
        tools = self.selector.select_tools(
            "critical spo2", "critical", ["critical_vitals"], top_k=4
        )
        plan = self.planner.create_plan(
            emergency_context="SpO2 critically low",
            severity_result=severity_critical(),
            selected_tools=tools,
            tool_selector=self.selector,
            patient_id="test_patient_01",
            alert_id="alert_test_001",
            available_data={}
        )

        assert plan['generated_by'] == 'rule_fallback'
        tool_ids = [s['tool_id'] for s in plan['steps']]
        assert 'ems_dispatch' in tool_ids

    def test_fallback_plan_elevated_no_ems(self):
        """Test that elevated severity fallback plan doesn't include EMS."""
        tools = self.selector.select_tools(
            "elevated hr caregiver", "elevated", ["elevated_not_critical"], top_k=4
        )
        plan = self.planner.create_plan(
            emergency_context="HR elevated, caregiver assigned",
            severity_result=severity_elevated(),
            selected_tools=tools,
            tool_selector=self.selector,
            patient_id="test_patient_01",
            alert_id="alert_test_002",
            available_data={}
        )

        tool_ids = [s['tool_id'] for s in plan['steps']]
        assert 'ems_dispatch' not in tool_ids

    def test_plan_has_required_fields(self):
        """Test that plan contains all required fields."""
        tools = self.selector.select_tools(
            "test", "critical", ["critical_vitals"], top_k=2
        )
        plan = self.planner.create_plan(
            "test", severity_critical(), tools,
            self.selector, "pid", "aid", {}
        )

        for field in ('plan_id', 'steps', 'execution_mode', 'generated_by'):
            assert field in plan, f"Missing field: {field}"

    def test_steps_have_required_fields(self):
        """Test that each step contains all required fields."""
        tools = self.selector.select_tools(
            "test", "critical", ["critical_vitals"], top_k=2
        )
        plan = self.planner.create_plan(
            "test", severity_critical(), tools,
            self.selector, "pid", "aid", {}
        )

        for step in plan['steps']:
            for field in (
                'step_id', 'tool_id', 'inputs',
                'requires_confirmation', 'timeout_seconds'
            ):
                assert field in step


# ════════════════════════════════════════════════════════════
# MCP EXECUTOR TESTS
# ════════════════════════════════════════════════════════════

class TestMCPExecutor:
    def setup_method(self):
        self.executor = MCPExecutor()

    def test_execute_single_sms_step(self):
        """Test executing a single SMS step."""
        plan = {
            "plan_id": "test_plan_001",
            "execution_mode": "sequential",
            "steps": [{
                "step_id": "s1",
                "tool_id": "sms_gateway",
                "priority": 1,
                "inputs": {
                    "recipients": ["+91999"],
                    "message_template": "sms",
                    "vitals_snapshot": {},
                    "deep_link": "lifelink://test"
                },
                "depends_on": [],
                "requires_confirmation": False,
                "rollback_on_failure": False,
                "timeout_seconds": 5
            }],
            "abort_conditions": []
        }

        result = asyncio.get_event_loop().run_until_complete(
            self.executor.execute(plan, {"patient_id": "p1"})
        )

        assert result['status'] == 'success'
        assert result['succeeded'] == 1
        assert result['failed'] == 0

    def test_execute_parallel_qr_and_sms(self):
        """Test executing QR and SMS steps in parallel."""
        plan = {
            "plan_id": "test_plan_002",
            "execution_mode": "parallel",
            "steps": [
                {
                    "step_id": "s_qr",
                    "tool_id": "qr_issuer",
                    "priority": 1,
                    "inputs": {
                        "patient_id": "p1",
                        "alert_id": "a1",
                        "access_scope": ["blood_type"],
                        "auto_renew": True
                    },
                    "depends_on": [],
                    "requires_confirmation": False,
                    "rollback_on_failure": False,
                    "timeout_seconds": 5
                },
                {
                    "step_id": "s_sms",
                    "tool_id": "sms_gateway",
                    "priority": 2,
                    "inputs": {
                        "recipients": [],
                        "message_template": "sms",
                        "vitals_snapshot": {},
                        "deep_link": ""
                    },
                    "depends_on": [],
                    "requires_confirmation": False,
                    "rollback_on_failure": False,
                    "timeout_seconds": 5
                }
            ],
            "abort_conditions": []
        }

        result = asyncio.get_event_loop().run_until_complete(
            self.executor.execute(plan, {})
        )

        assert result['succeeded'] == 2

    def test_abort_condition_stops_execution(self):
        """Test that abort condition stops execution."""
        plan = {
            "plan_id": "test_plan_abort",
            "execution_mode": "sequential",
            "steps": [
                {
                    "step_id": "s1",
                    "tool_id": "sms_gateway",
                    "priority": 1,
                    "inputs": {
                        "recipients": [],
                        "message_template": "sms",
                        "vitals_snapshot": {},
                        "deep_link": ""
                    },
                    "depends_on": [],
                    "requires_confirmation": False,
                    "rollback_on_failure": False,
                    "timeout_seconds": 5
                },
                {
                    "step_id": "s2",
                    "tool_id": "ems_dispatch",
                    "priority": 2,
                    "inputs": {
                        "patient_id": "p1",
                        "gps_coordinates": {},
                        "paramedic_payload": {},
                        "priority": "P1"
                    },
                    "depends_on": ["s1"],
                    "requires_confirmation": True,
                    "rollback_on_failure": False,
                    "timeout_seconds": 5
                }
            ],
            "abort_conditions": ["false_positive"]
        }

        # Abort after first step
        call_count = [0]

        def abort_after_one():
            call_count[0] += 1
            return call_count[0] > 1

        result = asyncio.get_event_loop().run_until_complete(
            self.executor.execute(plan, {}, abort_check=abort_after_one)
        )

        assert result['aborted'] is True
        assert result['succeeded'] == 1  # Only first step succeeded


# ════════════════════════════════════════════════════════════
# AUDIT LOGGER TESTS
# ════════════════════════════════════════════════════════════

class TestAuditLogger:
    def test_chain_integrity_valid(self):
        """Test that unmodified chain passes verification."""
        log = OrchestrationAuditLogger()
        log.record("plan_created", {"plan_id": "p1", "steps": 3})
        log.record("step_started", {"plan_id": "p1", "step_id": "s1"})
        log.record("step_succeeded", {"plan_id": "p1", "step_id": "s1"})

        assert log.verify_chain() is True

    def test_filter_by_plan_id(self):
        """Test filtering logs by plan ID."""
        log = OrchestrationAuditLogger()
        log.record("plan_created", {"plan_id": "plan_A"})
        log.record("plan_created", {"plan_id": "plan_B"})
        log.record("step_done", {"plan_id": "plan_A"})

        entries = log.get_log("plan_A")
        assert len(entries) == 2
        assert all(e['data']['plan_id'] == 'plan_A' for e in entries)

    def test_chain_tamper_detection(self):
        """Test that tampered chain fails verification."""
        log = OrchestrationAuditLogger()
        log.record("event_one", {"plan_id": "p1", "x": 1})
        log.record("event_two", {"plan_id": "p1", "x": 2})

        # Tamper with the log
        log._log[0]['data']['x'] = 999

        assert log.verify_chain() is False


# ════════════════════════════════════════════════════════════
# FULL PIPELINE INTEGRATION TESTS
# ════════════════════════════════════════════════════════════

class TestMCPPipelineIntegration:
    def test_orchestrate_critical_end_to_end(self):
        """Test full orchestration pipeline with critical severity."""
        pipeline = MCPOrchestrationPipeline(
            llm_client=None,           # No LLM — uses rule fallback
            embed_model="dummy-model"  # Forces keyword fallback
        )

        result = asyncio.get_event_loop().run_until_complete(
            pipeline.orchestrate(
                reading=reading(),
                user_profile=user_profile(),
                severity_result=severity_critical(),
                anomaly_result=anomaly_positive(),
                alert_id="alert_integration_001",
                patient_id="test_patient_01",
                max_tools=4
            )
        )

        # Check result structure
        assert 'plan' in result
        assert 'execution' in result
        assert 'selected_tools' in result
        assert 'audit_entries' in result

        # Check execution status
        assert result['execution']['status'] in ('success', 'partial', 'aborted')

        # Check that tools were selected
        assert len(result['selected_tools']) > 0

        # Check audit trail
        assert len(result['audit_entries']) > 0