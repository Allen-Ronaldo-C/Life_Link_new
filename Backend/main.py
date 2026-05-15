"""
LifeLink — FastAPI Application Entry Point
==========================================
Run:  uvicorn main:app --reload
Docs: http://localhost:8000/docs
"""

import os
import uuid
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# Local modules
from auth import (
    router as auth_router,
    get_current_user,
    require_patient,
    require_caregiver,
    require_hospital,
    require_emergency_dispatch,
    require_admin,
    check_resource_ownership,
    TokenPayload
)
from models import (
    AnomalyDetectionEngine,
    MedicalGuardrail,
    HybridSeverityEngine,
    FallDetectionEngine,
    SeverityLevel
)
from pipeline import (
    LLMReasoningEngine,
    HybridRetriever,
    QueryBuilder,
    EscalationEngine,
    EmergencyQRSystem
)
from mcp_orchestrator import MCPOrchestrationPipeline, MCP_TOOL_REGISTRY

# ════════════════════════════════════════════════════════════
# APP SETUP
# ════════════════════════════════════════════════════════════

app = FastAPI(
    title="LifeLink API",
    description="Privacy-aware emergency intelligence platform",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(auth_router)

# ── Global component initialization ─────────────────────────
_anomaly_engine = AnomalyDetectionEngine(
    model_path=os.getenv("ANOMALY_MODEL_PATH") or None
)
_guardrail = MedicalGuardrail()
_severity_engine = HybridSeverityEngine(
    model_path=os.getenv("SEVERITY_MODEL_PATH") or None
)
_fall_engine = FallDetectionEngine(
    model_path=os.getenv("FALL_MODEL_PATH") or None
)
_llm = LLMReasoningEngine(
    provider=os.getenv("LLM_PROVIDER", "anthropic"),
    model=os.getenv("LLM_MODEL", "claude-3-opus-20240229")
)
_escalation = EscalationEngine()
_qr_system = EmergencyQRSystem(
    secret_key=os.getenv("QR_SECRET_KEY", "change_in_production")
)
_query_builder = QueryBuilder()
_mcp_pipeline = MCPOrchestrationPipeline(
    llm_client=_llm.client,
    provider=os.getenv("LLM_PROVIDER", "anthropic"),
    model=os.getenv("LLM_MODEL", "claude-3-opus-20240229"),
    embed_model=os.getenv("MCP_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
)

# In-memory stores (replace with DB in production)
_user_store: dict = {}  # user_id -> profile dict
_alert_store: dict = {}  # alert_id -> alert dict
_reading_history: dict = {}  # user_id -> list of readings

try:
    _retriever = HybridRetriever(
        index_path=os.getenv("KNOWLEDGE_BASE_PATH", "./data/knowledge_base")
    )
    logger.success("Knowledge base loaded")
except Exception as e:
    _retriever = None
    logger.warning(f"Knowledge base not found: {e} — LLM will use cached templates")


# ════════════════════════════════════════════════════════════
# REQUEST / RESPONSE SCHEMAS
# ════════════════════════════════════════════════════════════

class AccelerationVector(BaseModel):
    x: float
    y: float
    z: float

    @property
    def magnitude(self) -> float:
        return (self.x**2 + self.y**2 + self.z**2) ** 0.5


class VitalSubmission(BaseModel):
    user_id: str
    heart_rate: float = Field(..., ge=20, le=300)
    spo2: float = Field(..., ge=50, le=100)
    acceleration: AccelerationVector
    battery_level: float = Field(..., ge=0, le=100)
    signal_quality: float = Field(..., ge=0, le=1)
    motion_state: Optional[str] = "resting"
    device_id: Optional[str] = None


class SymptomQuery(BaseModel):
    user_id: str
    text: str
    context: Optional[dict] = None


class QRValidation(BaseModel):
    token: str


# ════════════════════════════════════════════════════════════
# UTILITY
# ════════════════════════════════════════════════════════════

def _get_or_create_user(user_id: str) -> dict:
    if user_id not in _user_store:
        _user_store[user_id] = {
            "user_id": user_id,
            "age": 45,
            "medical_history": {
                "has_cardiac_condition": False,
                "has_diabetes": False,
                "has_respiratory_condition": False,
                "on_beta_blockers": False,
                "medications": [],
                "allergies": [],
                "blood_type": "Unknown"
            },
            "emergency_contacts": [],
            "assigned_caregivers": [],
            "baseline": {"hr_mean": 72, "hr_std": 10, "spo2_mean": 98, "spo2_std": 1.5}
        }
    return _user_store[user_id]


# ════════════════════════════════════════════════════════════
# ENDPOINTS
# ════════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "2.0.0",
        "timestamp": datetime.utcnow().isoformat(),
        "retriever": _retriever is not None
    }


@app.post("/vitals")
async def submit_vitals(
    sub: VitalSubmission,
    current_user: TokenPayload = Depends(get_current_user)
):
    """Passive mode — receives sensor reading, runs full ML pipeline."""
    if sub.user_id != current_user.sub:
        raise HTTPException(403, "Can only submit your own vitals")

    reading = sub.dict()
    reading['acceleration'] = sub.acceleration.dict()
    user_profile = _get_or_create_user(sub.user_id)

    # Store reading
    _reading_history.setdefault(sub.user_id, []).append(reading)
    history = _reading_history[sub.user_id][-30:]

    # Pipeline
    guardrail_result = _guardrail.evaluate(reading)
    anomaly_result = _anomaly_engine.predict(
        history, user_profile.get('baseline', {}), sub.signal_quality
    )
    severity_result = _severity_engine.assess(
        reading, user_profile, anomaly_result
    )

    alert_id = None
    if (severity_result['severity_level'] in [SeverityLevel.ELEVATED, SeverityLevel.CRITICAL]
            or anomaly_result['anomaly_detected']):
        alert_id = "alert_" + uuid.uuid4().hex[:10]
        paramedic = {}
        if _llm.client:
            try:
                paramedic = _llm.generate_paramedic_payload(
                    reading, user_profile, severity_result
                )
            except Exception:
                pass
        _escalation.create_alert(
            alert_id,
            sub.user_id,
            str(severity_result['severity_level']),
            reading,
            user_profile,
            paramedic
        )
        _alert_store[alert_id] = {"user_id": sub.user_id, "severity": severity_result}
        logger.warning(
            f"Alert created: {alert_id[:14]} | {severity_result['severity_level']}"
        )

    return {
        "status": "ok",
        "severity": severity_result,
        "anomaly": anomaly_result,
        "guardrail": guardrail_result,
        "alert_id": alert_id
    }


@app.post("/symptoms")
async def report_symptoms(
    query: SymptomQuery,
    current_user: TokenPayload = Depends(get_current_user)
):
    """Active mode — user describes symptoms, LLM generates grounded guidance."""
    if query.user_id != current_user.sub:
        raise HTTPException(403, "Can only report your own symptoms")

    user_profile = _get_or_create_user(query.user_id)
    last_vitals = (_reading_history.get(query.user_id, []) or [{}])[-1]
    anomaly_mock = {
        "risk_probability": 0.3,
        "anomaly_detected": False,
        "confidence": 0.8
    }
    severity_result = _severity_engine.assess(
        last_vitals or {"heart_rate": 72, "spo2": 98},
        user_profile,
        anomaly_mock,
        context=query.context or {}
    )

    rag_result = {"chunks": [], "low_confidence_flag": True, "query": query.text}
    if _retriever:
        enriched = _query_builder.build_active(query.text, user_profile)
        rag_result = _retriever.retrieve(enriched)

    guidance = _llm.generate_guidance(rag_result, severity_result, mode="active")
    return {"guidance": guidance, "severity": severity_result}


@app.post("/alert/{alert_id}/ack")
async def acknowledge_alert(
    alert_id: str,
    current_user: TokenPayload = Depends(get_current_user)
):
    alert = _alert_store.get(alert_id)
    if not alert:
        raise HTTPException(404, "Alert not found")
    if alert['user_id'] != current_user.sub:
        raise HTTPException(403, "Not your alert")
    ok = _escalation.acknowledge(alert_id, current_user.role)
    if not ok:
        raise HTTPException(404, "Alert not found in escalation engine")
    return {"acknowledged": True, "alert_id": alert_id}


@app.post("/alert/{alert_id}/fp")
async def mark_false_positive(
    alert_id: str,
    current_user: TokenPayload = Depends(get_current_user)
):
    alert = _alert_store.get(alert_id)
    if not alert:
        raise HTTPException(404, "Alert not found")
    if alert['user_id'] != current_user.sub:
        raise HTTPException(403, "Not your alert")
    _escalation.mark_false_positive(alert_id)
    return {
        "false_positive": True,
        "alert_id": alert_id,
        "note": "Logged for federated learning — model will improve"
    }


@app.get("/alert/{alert_id}/qr")
async def get_emergency_qr(
    alert_id: str,
    current_user: TokenPayload = Depends(get_current_user)
):
    alert = _alert_store.get(alert_id)
    if not alert:
        raise HTTPException(404, "Alert not found")
    if alert['user_id'] != current_user.sub:
        raise HTTPException(403, "Not your alert")
    token_id, _, token_string = _qr_system.generate_token(
        current_user.sub, alert_id, emergency_active=True
    )
    return {
        "token_id": token_id,
        "token_string": token_string,
        "expires_minutes": 15,
        "access_scope": [
            "blood_type", "allergies", "medications",
            "medical_history_flags", "emergency_contacts"
        ]
    }


@app.post("/qr/validate")
async def validate_qr(
    body: QRValidation,
    current_user: TokenPayload = Depends(require_hospital)
):
    result = _qr_system.validate_token(body.token)
    if not result['valid']:
        raise HTTPException(401, detail=result.get('error', 'Invalid token'))
    user_id = result['user_id']
    profile = _get_or_create_user(user_id)
    snapshot = _qr_system.get_medical_snapshot(
        user_id, profile, result['access_scope']
    )
    last_vitals = (_reading_history.get(user_id, []) or [{}])[-1]
    return {
        "access_granted": True,
        "token_id": result['token_id'],
        "medical_snapshot": snapshot,
        "current_vitals": last_vitals,
        "audit": "Scan logged — append-only hash-chained record"
    }


@app.get("/profile/{user_id}")
async def get_profile(
    user_id: str,
    current_user: TokenPayload = Depends(get_current_user)
):
    await check_resource_ownership(current_user, user_id)
    profile = _user_store.get(user_id)
    if not profile:
        raise HTTPException(404, "User not found")
    return profile


# ── Caregiver endpoints ──────────────────────────────────────

@app.get("/caregiver/patients")
async def get_patients(current_user: TokenPayload = Depends(require_caregiver)):
    assigned = [
        {
            "user_id": uid,
            "name": p.get('name'),
            "last_reading": (_reading_history.get(uid) or [{}])[-1]
        }
        for uid, p in _user_store.items()
        if current_user.sub in p.get('assigned_caregivers', [])
    ]
    return {"assigned_patients": assigned}


@app.get("/caregiver/patient/{patient_id}/vitals")
async def view_patient_vitals(
    patient_id: str,
    current_user: TokenPayload = Depends(require_caregiver)
):
    patient = _user_store.get(patient_id)
    if not patient:
        raise HTTPException(404, "Patient not found")
    if current_user.sub not in patient.get('assigned_caregivers', []):
        raise HTTPException(403, "Not assigned to this patient")
    readings = _reading_history.get(patient_id, [])
    return {"patient_id": patient_id, "vitals": readings[-10:]}


# ── Dispatch endpoints ──────────────────────────────────────

@app.get("/dispatch/critical")
async def critical_alerts(current_user: TokenPayload = Depends(require_emergency_dispatch)):
    critical = [
        {"alert_id": aid, **info}
        for aid, info in _alert_store.items()
        if str(info.get('severity', {}).get('severity_level', '')) == 'critical'
    ]
    return {"critical_alerts": critical}


# ── MCP Orchestration endpoints ─────────────────────────────────

class OrchestrateRequest(BaseModel):
    alert_id: str
    user_id: str
    max_tools: Optional[int] = 4


@app.post("/orchestrate")
async def orchestrate_emergency(
    req: OrchestrateRequest,
    current_user: TokenPayload = Depends(get_current_user)
):
    """
    RAG-driven MCP orchestration for an active emergency.
    """
    alert = _alert_store.get(req.alert_id)
    if not alert:
        raise HTTPException(404, "Alert not found")
    if (alert["user_id"] != current_user.sub and
            current_user.role not in ("caregiver", "hospital", "admin")):
        raise HTTPException(403, "Not authorized for this alert")

    user_profile = _get_or_create_user(req.user_id)
    last_reading = (
        _reading_history.get(req.user_id, []) or
        [{
            "heart_rate": 72,
            "spo2": 98,
            "acceleration": {"x": 0, "y": 0, "z": 9.81},
            "signal_quality": 1.0,
            "motion_state": "resting"
        }]
    )[-1]
    severity = alert.get("severity", {})
    anomaly_mock = {
        "risk_probability": 0.8,
        "anomaly_detected": True,
        "confidence": 0.9
    }

    try:
        result = await _mcp_pipeline.orchestrate(
            reading=last_reading,
            user_profile=user_profile,
            severity_result=severity,
            anomaly_result=anomaly_mock,
            alert_id=req.alert_id,
            patient_id=req.user_id,
            max_tools=req.max_tools or 4
        )
        return result
    except Exception as e:
        logger.error(f"Orchestration failed: {e}")
        raise HTTPException(500, f"Orchestration error: {str(e)}")


@app.get("/mcp/tools")
async def list_mcp_tools(current_user: TokenPayload = Depends(get_current_user)):
    """List all registered MCP tools and their schemas."""
    return {
        "tool_count": len(MCP_TOOL_REGISTRY),
        "tools": [
            {
                "tool_id": t["tool_id"],
                "name": t["name"],
                "trigger_conditions": t["trigger_conditions"],
                "rollback_supported": t["rollback_supported"],
                "priority_weight": t["priority_weight"]
            }
            for t in MCP_TOOL_REGISTRY
        ]
    }


@app.get("/mcp/audit/{plan_id}")
async def get_mcp_audit_log(
    plan_id: str,
    current_user: TokenPayload = Depends(require_admin)
):
    """Retrieve hash-chained audit log for an orchestration plan. Admin only."""
    entries = _mcp_pipeline.audit.get_log(plan_id)
    verified = _mcp_pipeline.audit.verify_chain()
    return {
        "plan_id": plan_id,
        "entries": entries,
        "chain_integrity": "verified" if verified else "COMPROMISED"
    }


# ── Admin endpoints ────────────────────────────────────────

@app.get("/admin/users")
async def list_users(current_user: TokenPayload = Depends(require_admin)):
    return {"users": list(_user_store.keys()), "count": len(_user_store)}