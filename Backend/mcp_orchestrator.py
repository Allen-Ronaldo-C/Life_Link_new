"""
LifeLink — MCP Orchestration Pipeline
=====================================
RAG-driven tool selection, planning, execution, and audit logging.
"""

import json
import os
import uuid
import asyncio
import hashlib
from datetime import datetime
from typing import Optional, List, Dict, Any, Callable
from loguru import logger

import numpy as np

# Optional: reuse sentence-transformers for tool embedding
try:
    from sentence_transformers import SentenceTransformer
    ST_OK = True
except ImportError:
    ST_OK = False


# ════════════════════════════════════════════════════════════
# MCP TOOL REGISTRY
# ════════════════════════════════════════════════════════════

MCP_TOOL_REGISTRY: List[Dict] = [
    {
        "tool_id": "ems_dispatch",
        "name": "Emergency Medical Services Dispatch",
        "description": (
            "Dispatch emergency ambulance to patient GPS location. "
            "Use when: confirmed fall with no recovery, SpO2 critically low (<88%), "
            "heart rate critically high (>160 BPM) or critically low (<40 BPM), "
            "patient unconscious or unresponsive, no caregiver nearby, remote location."
        ),
        "trigger_conditions": [
            "critical_vitals", "confirmed_fall", "unconscious", "no_ack_tier3"
        ],
        "input_schema": {
            "patient_id": "str",
            "gps_coordinates": "dict[lat, lng, accuracy_m]",
            "paramedic_payload": "dict",
            "priority": "str — P1|P2|P3"
        },
        "output_schema": {
            "dispatch_id": "str",
            "eta_minutes": "int",
            "unit_id": "str",
            "acknowledged": "bool"
        },
        "side_effects": ["triggers_911_response"],
        "rollback_supported": False,
        "requires_confirmation": True,
        "priority_weight": 1.0
    },
    {
        "tool_id": "hospital_dashboard",
        "name": "Hospital Real-Time Alert Dashboard",
        "description": (
            "Push critical patient alert to registered hospital emergency dashboard. "
            "Use when: EMS dispatched, patient en route to hospital, "
            "hospital staff need advance warning to prepare intervention."
        ),
        "trigger_conditions": ["critical_vitals", "ems_dispatched", "hospital_registered"],
        "input_schema": {
            "hospital_id": "str",
            "patient_summary": "dict",
            "alert_level": "str — RED|AMBER|GREEN",
            "qr_token": "str"
        },
        "output_schema": {
            "dashboard_alert_id": "str",
            "acknowledged_by": "str",
            "bed_assigned": "bool"
        },
        "side_effects": ["hospital_staff_notified"],
        "rollback_supported": True,
        "requires_confirmation": False,
        "priority_weight": 0.9
    },
    {
        "tool_id": "ehr_lookup",
        "name": "Electronic Health Record Lookup",
        "description": (
            "Read patient EHR data: medication interactions, allergy cross-checks, "
            "recent lab results relevant to current emergency."
        ),
        "trigger_conditions": ["known_conditions", "medication_interaction_risk", "active_qr_token"],
        "input_schema": {
            "patient_id": "str",
            "qr_token": "str",
            "fields_requested": "list[str]"
        },
        "output_schema": {
            "medications": "list",
            "allergies": "list",
            "recent_labs": "dict",
            "contraindications": "list"
        },
        "side_effects": ["ehr_access_logged"],
        "rollback_supported": False,
        "requires_confirmation": False,
        "priority_weight": 0.7
    },
    {
        "tool_id": "sms_gateway",
        "name": "SMS / Push Notification Gateway",
        "description": (
            "Send SMS alert or push notification to caregivers and emergency contacts. "
            "Use when: escalation tier 1 or 2, caregiver not yet notified."
        ),
        "trigger_conditions": ["caregiver_assigned", "elevated_severity", "tier1_escalation"],
        "input_schema": {
            "recipients": "list[phone_or_user_id]",
            "message_template": "str — sms|push|both",
            "vitals_snapshot": "dict",
            "deep_link": "str"
        },
        "output_schema": {
            "sent_to": "list",
            "delivery_status": "dict",
            "failed": "list"
        },
        "side_effects": ["sms_sent", "push_delivered"],
        "rollback_supported": False,
        "requires_confirmation": False,
        "priority_weight": 0.8
    },
    {
        "tool_id": "fl_coordinator",
        "name": "Federated Learning Round Coordinator",
        "description": (
            "Trigger local FL training round on this device using false positive or "
            "confirmed true positive feedback."
        ),
        "trigger_conditions": ["false_positive_flagged", "alert_resolved_early", "fl_round_due"],
        "input_schema": {
            "patient_id": "str",
            "alert_id": "str",
            "label": "str — true_positive|false_positive",
            "reading_window": "list[dict]"
        },
        "output_schema": {
            "fl_round_id": "str",
            "weight_delta_transmitted": "bool",
            "dp_epsilon_used": "float"
        },
        "side_effects": ["local_model_updated", "weight_delta_sent_to_server"],
        "rollback_supported": False,
        "requires_confirmation": False,
        "priority_weight": 0.3
    },
    {
        "tool_id": "qr_issuer",
        "name": "Emergency QR Token Issuer",
        "description": (
            "Generate AES-256 encrypted QR access token scoped to emergency medical fields. "
            "Use when: EMS dispatched, hospital dashboard alerted, patient unconscious."
        ),
        "trigger_conditions": ["ems_dispatched", "hospital_alerted", "patient_unconscious"],
        "input_schema": {
            "patient_id": "str",
            "alert_id": "str",
            "access_scope": "list[str]",
            "auto_renew": "bool"
        },
        "output_schema": {
            "token_id": "str",
            "token_string": "str",
            "qr_image_base64": "str",
            "expires_at": "str"
        },
        "side_effects": ["qr_token_active"],
        "rollback_supported": True,
        "requires_confirmation": False,
        "priority_weight": 0.85
    },
    {
        "tool_id": "checkin_ping",
        "name": "Soft Caregiver Check-In Ping",
        "description": (
            "Send a gentle non-intrusive check-in ping to patient device from caregiver. "
            "Use when: vitals elevated but not critical, caregiver wants to confirm consciousness."
        ),
        "trigger_conditions": ["elevated_not_critical", "caregiver_online", "recent_activity"],
        "input_schema": {
            "patient_id": "str",
            "caregiver_name": "str",
            "message": "str"
        },
        "output_schema": {
            "delivered": "bool",
            "patient_responded": "bool",
            "response_time_s": "int"
        },
        "side_effects": ["device_vibration"],
        "rollback_supported": False,
        "requires_confirmation": False,
        "priority_weight": 0.5
    }
]


# ════════════════════════════════════════════════════════════
# RAG TOOL SELECTOR
# ════════════════════════════════════════════════════════════

class RAGToolSelector:
    """
    Retrieves the most contextually relevant MCP tools for a given emergency.
    """

    def __init__(self, embed_model: str = "BAAI/bge-small-en-v1.5"):
        self.tools = MCP_TOOL_REGISTRY
        self.embedder = None
        self._tool_embs = None

        if ST_OK:
            try:
                self.embedder = SentenceTransformer(embed_model)
                self._tool_embs = self._embed_tools()
                logger.info(f"RAGToolSelector: embedding mode ({embed_model})")
            except Exception as e:
                logger.warning(
                    f"RAGToolSelector embedding failed: {e} — keyword fallback"
                )
        else:
            logger.info(
                "RAGToolSelector: keyword fallback mode "
                "(sentence-transformers not installed)"
            )

    def _embed_tools(self) -> np.ndarray:
        """Embed tool descriptions + trigger conditions for retrieval."""
        docs = [
            f"{t['description']} Triggers: {', '.join(t['trigger_conditions'])}"
            for t in self.tools
        ]
        return self.embedder.encode(docs, normalize_embeddings=True)

    def select_tools(
        self,
        emergency_context: str,
        severity_level: str,
        active_conditions: List[str],
        top_k: int = 4
    ) -> List[Dict]:
        """Select the top-k most relevant tools for this emergency."""
        if self.embedder is not None and self._tool_embs is not None:
            return self._embed_select(emergency_context, active_conditions, top_k)
        else:
            return self._keyword_select(active_conditions, severity_level, top_k)

    def _embed_select(
        self,
        context: str,
        active_conditions: List[str],
        top_k: int
    ) -> List[Dict]:
        """Cosine similarity retrieval."""
        enriched = "{} Active conditions: {}.".format(
            context,
            ", ".join(active_conditions) if active_conditions else "none"
        )
        query_emb = self.embedder.encode([enriched], normalize_embeddings=True)

        scores = (self._tool_embs @ query_emb.T).squeeze()
        priority = np.array([t['priority_weight'] for t in self.tools])
        adjusted = scores * 0.85 + priority * 0.15

        ranked_idx = np.argsort(adjusted)[::-1][:top_k]
        results = []
        for i in ranked_idx:
            tool = dict(self.tools[i])
            tool['relevance_score'] = float(adjusted[i])
            tool['semantic_score'] = float(scores[i])
            results.append(tool)

        logger.info(
            f"RAGToolSelector: selected {len(results)} tools via embedding"
        )
        for t in results:
            logger.debug(
                f"  {t['tool_id']} — relevance={t['relevance_score']:.3f}"
            )
        return results

    def _keyword_select(
        self,
        active_conditions: List[str],
        severity: str,
        top_k: int
    ) -> List[Dict]:
        """Keyword matching fallback."""
        scored = []
        cond_set = set(active_conditions)

        for tool in self.tools:
            trigger_set = set(tool['trigger_conditions'])
            overlap = len(cond_set & trigger_set)
            sev_boost = tool['priority_weight'] if severity == "critical" else 0
            score = overlap + sev_boost

            if score > 0 or severity == "critical":
                t = dict(tool)
                t['relevance_score'] = float(score + tool['priority_weight'] * 0.1)
                scored.append(t)

        scored.sort(key=lambda x: x['relevance_score'], reverse=True)
        logger.info(
            f"RAGToolSelector: selected {min(top_k, len(scored))} tools via keyword"
        )
        return scored[:top_k]

    def get_tool_context_for_llm(self, selected_tools: List[Dict]) -> str:
        """Format selected tool schemas as context for the LLM planner."""
        lines = ["AVAILABLE MCP TOOLS (selected by RAG relevance):"]
        for i, tool in enumerate(selected_tools, 1):
            lines.extend([
                "",
                f"Tool {i}: {tool['name']} [id={tool['tool_id']}]",
                f"  Description: {tool['description']}",
                f"  Triggers: {', '.join(tool['trigger_conditions'])}",
                f"  Input:  {json.dumps(tool['input_schema'])}",
                f"  Output: {json.dumps(tool['output_schema'])}",
                f"  Rollback supported: {tool['rollback_supported']}",
                f"  Requires confirmation: {tool['requires_confirmation']}",
                f"  Relevance score: {tool.get('relevance_score', 0):.3f}"
            ])
        return "\n".join(lines)


# ════════════════════════════════════════════════════════════
# MCP PLANNER
# ════════════════════════════════════════════════════════════

MCP_PLANNER_SYSTEM_PROMPT = """You are LifeLink's MCP orchestration planner.

Given a medical emergency context and a set of available MCP tools (pre-selected by RAG),
output a structured JSON execution plan.

RULES:
1. Only use tools from the PROVIDED list — do not invent tool_ids
2. Consider side effects — only trigger EMS if severity is genuinely critical
3. Set execution_mode to "parallel" only for tools with no data dependencies between them
4. Set requires_confirmation=true for irreversible actions (EMS dispatch)
5. Include rollback_plan for each step where rollback_supported=true
6. Order steps by urgency (highest priority first in sequential mode)

OUTPUT SCHEMA (valid JSON only, no preamble):
{
  "plan_id": "string",
  "reasoning": "1-2 sentence explanation of why these tools were chosen",
  "execution_mode": "sequential | parallel | mixed",
  "steps": [
    {
      "step_id": "string",
      "tool_id": "string",
      "priority": 1,
      "inputs": {"param": "value"},
      "depends_on": [],
      "requires_confirmation": true,
      "rollback_on_failure": true,
      "timeout_seconds": 10
    }
  ],
  "abort_conditions": ["condition that cancels remaining steps"],
  "estimated_total_seconds": 30
}"""


class MCPPlanner:
    """Uses LLM to convert RAG-retrieved tool context into execution plan."""

    def __init__(
        self,
        llm_client=None,
        provider: str = "anthropic",
        model: str = "claude-3-opus-20240229"
    ):
        self.client = llm_client
        self.provider = provider
        self.model = model

    def create_plan(
        self,
        emergency_context: str,
        severity_result: dict,
        selected_tools: List[Dict],
        tool_selector: RAGToolSelector,
        patient_id: str,
        alert_id: str,
        available_data: dict
    ) -> dict:
        """Ask LLM to create an execution plan given the emergency + tool context."""
        tool_context = tool_selector.get_tool_context_for_llm(selected_tools)

        user_message = (
            "EMERGENCY SITUATION:\n{context}\n\n"
            "Severity Level: {level} ({score}/100)\n"
            "Rule Trigger: {rule}\n"
            "Recommended Action: {action}\n"
            "Contextual Modifiers: {mods}\n\n"
            "Patient ID: {patient_id}\n"
            "Alert ID:   {alert_id}\n\n"
            "Available Data Keys: {data_keys}\n\n"
            "{tool_context}\n\n"
            "Create the optimal MCP execution plan for this emergency.\n"
            "Prioritize patient safety. Be conservative with irreversible actions."
        ).format(
            context=emergency_context,
            level=severity_result.get('severity_level', 'unknown'),
            score=severity_result.get('severity_score', 0),
            rule=severity_result.get('rule_trigger_reason', 'ML detection'),
            action=severity_result.get('action', 'monitor'),
            mods=", ".join(severity_result.get('modifiers', [])) or "none",
            patient_id=patient_id,
            alert_id=alert_id,
            data_keys=list(available_data.keys()),
            tool_context=tool_context
        )

        if self.client:
            try:
                raw = self._call_llm(user_message)
                clean = raw.strip().replace("```json", "").replace("```", "").strip()
                plan = json.loads(clean)
                plan['plan_id'] = plan.get('plan_id', 'plan_' + uuid.uuid4().hex[:8])
                plan['generated_by'] = 'llm'
                logger.info(
                    f"MCP plan created by LLM: {len(plan.get('steps', []))} steps"
                )
                return plan
            except Exception as e:
                logger.error(
                    f"LLM plan generation failed: {e} — using rule-based fallback"
                )

        return self._fallback_plan(severity_result, selected_tools, patient_id, alert_id)

    def _call_llm(self, user_message: str) -> str:
        if not self.client:
            raise ValueError("LLM client not available")

        if self.provider == "anthropic":
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                system=MCP_PLANNER_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message}]
            )
            return response.content[0].text
        elif self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": MCP_PLANNER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message}
                ],
                response_format={"type": "json_object"}
            )
            return response.choices[0].message.content
        raise ValueError(f"Unknown provider: {self.provider}")

    def _fallback_plan(
        self,
        severity: dict,
        tools: List[Dict],
        patient_id: str,
        alert_id: str
    ) -> dict:
        """Conservative rule-based plan when LLM unavailable."""
        level = str(severity.get('severity_level', 'low')).lower()
        steps = []

        if level in ('elevated', 'critical'):
            steps.append({
                "step_id": "step_qr",
                "tool_id": "qr_issuer",
                "priority": 1,
                "inputs": {
                    "patient_id": patient_id,
                    "alert_id": alert_id,
                    "access_scope": [
                        "blood_type", "allergies", "medications",
                        "medical_history_flags", "emergency_contacts"
                    ],
                    "auto_renew": True
                },
                "depends_on": [],
                "requires_confirmation": False,
                "rollback_on_failure": False,
                "timeout_seconds": 5
            })

            steps.append({
                "step_id": "step_sms",
                "tool_id": "sms_gateway",
                "priority": 2,
                "inputs": {
                    "recipients": ["caregiver"],
                    "message_template": "sms",
                    "vitals_snapshot": {},
                    "deep_link": f"lifelink://alert/{alert_id}"
                },
                "depends_on": [],
                "requires_confirmation": False,
                "rollback_on_failure": False,
                "timeout_seconds": 10
            })

        if level == 'critical':
            steps.append({
                "step_id": "step_ems",
                "tool_id": "ems_dispatch",
                "priority": 0,
                "inputs": {
                    "patient_id": patient_id,
                    "gps_coordinates": {},
                    "paramedic_payload": {},
                    "priority": "P1"
                },
                "depends_on": [],
                "requires_confirmation": True,
                "rollback_on_failure": False,
                "timeout_seconds": 15
            })
            steps.append({
                "step_id": "step_hospital",
                "tool_id": "hospital_dashboard",
                "priority": 1,
                "inputs": {
                    "hospital_id": "",
                    "patient_summary": {},
                    "alert_level": "RED",
                    "qr_token": ""
                },
                "depends_on": ["step_qr"],
                "requires_confirmation": False,
                "rollback_on_failure": True,
                "timeout_seconds": 10
            })

        steps.sort(key=lambda s: s['priority'])
        return {
            "plan_id": "fallback_" + uuid.uuid4().hex[:8],
            "reasoning": f"Rule-based fallback plan for {level} severity",
            "execution_mode": "sequential",
            "steps": steps,
            "abort_conditions": ["patient_acknowledged_false_positive"],
            "estimated_total_seconds": sum(s['timeout_seconds'] for s in steps),
            "generated_by": "rule_fallback"
        }


# ════════════════════════════════════════════════════════════
# MCP EXECUTOR
# ════════════════════════════════════════════════════════════

class MCPExecutor:
    """
    Executes an MCP plan with:
    - Sequential or parallel step execution
    - Per-step timeout
    - Rollback on failure (where supported)
    - Abort condition checking between steps
    """

    def __init__(self):
        self._handlers: Dict[str, Callable] = {
            "ems_dispatch": self._handle_ems,
            "hospital_dashboard": self._handle_hospital,
            "ehr_lookup": self._handle_ehr,
            "sms_gateway": self._handle_sms,
            "fl_coordinator": self._handle_fl,
            "qr_issuer": self._handle_qr,
            "checkin_ping": self._handle_checkin
        }
        self._rollback_registry: Dict[str, Callable] = {
            "hospital_dashboard": self._rollback_hospital,
            "qr_issuer": self._rollback_qr
        }

    async def execute(
        self,
        plan: dict,
        context_data: dict,
        abort_check: Optional[Callable] = None
    ) -> dict:
        """Execute the plan. Returns full execution report."""
        plan_id = plan['plan_id']
        exec_id = 'exec_' + uuid.uuid4().hex[:8]
        started_at = datetime.utcnow()
        steps = plan.get('steps', [])
        mode = plan.get('execution_mode', 'sequential')
        results = {}
        failed = []
        aborted = False

        logger.info(
            f"MCPExecutor starting: {plan_id} | {len(steps)} steps | mode={mode}"
        )

        if mode == 'parallel':
            results, failed = await self._execute_parallel(
                steps, context_data, abort_check
            )
        else:
            results, failed, aborted = await self._execute_sequential(
                steps, context_data, plan.get('abort_conditions', []), abort_check
            )

        duration_ms = int((datetime.utcnow() - started_at).total_seconds() * 1000)

        report = {
            "exec_id": exec_id,
            "plan_id": plan_id,
            "started_at": started_at.isoformat(),
            "duration_ms": duration_ms,
            "mode": mode,
            "total_steps": len(steps),
            "succeeded": len(results),
            "failed": len(failed),
            "aborted": aborted,
            "step_results": results,
            "step_failures": failed,
            "status": "aborted" if aborted else (
                "partial" if failed else "success"
            )
        }

        logger.info(
            f"MCPExecutor complete: {exec_id} | status={report['status']} | {duration_ms}ms"
        )
        return report

    async def _execute_sequential(
        self,
        steps: List[dict],
        ctx: dict,
        abort_conditions: List[str],
        abort_check: Optional[Callable]
    ):
        results, failed = {}, []
        aborted = False

        for step in sorted(steps, key=lambda s: s.get('priority', 99)):
            if abort_check and abort_check():
                logger.info(
                    f"MCPExecutor: abort condition met at step {step['step_id']}"
                )
                aborted = True
                break

            deps = step.get('depends_on', [])
            if any(d not in results for d in deps):
                logger.warning(
                    f"Step {step['step_id']} skipped — dependency not met: "
                    f"{[d for d in deps if d not in results]}"
                )
                continue

            result = await self._run_step(step, ctx, results)

            if result.get('success'):
                results[step['step_id']] = result
            else:
                failed.append({'step_id': step['step_id'], 'error': result.get('error')})
                if step.get('rollback_on_failure'):
                    await self._rollback_step(step, ctx)
                logger.error(
                    f"Step {step['step_id']} failed: {result.get('error')}"
                )

        return results, failed, aborted

    async def _execute_parallel(
        self,
        steps: List[dict],
        ctx: dict,
        abort_check
    ):
        no_deps = [s for s in steps if not s.get('depends_on')]
        tasks = [self._run_step(s, ctx, {}) for s in no_deps]
        raw = await asyncio.gather(*tasks, return_exceptions=True)

        results, failed = {}, []
        for step, r in zip(no_deps, raw):
            if isinstance(r, Exception):
                failed.append({'step_id': step['step_id'], 'error': str(r)})
            elif r.get('success'):
                results[step['step_id']] = r
            else:
                failed.append({'step_id': step['step_id'], 'error': r.get('error')})

        remaining = [s for s in steps if s.get('depends_on')]
        if remaining:
            r2, f2, _ = await self._execute_sequential(remaining, ctx, [], abort_check)
            results.update(r2)
            failed.extend(f2)

        return results, failed

    async def _run_step(self, step: dict, ctx: dict, prior_results: dict) -> dict:
        tool_id = step['tool_id']
        handler = self._handlers.get(tool_id)
        timeout = step.get('timeout_seconds', 10)

        if not handler:
            return {
                "success": False,
                "error": f"No handler for tool_id: {tool_id}"
            }

        inputs = dict(step.get('inputs', {}))
        inputs.update({k: v for k, v in ctx.items() if k not in inputs})

        try:
            result = await asyncio.wait_for(
                handler(inputs, prior_results),
                timeout=timeout
            )
            result['tool_id'] = tool_id
            result['step_id'] = step['step_id']
            result['timestamp'] = datetime.utcnow().isoformat()
            logger.info(f"Step {step['step_id']} ({tool_id}) succeeded")
            return result
        except asyncio.TimeoutError:
            return {
                "success": False,
                "tool_id": tool_id,
                "step_id": step['step_id'],
                "error": f"Timeout after {timeout}s"
            }
        except Exception as e:
            return {
                "success": False,
                "tool_id": tool_id,
                "step_id": step['step_id'],
                "error": str(e)
            }

    async def _rollback_step(self, step: dict, ctx: dict):
        tool_id = step['tool_id']
        rollback = self._rollback_registry.get(tool_id)
        if rollback:
            logger.info(f"Rolling back step {step['step_id']}")
            try:
                await rollback(step.get('inputs', {}), ctx)
            except Exception as e:
                logger.error(f"Rollback failed for {tool_id}: {e}")

    # Tool Handlers (stubs — replace with real MCP server calls)

    async def _handle_ems(self, inputs: dict, prior: dict) -> dict:
        logger.critical(
            f"EMS DISPATCH triggered for patient {inputs.get('patient_id', '?')[:8]}"
        )
        await asyncio.sleep(0.1)
        return {
            "success": True,
            "dispatch_id": "ems_" + uuid.uuid4().hex[:6],
            "eta_minutes": 7,
            "unit_id": "AMB-14",
            "acknowledged": True,
            "note": "[STUB] Real implementation: POST /v1/dispatch to EMS API"
        }

    async def _handle_hospital(self, inputs: dict, prior: dict) -> dict:
        logger.warning(
            f"Hospital dashboard alerted: {inputs.get('hospital_id', 'unknown')}"
        )
        await asyncio.sleep(0.05)
        return {
            "success": True,
            "dashboard_alert_id": "hosp_" + uuid.uuid4().hex[:6],
            "acknowledged_by": "ER_NURSE_STATION",
            "bed_assigned": False,
            "note": "[STUB] Real implementation: WebSocket to hospital dashboard"
        }

    async def _handle_ehr(self, inputs: dict, prior: dict) -> dict:
        await asyncio.sleep(0.1)
        return {
            "success": True,
            "medications": inputs.get('medications', []),
            "allergies": inputs.get('allergies', []),
            "recent_labs": {},
            "contraindications": [],
            "note": "[STUB] Real implementation: FHIR R4 GET /Patient/{id}"
        }

    async def _handle_sms(self, inputs: dict, prior: dict) -> dict:
        recipients = inputs.get('recipients', [])
        logger.info(f"SMS sent to {len(recipients)} recipients")
        await asyncio.sleep(0.05)
        return {
            "success": True,
            "sent_to": recipients,
            "delivery_status": {r: "delivered" for r in recipients},
            "failed": [],
            "note": "[STUB] Real implementation: Twilio Messages API"
        }

    async def _handle_fl(self, inputs: dict, prior: dict) -> dict:
        await asyncio.sleep(0.02)
        return {
            "success": True,
            "fl_round_id": "fl_" + uuid.uuid4().hex[:6],
            "weight_delta_transmitted": True,
            "dp_epsilon_used": float(os.getenv("DP_EPSILON", "1.0")),
            "note": "[STUB] Real implementation: LocalTrainer.train() + FedAvg"
        }

    async def _handle_qr(self, inputs: dict, prior: dict) -> dict:
        await asyncio.sleep(0.02)
        return {
            "success": True,
            "token_id": "qr_" + uuid.uuid4().hex[:8],
            "token_string": "STUB_TOKEN_" + uuid.uuid4().hex[:12],
            "qr_image_base64": "",
            "expires_at": datetime.utcnow().replace(microsecond=0).isoformat(),
            "note": "[STUB] Real implementation: EmergencyQRSystem.generate_token()"
        }

    async def _handle_checkin(self, inputs: dict, prior: dict) -> dict:
        await asyncio.sleep(0.02)
        return {
            "success": True,
            "delivered": True,
            "patient_responded": False,
            "response_time_s": None,
            "note": "[STUB] Real implementation: WebSocket push to patient device"
        }

    # Rollback handlers

    async def _rollback_hospital(self, inputs: dict, ctx: dict):
        logger.info("Rolling back hospital dashboard alert")

    async def _rollback_qr(self, inputs: dict, ctx: dict):
        logger.info("Rolling back QR token (marking revoked)")


# ════════════════════════════════════════════════════════════
# AUDIT LOGGER
# ════════════════════════════════════════════════════════════

class OrchestrationAuditLogger:
    """Immutable append-only log with hash chaining."""

    def __init__(self):
        self._log: List[dict] = []

    def record(self, event_type: str, data: dict):
        prev_hash = self._log[-1]['hash'] if self._log else "genesis"
        entry = {
            "seq": len(self._log),
            "timestamp": datetime.utcnow().isoformat(),
            "event_type": event_type,
            "data": data,
            "prev_hash": prev_hash
        }
        blob = json.dumps(
            {k: v for k, v in entry.items() if k != 'hash'},
            sort_keys=True,
            default=str
        )
        entry['hash'] = hashlib.sha256(blob.encode()).hexdigest()[:32]
        self._log.append(entry)
        logger.debug(
            f"AuditLog[{entry['seq']}] {event_type}: {str(data)[:80]}"
        )

    def get_log(self, plan_id: Optional[str] = None) -> List[dict]:
        if plan_id:
            return [e for e in self._log if e['data'].get('plan_id') == plan_id]
        return list(self._log)

    def verify_chain(self) -> bool:
        """Returns True if no entries have been tampered with."""
        for i, entry in enumerate(self._log):
            prev = self._log[i-1]['hash'] if i > 0 else "genesis"
            if entry['prev_hash'] != prev:
                logger.error(f"Chain break at entry {i}!")
                return False
            blob = json.dumps(
                {k: v for k, v in entry.items() if k != 'hash'},
                sort_keys=True,
                default=str
            )
            expected = hashlib.sha256(blob.encode()).hexdigest()[:32]
            if entry['hash'] != expected:
                logger.error(f"Hash mismatch at entry {i}!")
                return False
        return True


# ════════════════════════════════════════════════════════════
# MCP ORCHESTRATION PIPELINE
# ════════════════════════════════════════════════════════════

class MCPOrchestrationPipeline:
    """Single entry point for RAG-driven MCP orchestration."""

    def __init__(
        self,
        llm_client=None,
        provider: str = "anthropic",
        model: str = "claude-3-opus-20240229",
        embed_model: str = "BAAI/bge-small-en-v1.5"
    ):
        self.tool_selector = RAGToolSelector(embed_model=embed_model)
        self.planner = MCPPlanner(
            llm_client=llm_client,
            provider=provider,
            model=model
        )
        self.executor = MCPExecutor()
        self.audit = OrchestrationAuditLogger()

    async def orchestrate(
        self,
        reading: dict,
        user_profile: dict,
        severity_result: dict,
        anomaly_result: dict,
        alert_id: str,
        patient_id: str,
        max_tools: int = 4
    ) -> dict:
        """Full orchestration pipeline for an active emergency."""
        context = self._build_context(
            reading, user_profile, severity_result, anomaly_result
        )
        self.audit.record("orchestration_started", {
            "alert_id": alert_id,
            "patient_id": patient_id[:8],
            "severity": str(severity_result.get('severity_level')),
            "context_preview": context[:120]
        })

        conditions = self._derive_conditions(
            severity_result, anomaly_result, user_profile
        )
        logger.info(f"Active conditions: {conditions}")

        severity_str = str(severity_result.get('severity_level', 'low')).lower()
        selected_tools = self.tool_selector.select_tools(
            context, severity_str, conditions, top_k=max_tools
        )
        self.audit.record("tools_selected", {
            "alert_id": alert_id,
            "tool_ids": [t['tool_id'] for t in selected_tools],
            "top_scores": [
                round(t.get('relevance_score', 0), 3) for t in selected_tools
            ]
        })

        available_data = {
            "vitals": reading,
            "profile_keys": list(user_profile.keys()),
            "severity": severity_result,
            "anomaly": anomaly_result
        }
        plan = self.planner.create_plan(
            emergency_context=context,
            severity_result=severity_result,
            selected_tools=selected_tools,
            tool_selector=self.tool_selector,
            patient_id=patient_id,
            alert_id=alert_id,
            available_data=available_data
        )
        self.audit.record("plan_created", {
            "alert_id": alert_id,
            "plan_id": plan['plan_id'],
            "steps": len(plan.get('steps', [])),
            "mode": plan.get('execution_mode'),
            "by": plan.get('generated_by')
        })

        context_data = {
            "patient_id": patient_id,
            "alert_id": alert_id,
            "vitals": reading,
            "profile": user_profile
        }
        exec_report = await self.executor.execute(plan, context_data)
        self.audit.record("execution_complete", {
            "alert_id": alert_id,
            "plan_id": plan['plan_id'],
            "exec_id": exec_report['exec_id'],
            "status": exec_report['status'],
            "duration_ms": exec_report['duration_ms']
        })

        return {
            "alert_id": alert_id,
            "plan": plan,
            "execution": exec_report,
            "selected_tools": [
                {
                    "tool_id": t['tool_id'],
                    "relevance": round(t.get('relevance_score', 0), 3)
                }
                for t in selected_tools
            ],
            "audit_entries": self.audit.get_log(plan['plan_id']),
            "context": context
        }

    def _build_context(
        self,
        reading: dict,
        profile: dict,
        severity: dict,
        anomaly: dict
    ) -> str:
        med = profile.get('medical_history', {})
        conds = []
        if med.get('has_cardiac_condition'):
            conds.append("cardiac history")
        if med.get('has_diabetes'):
            conds.append("diabetes")
        if med.get('has_respiratory_condition'):
            conds.append("respiratory condition")
        if med.get('on_beta_blockers'):
            conds.append("on beta blockers")

        return (
            f"Patient age {profile.get('age', '?')} — "
            f"HR {reading.get('heart_rate', '?')}BPM, "
            f"SpO2 {reading.get('spo2', '?')}%, "
            f"motion: {reading.get('motion_state', 'unknown')}. "
            f"Severity: {severity.get('severity_level', '?')} "
            f"(score {severity.get('severity_score', 0)}/100). "
            f"Rule trigger: {severity.get('rule_trigger_reason', 'ML detection')}. "
            f"Recommended action: {severity.get('action', 'monitor')}. "
            f"Anomaly risk: {anomaly.get('risk_probability', 0):.2f} "
            f"(confirmed: {anomaly.get('anomaly_detected', False)}). "
            f"Medical history: {', '.join(conds) if conds else 'none reported'}."
        )

    def _derive_conditions(
        self,
        severity: dict,
        anomaly: dict,
        profile: dict
    ) -> List[str]:
        """Map structured results to condition tags for RAG tool selection."""
        conds = []
        level = str(severity.get('severity_level', 'low')).lower()
        med = profile.get('medical_history', {})

        if level == 'critical':
            conds.append('critical_vitals')
        if level in ('elevated', 'critical'):
            conds.extend(['elevated_not_critical', 'tier1_escalation'])
        if anomaly.get('anomaly_detected'):
            conds.append('ml_anomaly_confirmed')

        rule = severity.get('rule_trigger_reason', '').lower()
        if 'fall' in rule:
            conds.append('confirmed_fall')
        if 'spo2' in rule or 'oxygen' in rule:
            conds.append('spo2_alert')

        if med.get('has_cardiac_condition') or med.get('has_respiratory_condition'):
            conds.extend(['known_conditions', 'medication_interaction_risk'])

        if profile.get('assigned_caregivers'):
            conds.extend(['caregiver_assigned', 'caregiver_online'])

        if profile.get('registered_hospital_id'):
            conds.append('hospital_registered')

        return list(set(conds))