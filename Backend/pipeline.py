"""
LifeLink — Supporting Infrastructure Pipeline
=============================================
Includes: LLM Engine, Hybrid Retriever, Escalation Engine, QR System
"""

import json
import os
import io
import base64
import hashlib
import pickle
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path
from loguru import logger

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
import qrcode
import numpy as np

# Optional imports with fallbacks
try:
    import faiss
    FAISS_OK = True
except ImportError:
    FAISS_OK = False
    logger.warning("faiss not installed — retriever disabled")

try:
    from sentence_transformers import SentenceTransformer, CrossEncoder
    ST_OK = True
except ImportError:
    ST_OK = False

try:
    from rank_bm25 import BM25Okapi
    BM25_OK = True
except ImportError:
    BM25_OK = False


# ════════════════════════════════════════════════════════════
# 1. LLM REASONING ENGINE
# ════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are LifeLink's medical emergency assistant.

CRITICAL RULES:
1. Answer ONLY using information from the provided medical context
2. If context is insufficient, set immediate_action to "Call emergency services immediately"
3. Never invent medical information not present in context
4. Always output valid JSON matching the exact schema below

REQUIRED OUTPUT SCHEMA:
{
  "immediate_action": "string",
  "severity_assessment": "low|moderate|elevated|critical",
  "step_by_step_guidance": ["step 1", "step 2"],
  "what_to_tell_paramedics": "string",
  "do_not_do": ["warning 1"],
  "confidence": "high|medium|low",
  "source_references": ["source 1"]
}

If confidence is low, immediate_action MUST be "Call emergency services immediately".
Output ONLY the JSON object. No preamble, no explanation."""

_OFFLINE = {
    "critical": {
        "immediate_action": "Call emergency services immediately (911/112)",
        "severity_assessment": "critical",
        "step_by_step_guidance": [
            "Call emergency services immediately",
            "Stay with the patient — keep them calm",
            "Do not give food or water",
            "Unlock door for paramedics if possible"
        ],
        "what_to_tell_paramedics": "LifeLink detected critical vital sign anomaly. Vitals attached.",
        "do_not_do": ["Do not leave patient alone", "Do not give medication without guidance"],
        "confidence": "medium",
        "source_references": ["LifeLink offline cache"]
    },
    "elevated": {
        "immediate_action": "Sit down, rest, and monitor vitals closely",
        "severity_assessment": "elevated",
        "step_by_step_guidance": [
            "Sit or lie in a comfortable position",
            "Take slow, deep breaths",
            "Monitor — if worsening, call emergency services",
            "Alert a nearby person or caregiver"
        ],
        "what_to_tell_paramedics": "LifeLink detected elevated vitals. Monitoring in progress.",
        "do_not_do": ["Do not exert yourself", "Do not ignore worsening symptoms"],
        "confidence": "medium",
        "source_references": ["LifeLink offline cache"]
    }
}


class LLMReasoningEngine:
    """Primary: Anthropic Claude or OpenAI. Fallback: cached templates."""

    def __init__(
        self,
        provider: str = "anthropic",
        model: str = "claude-3-opus-20240229",
        fallback_to_cache: bool = True
    ):
        self.provider = provider
        self.model = model
        self.fallback = fallback_to_cache
        self.client = None
        self._init_client()

    def _init_client(self):
        try:
            if self.provider == "anthropic":
                import anthropic
                self.client = anthropic.Anthropic(
                    api_key=os.getenv("ANTHROPIC_API_KEY")
                )
                logger.info("Anthropic client initialized")
            elif self.provider == "openai":
                import openai
                self.client = openai.OpenAI(
                    api_key=os.getenv("OPENAI_API_KEY")
                )
                logger.info("OpenAI client initialized")
        except Exception as e:
            logger.warning(f"LLM client init failed: {e} — using offline fallback")

    def generate_guidance(
        self,
        rag_result: dict,
        severity_result: dict,
        mode: str = "active"
    ) -> dict:
        """Generate emergency guidance grounded in RAG context."""
        if rag_result.get('low_confidence_flag'):
            logger.warning("Low RAG confidence — returning emergency default")
            return {
                "immediate_action": "Call emergency services immediately",
                "severity_assessment": "critical",
                "step_by_step_guidance": [
                    "Call 911 or local emergency number immediately"
                ],
                "what_to_tell_paramedics": (
                    "LifeLink could not determine specific guidance."
                ),
                "do_not_do": ["Do not delay calling emergency services"],
                "confidence": "low",
                "source_references": []
            }

        context = "\n\n".join(
            f"[Source: {c['metadata'].get('source_id', 'guideline')}]\n{c['text']}"
            for c in rag_result.get('chunks', [])
        )

        msg = (
            "MEDICAL CONTEXT:\n{context}\n\n"
            "PATIENT SITUATION:\n"
            "Query: {query}\n"
            "Severity Level: {level}\n"
            "Severity Score: {score}/100\n"
            "Rule Triggered: {rule}\n"
            "Mode: {mode}\n\n"
            "Generate emergency guidance."
        ).format(
            context=context,
            query=rag_result.get('query', ''),
            level=severity_result.get('severity_level', 'unknown'),
            score=severity_result.get('severity_score', 0),
            rule=severity_result.get('rule_trigger_reason', 'None'),
            mode='Sensor-detected' if mode == 'passive' else 'User-reported'
        )

        try:
            raw = self._call_llm(msg)
            clean = raw.strip().replace("```json", "").replace("```", "").strip()
            return json.loads(clean)
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            if self.fallback:
                level = str(severity_result.get(
                    'severity_level', 'elevated')).lower()
                return _OFFLINE.get(level, _OFFLINE['elevated'])
            raise

    def generate_paramedic_payload(
        self,
        reading: dict,
        user_profile: dict,
        severity_result: dict
    ) -> dict:
        """Structured payload for paramedics."""
        med = user_profile.get('medical_history', {})
        msg = (
            "Generate a structured emergency report JSON for paramedics. "
            "Output JSON only.\n\n"
            "Patient: Age {age}, HR={hr}BPM, SpO2={spo2}%, Motion={motion}\n"
            "Severity: {slvl} ({sscore}/100), Trigger: {trig}\n"
            "Medications: {meds}, Allergies: {allgs}, Blood: {blood}\n"
            "Conditions: cardiac={card}, diabetes={diab}"
        ).format(
            age=user_profile.get('age', 'unknown'),
            hr=reading.get('heart_rate'),
            spo2=reading.get('spo2'),
            motion=reading.get('motion_state', 'unknown'),
            slvl=severity_result.get('severity_level'),
            sscore=severity_result.get('severity_score'),
            trig=severity_result.get('rule_trigger_reason', 'ML anomaly'),
            meds=med.get('medications', []),
            allgs=med.get('allergies', []),
            blood=med.get('blood_type', 'unknown'),
            card=med.get('has_cardiac_condition'),
            diab=med.get('has_diabetes')
        )
        try:
            raw = self._call_llm(msg)
            clean = raw.strip().replace("```json", "").replace("```", "").strip()
            return json.loads(clean)
        except Exception as e:
            logger.error(f"Paramedic payload failed: {e}")
            return {
                "vital_signs": {
                    "hr": reading.get('heart_rate'),
                    "spo2": reading.get('spo2')
                },
                "critical_alerts": [
                    severity_result.get('rule_trigger_reason', 'Anomaly detected')
                ],
                "recommended_intervention": "Assess on arrival"
            }

    def _call_llm(self, user_message: str) -> str:
        if not self.client:
            raise ValueError("LLM client not initialized")

        if self.provider == "anthropic":
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message}]
            )
            return response.content[0].text
        elif self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message}
                ],
                response_format={"type": "json_object"}
            )
            return response.choices[0].message.content
        raise ValueError(f"Unknown provider: {self.provider}")


# ════════════════════════════════════════════════════════════
# 2. HYBRID RETRIEVER
# ════════════════════════════════════════════════════════════

class KnowledgeBaseBuilder:
    """Processes medical text into chunked FAISS index."""

    CHUNK_SIZE = 400
    CHUNK_OVERLAP = 50

    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5"):
        if not ST_OK:
            raise ImportError("sentence-transformers required")
        self.embedder = SentenceTransformer(model_name)
        self.dim = 1024

    def process_text(self, text: str, metadata: dict) -> List[dict]:
        words = text.split()
        chunks = []
        i = 0
        cid = 0

        while i < len(words):
            w = words[i:i + self.CHUNK_SIZE]
            chunks.append({
                "id": f"{metadata.get('source_id', 'doc')}_{cid}",
                "text": ' '.join(w),
                "metadata": {**metadata, "chunk_id": cid}
            })
            i += self.CHUNK_SIZE - self.CHUNK_OVERLAP
            cid += 1
        return chunks

    def build_index(self, chunks: List[dict], save_path: str):
        if not FAISS_OK:
            raise ImportError("faiss-cpu required")
        p = Path(save_path)
        p.mkdir(parents=True, exist_ok=True)

        texts = [
            "Represent this medical text for retrieval: " + c['text']
            for c in chunks
        ]
        embs = self.embedder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True
        )
        idx = faiss.IndexFlatIP(self.dim)
        idx.add(embs.astype(np.float32))
        faiss.write_index(idx, str(p / "medical.index"))

        with open(p / "chunks.pkl", 'wb') as f:
            pickle.dump(chunks, f)

        logger.success(f"KB built: {len(chunks)} chunks -> {save_path}")


class HybridRetriever:
    """
    Hybrid retrieval: semantic + keyword + RRF + reranking.
    """

    SIM_THRESHOLD = 0.72
    TOP_K = 5
    FINAL_K = 3

    def __init__(
        self,
        index_path: str,
        embed_model: str = "BAAI/bge-large-en-v1.5",
        reranker: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        if not (FAISS_OK and ST_OK and BM25_OK):
            raise ImportError(
                "faiss-cpu, sentence-transformers, rank-bm25 required"
            )
        p = Path(index_path)
        self.index = faiss.read_index(str(p / "medical.index"))
        with open(p / "chunks.pkl", 'rb') as f:
            self.chunks = pickle.load(f)
        self.embedder = SentenceTransformer(embed_model)
        self.reranker = CrossEncoder(reranker)
        self.bm25 = BM25Okapi([
            c['text'].lower().split() for c in self.chunks
        ])
        logger.success(f"HybridRetriever ready ({len(self.chunks)} chunks)")

    def retrieve(self, query: str) -> dict:
        # Semantic search
        qemb = self.embedder.encode(
            ["Represent this medical query for retrieval: " + query],
            normalize_embeddings=True
        ).astype(np.float32)
        sem_scores, sem_idx = self.index.search(qemb, self.TOP_K)

        # BM25 search
        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_idx = np.argsort(bm25_scores)[::-1][:self.TOP_K]

        # Reciprocal Rank Fusion
        rrf: dict = {}
        for rank, (idx, _) in enumerate(zip(sem_idx[0], sem_scores[0])):
            if idx != -1:
                rrf[idx] = rrf.get(idx, 0) + 1.0 / (rank + 60)
        for rank, idx in enumerate(bm25_idx):
            rrf[idx] = rrf.get(idx, 0) + 1.0 / (rank + 60)

        candidates = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[
            :self.TOP_K * 2
        ]
        cand_chunks = [
            self.chunks[i] for i, _ in candidates if i < len(self.chunks)
        ]

        # Cross-encoder reranking
        if cand_chunks:
            scores = self.reranker.predict([
                [query, c['text']] for c in cand_chunks
            ])
            ranked = sorted(
                zip(cand_chunks, scores),
                key=lambda x: x[1],
                reverse=True
            )
            final = [c for c, _ in ranked[:self.FINAL_K]]
            f_scores = [float(s) for _, s in ranked[:self.FINAL_K]]
        else:
            final, f_scores = [], []

        max_sem = float(sem_scores[0][0]) if len(sem_scores[0]) else 0
        low_conf = max_sem < self.SIM_THRESHOLD

        return {
            "chunks": final,
            "scores": f_scores,
            "query": query,
            "confidence": "low" if low_conf else (
                "high" if max_sem > 0.85 else "medium"
            ),
            "low_confidence_flag": low_conf
        }


class QueryBuilder:
    """Builds retrieval queries from sensor data or user symptom text."""

    def build_passive(self, reading: dict, profile: dict, severity: dict) -> str:
        med = profile.get('medical_history', {})
        conds = []
        if med.get('has_cardiac_condition'):
            conds.append("cardiac history")
        if med.get('has_diabetes'):
            conds.append("diabetes")
        if med.get('has_respiratory_condition'):
            conds.append("respiratory condition")

        q = (
            f"Patient: {profile.get('age', '?')}yr {profile.get('sex', '?')}. "
            f"HR={reading.get('heart_rate')}bpm, SpO2={reading.get('spo2')}%. "
            f"Motion: {reading.get('motion_state', 'unknown')}. "
            f"Severity: {severity.get('severity_level', 'unknown')}. "
            f"Trigger: {severity.get('rule_trigger_reason', 'anomaly detected')}."
        )
        if conds:
            q += f" History: {', '.join(conds)}."
        return q

    def build_active(self, user_text: str, profile: dict) -> str:
        age = profile.get('age', '')
        conds = []
        med = profile.get('medical_history', {})
        if med.get('has_cardiac_condition'):
            conds.append("cardiac history")

        q = f"Patient (age {age}): {user_text}" if age else user_text
        if conds:
            q += f" [Known: {', '.join(conds)}]"
        return q


# ════════════════════════════════════════════════════════════
# 3. ESCALATION ENGINE
# ════════════════════════════════════════════════════════════

ESCALATION_LADDER = [
    {
        "tier": 0,
        "name": "device_alert",
        "delay_seconds": 0,
        "method": "vibration_audio",
        "ack_window": 30
    },
    {
        "tier": 1,
        "name": "caregiver_sms",
        "delay_seconds": 30,
        "method": "sms",
        "ack_window": 30
    },
    {
        "tier": 2,
        "name": "emergency_contact_call",
        "delay_seconds": 60,
        "method": "call",
        "ack_window": 30
    },
    {
        "tier": 3,
        "name": "ems_and_hospital",
        "delay_seconds": 90,
        "method": "api_ems",
        "ack_window": None
    },
]


class EscalationEngine:
    """
    Time-bound 4-tier escalation with passive acknowledgment.
    """

    def __init__(self):
        self._alerts: dict = {}
        self._log: list = []

    def create_alert(
        self,
        alert_id: str,
        user_id: str,
        severity: str,
        vitals_snapshot: dict,
        user_profile: dict,
        paramedic_payload: dict
    ) -> str:
        self._alerts[alert_id] = {
            "alert_id": alert_id,
            "user_id": user_id,
            "severity": severity,
            "vitals": vitals_snapshot,
            "profile": user_profile,
            "paramedic": paramedic_payload,
            "tier": 0,
            "acknowledged": False,
            "is_fp": False,
            "created_at": datetime.utcnow(),
            "next_at": datetime.utcnow()
        }
        logger.warning(f"Alert created: {alert_id[:8]} | {severity}")
        return alert_id

    def process_tick(
        self,
        alert_id: str,
        motion_state: Optional[str] = None
    ) -> Optional[dict]:
        s = self._alerts.get(alert_id)
        if not s or s['acknowledged'] or s['is_fp']:
            return None

        now = datetime.utcnow()
        if now < s['next_at'] or s['tier'] >= len(ESCALATION_LADDER):
            return None

        tier_cfg = ESCALATION_LADDER[s['tier']]

        # Passive acknowledgment via resumed motion
        if motion_state in ['walking', 'resting'] and s['tier'] == 0:
            s['next_at'] = now + timedelta(seconds=60)
            return {
                "action": "passive_ack_motion",
                "message": "Normal motion detected — monitoring before escalating"
            }

        action = self._exec_tier(alert_id, tier_cfg, s)

        if s['tier'] + 1 < len(ESCALATION_LADDER):
            nxt = ESCALATION_LADDER[s['tier'] + 1]
            s['next_at'] = now + timedelta(
                seconds=nxt['delay_seconds'] - tier_cfg['delay_seconds']
            )
        s['tier'] += 1
        return action

    def _exec_tier(self, alert_id: str, cfg: dict, s: dict) -> dict:
        name = cfg['name']
        self._log.append({
            "alert_id": alert_id,
            "tier": cfg['tier'],
            "name": name,
            "time": datetime.utcnow().isoformat()
        })
        logger.warning(
            f"ESCALATION T{cfg['tier']}: {name} | {alert_id[:8]}"
        )

        vitals = s['vitals']
        user = s['profile']

        if name == "device_alert":
            return {
                "action": "trigger_device_alert",
                "vibration": True,
                "audio": True,
                "screen_message": "Emergency detected. Tap to confirm you're OK.",
                "tier": 0
            }
        if name == "caregiver_sms":
            return {
                "action": "send_sms",
                "recipients": user.get('emergency_contacts', []),
                "message": (
                    f"LifeLink ALERT: {user.get('name', 'Your contact')} — "
                    f"HR {vitals.get('heart_rate', '?')}BPM, "
                    f"SpO2 {vitals.get('spo2', '?')}%. "
                    f"Severity: {s['severity']}."
                ),
                "tier": 1
            }
        if name == "emergency_contact_call":
            return {
                "action": "auto_call",
                "recipients": user.get('emergency_contacts', []),
                "structured_payload": s['paramedic'],
                "tier": 2
            }
        if name == "ems_and_hospital":
            return {
                "action": "alert_ems",
                "emergency_payload": s['paramedic'],
                "qr_token_generated": True,
                "tier": 3
            }
        return {}

    def acknowledge(self, alert_id: str, by: str = "user") -> bool:
        s = self._alerts.get(alert_id)
        if s:
            s['acknowledged'] = True
            logger.info(f"Alert {alert_id[:8]} acknowledged by {by}")
            return True
        return False

    def mark_false_positive(self, alert_id: str) -> bool:
        s = self._alerts.get(alert_id)
        if s:
            s['is_fp'] = True
            logger.info(
                f"Alert {alert_id[:8]} marked FP — logged for FL training"
            )
            return True
        return False

    def get_log(self, alert_id: str) -> list:
        return [e for e in self._log if e['alert_id'] == alert_id]


# ════════════════════════════════════════════════════════════
# 4. EMERGENCY QR SYSTEM
# ════════════════════════════════════════════════════════════

QR_ACCESS_SCOPE = [
    "blood_type",
    "allergies",
    "medications",
    "medical_history_flags",
    "emergency_contacts"
]


class EmergencyQRSystem:
    """
    Scoped read-only emergency access with AES-256 encryption.
    """

    EXPIRY_MINUTES = 15

    def __init__(self, secret_key: str):
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=b'lifelink_qr_salt',
            iterations=100_000
        )
        key = base64.urlsafe_b64encode(kdf.derive(secret_key.encode()))
        self.cipher = Fernet(key)
        self._tokens: dict = {}
        self._log: list = []

    def generate_token(
        self,
        user_id: str,
        alert_id: str,
        emergency_active: bool = True
    ) -> Tuple[str, bytes, str]:
        """Returns (token_id, qr_image_bytes, encrypted_token_string)."""
        now = datetime.utcnow()
        expires_at = now + timedelta(minutes=self.EXPIRY_MINUTES)
        token_id = str(__import__('uuid').uuid4())

        payload = {
            "token_id": token_id,
            "user_id": user_id,
            "alert_id": alert_id,
            "expires_at": expires_at.isoformat(),
            "access_scope": QR_ACCESS_SCOPE
        }
        encrypted = self.cipher.encrypt(json.dumps(payload).encode())
        token_string = base64.urlsafe_b64encode(encrypted).decode()

        self._tokens[token_id] = {
            "user_id": user_id,
            "alert_id": alert_id,
            "expires_at": expires_at,
            "auto_renew": emergency_active,
            "is_revoked": False,
            "scans": []
        }

        qr = qrcode.QRCode(
            error_correction=qrcode.constants.ERROR_CORRECT_H,
            box_size=10,
            border=4
        )
        qr.add_data("lifelink://emergency/" + token_string)
        qr.make(fit=True)
        buf = io.BytesIO()
        qr.make_image().save(buf, format='PNG')

        logger.info(
            f"QR token issued for {user_id[:8]}... expires {expires_at}"
        )
        return token_id, buf.getvalue(), token_string

    def validate_token(self, token_string: str) -> dict:
        try:
            encrypted = base64.urlsafe_b64decode(token_string.encode())
            decrypted = self.cipher.decrypt(encrypted)
            payload = json.loads(decrypted)

            tid = payload['token_id']
            stored = self._tokens.get(tid)

            if not stored:
                return {"valid": False, "error": "Token not found"}
            if stored['is_revoked']:
                return {"valid": False, "error": "Token revoked"}

            now = datetime.utcnow()
            if now > stored['expires_at']:
                if stored['auto_renew']:
                    stored['expires_at'] = now + timedelta(
                        minutes=self.EXPIRY_MINUTES
                    )
                    logger.info(f"Token {tid[:8]} auto-renewed")
                else:
                    return {"valid": False, "error": "Token expired"}

            self._log_scan(tid, payload['user_id'])
            stored['scans'].append(now.isoformat())

            return {
                "valid": True,
                "user_id": payload['user_id'],
                "alert_id": payload['alert_id'],
                "access_scope": payload['access_scope'],
                "token_id": tid
            }
        except Exception as e:
            logger.error(f"Token validation failed: {e}")
            return {"valid": False, "error": "Invalid token"}

    def revoke_token(self, token_id: str, by: str = "user") -> bool:
        t = self._tokens.get(token_id)
        if t:
            t['is_revoked'] = True
            self._log_scan(token_id, "REVOKED", event_type="revocation")
            logger.info(f"Token {token_id[:8]} revoked by {by}")
            return True
        return False

    def resolve_emergency(self, alert_id: str):
        """After resolution, token expires in 15 min (no more auto-renew)."""
        for t in self._tokens.values():
            if t['alert_id'] == alert_id:
                t['auto_renew'] = False
                t['expires_at'] = datetime.utcnow() + timedelta(
                    minutes=self.EXPIRY_MINUTES
                )

    def get_medical_snapshot(
        self,
        user_id: str,
        profile: dict,
        scope: list
    ) -> dict:
        """Returns only what scope allows — nothing more."""
        med = profile.get('medical_history', {})
        out = {}

        if "blood_type" in scope:
            out["blood_type"] = med.get('blood_type', 'Unknown')
        if "allergies" in scope:
            out["allergies"] = med.get('allergies', [])
        if "medications" in scope:
            out["medications"] = med.get('medications', [])
        if "medical_history_flags" in scope:
            out["conditions"] = {
                k: med.get(k, False) for k in [
                    'has_cardiac_condition', 'has_diabetes',
                    'has_respiratory_condition', 'on_anticoagulants',
                    'on_beta_blockers'
                ]
            }
        if "emergency_contacts" in scope:
            out["emergency_contacts"] = profile.get('emergency_contacts', [])

        return out

    def _log_scan(
        self,
        token_id: str,
        user_id: str,
        event_type: str = "scan"
    ):
        prev_hash = self._log[-1]['hash'] if self._log else "genesis"
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "token_id": token_id,
            "user_id_hash": hashlib.sha256(
                user_id.encode()
            ).hexdigest()[:16],
            "event_type": event_type,
            "previous_hash": prev_hash
        }
        entry_str = json.dumps(
            {k: v for k, v in entry.items() if k != 'hash'}
        )
        entry['hash'] = hashlib.sha256(
            entry_str.encode()
        ).hexdigest()[:32]
        self._log.append(entry)