"""
LifeLink — Authentication & Authorization
==========================================
Consolidates: schemas.py · auth_models.py · jwt_service.py · middleware.py · routes.py
"""

import os
import re
import uuid
import pyotp
import qrcode
import io
import base64
from datetime import datetime, timedelta
from typing import Optional, List, Literal

import jwt
from passlib.context import CryptContext
from fastapi import APIRouter, HTTPException, status, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr, Field, validator
from sqlalchemy import Column, String, Integer, Boolean, DateTime, ForeignKey, Table
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from loguru import logger

# Redis for token revocation
try:
    from redis import Redis
    _redis = Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))
    # Test connection
    _redis.ping()
    REDIS_OK = True
    logger.info("Redis connected successfully")
except Exception as e:
    _redis = None
    REDIS_OK = False
    logger.warning(f"Redis unavailable — token revocation disabled: {e}")


# ════════════════════════════════════════════════════════════
# ROLES & PERMISSIONS
# ════════════════════════════════════════════════════════════

class UserRole:
    PATIENT = "patient"
    CAREGIVER = "caregiver"
    HOSPITAL = "hospital"
    ADMIN = "admin"
    EMERGENCY_DISPATCH = "emergency_dispatch"


ROLE_PERMISSIONS = {
    UserRole.PATIENT: [
        "read:self", "write:self", "qr:generate",
        "alert:acknowledge:self", "alert:fp:self",
    ],
    UserRole.CAREGIVER: [
        "read:assigned", "alert:view:assigned", "alert:acknowledge:assigned",
    ],
    UserRole.HOSPITAL: [
        "qr:validate", "read:qr_access", "write:medical_record",
    ],
    UserRole.EMERGENCY_DISPATCH: [
        "alert:view:critical", "alert:escalate", "read:emergency_info",
    ],
    UserRole.ADMIN: ["*"],
}


# ════════════════════════════════════════════════════════════
# PYDANTIC SCHEMAS
# ════════════════════════════════════════════════════════════

class TokenPayload(BaseModel):
    sub: str  # user_id
    email: str
    role: str
    exp: datetime
    jti: str = Field(default_factory=lambda: str(uuid.uuid4()))

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = 3600
    role: str
    user_id: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str
    device_id: Optional[str] = None

    @validator('password')
    def pw_length(cls, v):
        if len(v) < 8:
            raise ValueError('Password must be at least 8 characters')
        return v


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str
    confirm_password: str
    name: str
    role: Literal["patient", "caregiver", "hospital"]
    phone_number: Optional[str] = None
    emergency_contacts: Optional[List[str]] = []

    @validator('confirm_password')
    def passwords_match(cls, v, values):
        if 'password' in values and v != values['password']:
            raise ValueError('Passwords do not match')
        return v

    @validator('phone_number')
    def validate_phone(cls, v):
        if v and not re.match(r'^\+?[1-9]\d{1,14}$', v):
            raise ValueError('Invalid phone number (E.164)')
        return v


class RefreshTokenRequest(BaseModel):
    refresh_token: str


class LogoutRequest(BaseModel):
    refresh_token: str


class PasswordResetRequest(BaseModel):
    email: EmailStr


class PasswordResetConfirm(BaseModel):
    token: str
    new_password: str
    confirm_password: str


class AuthUser(BaseModel):
    user_id: str = Field(default_factory=lambda: "usr_" + uuid.uuid4().hex[:12])
    email: EmailStr
    password_hash: str
    role: str
    name: str
    phone_number: Optional[str] = None
    is_active: bool = True
    is_verified: bool = False
    created_at: datetime = Field(default_factory=datetime.utcnow)
    last_login: Optional[datetime] = None
    failed_login_attempts: int = 0
    locked_until: Optional[datetime] = None
    mfa_enabled: bool = False
    mfa_secret: Optional[str] = None


# ════════════════════════════════════════════════════════════
# SQLALCHEMY MODEL
# ════════════════════════════════════════════════════════════

Base = declarative_base()

patient_caregiver = Table(
    'patient_caregiver',
    Base.metadata,
    Column('patient_id', String(36), ForeignKey('users.user_id')),
    Column('caregiver_id', String(36), ForeignKey('users.user_id')),
)


class User(Base):
    __tablename__ = 'users'
    user_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    salt = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False)
    name = Column(String(255), nullable=False)
    phone_number = Column(String(50))
    is_active = Column(Boolean, default=True)
    is_verified = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    last_login = Column(DateTime, nullable=True)
    failed_login_attempts = Column(Integer, default=0)
    locked_until = Column(DateTime, nullable=True)
    mfa_enabled = Column(Boolean, default=False)
    mfa_secret = Column(String(255), nullable=True)

    assigned_patients = relationship(
        "User",
        secondary=patient_caregiver,
        primaryjoin=user_id == patient_caregiver.c.caregiver_id,
        secondaryjoin=user_id == patient_caregiver.c.patient_id,
        backref="caregivers"
    )


class RefreshToken(Base):
    __tablename__ = 'refresh_tokens'
    id = Column(Integer, primary_key=True)
    token_id = Column(String(36), unique=True, index=True)
    user_id = Column(String(36), ForeignKey('users.user_id'), nullable=False)
    expires_at = Column(DateTime, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    revoked = Column(Boolean, default=False)


# ════════════════════════════════════════════════════════════
# JWT SERVICE
# ════════════════════════════════════════════════════════════

JWT_SECRET = os.getenv("JWT_SECRET_KEY", "change_this_in_production_32_chars_min")
JWT_ALGORITHM = "HS256"
ACCESS_EXPIRE = 60  # minutes
REFRESH_EXPIRE = 7  # days
PWD_CTX = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    return PWD_CTX.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    return PWD_CTX.verify(plain, hashed)


class JWTService:
    @staticmethod
    def create_access_token(user_id: str, email: str, role: str) -> str:
        payload = TokenPayload(
            sub=user_id,
            email=email,
            role=role,
            exp=datetime.utcnow() + timedelta(minutes=ACCESS_EXPIRE)
        )
        return jwt.encode(payload.dict(), JWT_SECRET, algorithm=JWT_ALGORITHM)

    @staticmethod
    def create_refresh_token(user_id: str, email: str, role: str) -> str:
        payload = TokenPayload(
            sub=user_id,
            email=email,
            role=role,
            exp=datetime.utcnow() + timedelta(days=REFRESH_EXPIRE)
        )
        token = jwt.encode(payload.dict(), JWT_SECRET, algorithm=JWT_ALGORITHM)
        if REDIS_OK:
            _redis.setex(f"refresh:{payload.jti}", REFRESH_EXPIRE * 86400, user_id)
        return token

    @staticmethod
    def create_token_pair(user_id: str, email: str, role: str) -> TokenResponse:
        return TokenResponse(
            access_token=JWTService.create_access_token(user_id, email, role),
            refresh_token=JWTService.create_refresh_token(user_id, email, role),
            role=role,
            user_id=user_id
        )

    @staticmethod
    def verify_token(token: str) -> Optional[TokenPayload]:
        try:
            payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
            if REDIS_OK and _redis.get(f"blacklist:{payload.get('jti')}"):
                return None
            return TokenPayload(**payload)
        except jwt.ExpiredSignatureError:
            return None
        except jwt.InvalidTokenError:
            return None

    @staticmethod
    def revoke_token(token: str) -> bool:
        payload = JWTService.verify_token(token)
        if not payload or not REDIS_OK:
            return False
        exp_secs = int((payload.exp - datetime.utcnow()).total_seconds())
        if exp_secs > 0:
            _redis.setex(f"blacklist:{payload.jti}", exp_secs, "revoked")
            _redis.delete(f"refresh:{payload.jti}")
        return True

    @staticmethod
    def refresh_access_token(refresh_token: str) -> Optional[str]:
        payload = JWTService.verify_token(refresh_token)
        if not payload:
            return None
        if REDIS_OK and not _redis.get(f"refresh:{payload.jti}"):
            return None
        return JWTService.create_access_token(payload.sub, payload.email, payload.role)


# ════════════════════════════════════════════════════════════
# MIDDLEWARE — FastAPI dependencies
# ════════════════════════════════════════════════════════════

_security = HTTPBearer()


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(_security)
) -> TokenPayload:
    payload = JWTService.verify_token(credentials.credentials)
    if not payload:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"}
        )
    return payload


async def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_security)
) -> Optional[TokenPayload]:
    if not credentials:
        return None
    try:
        return await get_current_user(credentials)
    except HTTPException:
        return None


class RBAC:
    """Role-Based Access Control dependency."""

    def __init__(self, required_permissions: List[str]):
        self.required = required_permissions

    def __call__(self, current_user: TokenPayload = Depends(get_current_user)):
        if current_user.role == UserRole.ADMIN:
            return current_user
        user_perms = ROLE_PERMISSIONS.get(current_user.role, [])
        for req in self.required:
            if req.endswith(":*"):
                prefix = req[:-2]
                if any(p.startswith(prefix) for p in user_perms):
                    continue
            elif req in user_perms or req.endswith(":self"):
                continue
            else:
                logger.warning(
                    f"Access denied: {current_user.sub[:8]} missing {req}"
                )
                raise HTTPException(
                    status.HTTP_403_FORBIDDEN,
                    detail=f"Insufficient permissions: missing {req}"
                )
        return current_user


# Convenience RBAC instances
require_patient = RBAC(["read:self"])
require_caregiver = RBAC(["read:assigned"])
require_hospital = RBAC(["qr:validate"])
require_emergency_dispatch = RBAC(["alert:view:critical"])
require_admin = RBAC(["*"])


async def check_resource_ownership(user: TokenPayload, resource_user_id: str):
    """Raises 403 if user cannot access the resource."""
    if user.role == UserRole.ADMIN or user.sub == resource_user_id:
        return True
    if user.role == UserRole.CAREGIVER:
        # In production: DB query. Here: import from main user store.
        try:
            from main import _user_store
            patient = _user_store.get(resource_user_id, {})
            if user.sub in patient.get('assigned_caregivers', []):
                return True
        except ImportError:
            pass
    raise HTTPException(
        status.HTTP_403_FORBIDDEN,
        detail="You don't have permission to access this resource"
    )


# ════════════════════════════════════════════════════════════
# AUTH ROUTER
# ════════════════════════════════════════════════════════════

router = APIRouter(prefix="/auth", tags=["Authentication"])

# In-memory stores (replace with DB in production)
_auth_store: dict = {}
_reset_tokens: dict = {}


@router.post("/register", response_model=TokenResponse, status_code=201)
async def register(req: RegisterRequest):
    if any(u['email'] == req.email for u in _auth_store.values()):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="Email already registered"
        )
    uid = f"usr_{len(_auth_store) + 1:06d}"
    user = AuthUser(
        user_id=uid,
        email=req.email,
        password_hash=hash_password(req.password),
        role=req.role,
        name=req.name,
        phone_number=req.phone_number
    )
    _auth_store[uid] = user.dict()
    try:
        from main import _user_store
        _user_store[uid] = {
            "user_id": uid,
            "name": req.name,
            "age": None,
            "medical_history": {},
            "emergency_contacts": req.emergency_contacts or [],
            "assigned_caregivers": [] if req.role == "patient" else None
        }
    except ImportError:
        pass
    logger.info(f"Registered: {uid[:8]} ({req.role})")
    return JWTService.create_token_pair(uid, req.email, req.role)


@router.post("/login", response_model=TokenResponse)
async def login(req: LoginRequest):
    user, uid = None, None
    for k, u in _auth_store.items():
        if u['email'] == req.email:
            user, uid = u, k
            break
    if not user:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password"
        )

    if user.get('locked_until'):
        locked = datetime.fromisoformat(str(user['locked_until']))
        if locked > datetime.utcnow():
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                detail="Account temporarily locked"
            )

    if not verify_password(req.password, user['password_hash']):
        user['failed_login_attempts'] = user.get('failed_login_attempts', 0) + 1
        if user['failed_login_attempts'] >= 5:
            user['locked_until'] = (
                datetime.utcnow() + timedelta(minutes=15)
            ).isoformat()
            logger.warning(f"Account locked: {uid[:8]}")
        _auth_store[uid] = user
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password"
        )

    user.update({
        'failed_login_attempts': 0,
        'locked_until': None,
        'last_login': datetime.utcnow().isoformat(),
        'device_id': req.device_id
    })
    _auth_store[uid] = user
    return JWTService.create_token_pair(uid, user['email'], user['role'])


@router.post("/refresh", response_model=TokenResponse)
async def refresh(req: RefreshTokenRequest):
    new_token = JWTService.refresh_access_token(req.refresh_token)
    if not new_token:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token"
        )
    payload = JWTService.verify_token(new_token)
    return TokenResponse(
        access_token=new_token,
        refresh_token=req.refresh_token,
        role=payload.role,
        user_id=payload.sub
    )


@router.post("/logout")
async def logout(req: LogoutRequest, current_user: TokenPayload = Depends(get_current_user)):
    JWTService.revoke_token(req.refresh_token)
    logger.info(f"Logout: {current_user.sub[:8]}")
    return {"message": "Successfully logged out"}


@router.get("/me")
async def me(current_user: TokenPayload = Depends(get_current_user)):
    user = _auth_store.get(current_user.sub)
    if not user:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="User not found")
    return {
        k: user[k] for k in
        ('user_id', 'email', 'name', 'role', 'is_verified',
         'mfa_enabled', 'created_at', 'last_login')
        if k in user
    }


@router.post("/password-reset/request")
async def pw_reset_request(req: PasswordResetRequest):
    uid = next(
        (k for k, u in _auth_store.items() if u['email'] == req.email),
        None
    )
    if uid:
        token = pyotp.random_base32()
        _reset_tokens[token] = {
            'user_id': uid,
            'expires': (datetime.utcnow() + timedelta(hours=1)).isoformat()
        }
        # In production: send via email. Demo: return in response.
        return {"message": "Reset link sent", "reset_token": token}
    return {"message": "If the email exists, a reset link has been sent"}


@router.post("/password-reset/confirm")
async def pw_reset_confirm(req: PasswordResetConfirm):
    td = _reset_tokens.get(req.token)
    if not td or datetime.fromisoformat(td['expires']) < datetime.utcnow():
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired token"
        )
    user = _auth_store.get(td['user_id'])
    if not user:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="User not found")
    user['password_hash'] = hash_password(req.new_password)
    _auth_store[td['user_id']] = user
    del _reset_tokens[req.token]
    return {"message": "Password successfully reset"}


@router.post("/mfa/enable")
async def enable_mfa(current_user: TokenPayload = Depends(require_patient)):
    user = _auth_store.get(current_user.sub)
    if not user:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="User not found")
    secret = pyotp.random_base32()
    user['mfa_secret'] = secret
    _auth_store[current_user.sub] = user
    uri = pyotp.TOTP(secret).provisioning_uri(
        name=user['email'],
        issuer_name="LifeLink"
    )
    qr = qrcode.QRCode(version=1, box_size=10, border=5)
    qr.add_data(uri)
    qr.make(fit=True)
    buf = io.BytesIO()
    qr.make_image().save(buf, format='PNG')
    return {
        "secret": secret,
        "qr_code": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
        "message": "Scan with Google Authenticator"
    }


@router.post("/mfa/verify")
async def verify_mfa(code: str, current_user: TokenPayload = Depends(get_current_user)):
    user = _auth_store.get(current_user.sub)
    if not user or not user.get('mfa_secret'):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="MFA not enabled"
        )
    if not pyotp.TOTP(user['mfa_secret']).verify(code):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="Invalid code"
        )
    user['mfa_enabled'] = True
    _auth_store[current_user.sub] = user
    return {"verified": True}