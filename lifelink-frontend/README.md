# LifeLink Frontend

A production-grade React + Vite frontend for the LifeLink emergency intelligence platform.

## Tech Stack

- **Vite** + **React 18**
- **React Router v6** for navigation
- **Plain CSS** with CSS custom properties (no CSS framework)
- **DM Mono** + **Syne** typefaces
- Dark theme, clinical brutalist aesthetic

## Project Structure

```
src/
  components/
    Sidebar.jsx / .css        # Navigation sidebar
    VitalCard.jsx / .css      # Vital metrics display card
    AlertItem.jsx / .css      # Alert row component
  pages/
    Login.jsx / .css          # Authentication page
    Dashboard.jsx / .css      # Overview + live vitals
    Vitals.jsx / .css         # Submit sensor readings
    Symptoms.jsx / .css       # AI symptom guidance
    Alerts.jsx / .css         # Alert management + QR
    Tools.jsx / .css          # MCP tool registry
    Profile.jsx / .css        # User medical profile
  hooks/
    useAuth.jsx               # Auth context + login/logout
  utils/
    api.js                    # API client (all endpoints)
  App.jsx                     # Router + layout
  main.jsx                    # Entry point
  index.css                   # Global design system
```

## Setup

```bash
# Install dependencies
npm install

# Set API URL (optional, defaults to /api proxy)
cp .env.example .env
# Edit VITE_API_URL=http://localhost:8000

# Start dev server
npm run dev

# Build for production
npm run build
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `VITE_API_URL` | `/api` | Backend API base URL |

## API Proxy

The Vite dev server proxies `/api/*` → `http://localhost:8000/*` automatically.

## Backend Integration

All API calls match the LifeLink FastAPI endpoints:
- `POST /auth/token` — Login
- `POST /vitals` — Submit sensor reading
- `POST /symptoms` — Report symptoms for LLM guidance
- `GET /mcp/tools` — List registered MCP tools
- `GET /profile/:userId` — Fetch user profile
- `POST /alert/:id/ack` — Acknowledge alert
- `POST /alert/:id/fp` — Mark false positive
- `GET /alert/:id/qr` — Get emergency QR token

## Role-Based Access

Pages are shown based on user role: `patient`, `caregiver`, `hospital`, `emergency_dispatch`, `admin`.
