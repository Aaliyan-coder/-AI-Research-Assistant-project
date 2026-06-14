#!/bin/bash
# ── AI Research Assistant — Full-Stack Launcher ──────────────────────────────
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$ROOT/backend"
FRONTEND="$ROOT/frontend"

# Colours
G="\033[0;32m"; Y="\033[0;33m"; C="\033[0;36m"; R="\033[0;31m"; N="\033[0m"

echo -e "${C}"
echo "  ╔══════════════════════════════════════════╗"
echo "  ║   AI Research Assistant  — Full Stack    ║"
echo "  ║   FastAPI + BM25 RAG + Claude API        ║"
echo "  ╚══════════════════════════════════════════╝"
echo -e "${N}"

# Check API key
if [ -z "$ANTHROPIC_API_KEY" ]; then
  echo -e "${R}✗ ANTHROPIC_API_KEY is not set.${N}"
  echo "  Export it first:  export ANTHROPIC_API_KEY=sk-ant-..."
  exit 1
fi
echo -e "${G}✓ ANTHROPIC_API_KEY found${N}"

# Install deps
echo -e "${Y}→ Checking Python dependencies…${N}"
pip install -r "$BACKEND/requirements.txt" -q --break-system-packages
echo -e "${G}✓ Dependencies ready${N}"

# Start FastAPI backend
echo -e "${Y}→ Starting FastAPI backend on :8765…${N}"
cd "$BACKEND"
uvicorn main:app --host 0.0.0.0 --port 8765 --reload &
BACKEND_PID=$!

sleep 2

# Health check
STATUS=$(curl -s http://localhost:8765/health | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['status'])" 2>/dev/null || echo "error")
if [ "$STATUS" = "ok" ]; then
  echo -e "${G}✓ Backend healthy${N}"
else
  echo -e "${R}✗ Backend failed to start — check logs above${N}"
  kill $BACKEND_PID 2>/dev/null
  exit 1
fi

# Serve frontend
echo -e "${Y}→ Serving frontend on :3000…${N}"
cd "$FRONTEND"
python3 -m http.server 3000 &
FRONTEND_PID=$!

echo ""
echo -e "${G}  ✓ Full stack running!${N}"
echo ""
echo -e "  ${C}Frontend:${N}  http://localhost:3000"
echo -e "  ${C}API docs:${N}  http://localhost:8765/docs"
echo -e "  ${C}Health:${N}    http://localhost:8765/health"
echo ""
echo "  Press Ctrl+C to stop all services."
echo ""

# Cleanup on exit
trap "echo ''; echo 'Stopping…'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit 0" INT TERM

wait
