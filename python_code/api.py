import os
import time
import logging
from pathlib import Path
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, Form, Response
from fastapi.responses import JSONResponse
from twilio.twiml.messaging_response import MessagingResponse
from dotenv import load_dotenv

from rag_engine import NigeriaAutoRAG

# ── CONFIG & LOGGING ──────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("NigeriaAutoAPI")

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

# ── RATE LIMITING ─────────────────────────────────────────────────────────
user_last_message = {}
RATE_LIMIT_SECONDS = 10

def is_rate_limited(phone_number: str) -> bool:
    now = time.time()
    if len(user_last_message) > 1000:
        user_last_message.clear()
    last = user_last_message.get(phone_number, 0)
    if now - last < RATE_LIMIT_SECONDS:
        return True
    user_last_message[phone_number] = now
    return False

# ── LIFESPAN — loads RAG engine ONCE on startup ───────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Nigeria Auto AI...")
    app.state.rag = NigeriaAutoRAG()
    logger.info("RAG engine ready. Server is live.")
    yield
    logger.info("Shutting down server.")
    app.state.rag = None

app = FastAPI(
    title="Nigeria Auto AI",
    version="3.0",
    lifespan=lifespan
)

# ── HELPERS ───────────────────────────────────────────────────────────────
def twilio_response(message: str) -> Response:
    twiml = MessagingResponse()
    twiml.message(message)
    return Response(content=str(twiml), media_type="application/xml")

GREETING_KEYWORDS = {
    "hi", "hello", "hey", "start", "help",
    "hy", "helo", "yo", "good morning",
    "good afternoon", "good evening"
}

WELCOME_MESSAGE = """Welcome to the 234Drive & WatiNigeria AI Assistant!

I can help you with:
- Buying cars in Nigeria
- Car maintenance tips
- Repair advice
- Budget recommendations

Just ask me any car question. Example:
"What is the best car under 5 million naira?"
"My Toyota Camry is overheating, what should I check?"
"How often should I service my Honda Accord?" """

# ── WHATSAPP WEBHOOK ──────────────────────────────────────────────────────
@app.post("/whatsapp/webhook")
async def whatsapp_webhook(
    From: str = Form(...),
    Body: str = Form(...)
):
    user_phone   = From
    user_message = Body.strip()
    msg_lower    = user_message.lower()

    logger.info(f"Message from {user_phone}: {user_message[:60]}")

    # 1. Greeting check
    msg_words = set(msg_lower.split())
    if not msg_words.isdisjoint(GREETING_KEYWORDS):
        return twilio_response(WELCOME_MESSAGE)

    # 2. Rate limit check
    if is_rate_limited(user_phone):
        return twilio_response(
            "Abeg wait small before your next question!"
        )

    # 3. Message length check
    if len(user_message) < 5:
        return twilio_response(
            "Please ask a full car question. Example: Which car is good for Lagos roads?"
        )

    # 4. Get AI answer
    try:
        result   = app.state.rag.ask(user_message, include_details=True)
        answer   = result["answer"]
        channels = result.get("metadata", {}).get("channels", [])

        if channels:
            source_tag = f"\n\nSource: {' | '.join(channels)}"
            if len(answer) + len(source_tag) < 1550:
                answer += source_tag

        logger.info(f"Response sent: {answer[:80]}...")
        return twilio_response(answer)

    except Exception as e:
        logger.error(f"Error: {e}")
        return twilio_response(
            "I am having engine trouble right now. Please try again in a moment."
        )

# ── REST API FOR TESTING ──────────────────────────────────────────────────
@app.post("/ask")
async def ask_question(request: Request):
    try:
        body     = await request.json()
        question = body.get("question", "").strip()

        if not question:
            return JSONResponse(
                {"error": "No question provided"}, status_code=400
            )

        if len(question) < 5:
            return JSONResponse(
                {"error": "Question too short"}, status_code=400
            )

        result = app.state.rag.ask(question, include_details=True)

        return JSONResponse({
            "question":   question,
            "answer":     result["answer"],
            "query_type": result["metadata"]["category"],
            "channels":   result["metadata"]["channels"],
            "sources":    result["metadata"]["sources"]
        })

    except Exception as e:
        logger.error(f"API error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

# ── HEALTH CHECK ──────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status":   "ok",
        "chunks":   app.state.rag.collection.count(),
        "model":    "llama-3.3-70b-versatile",
        "embedder": "all-MiniLM-L6-v2",
        "api":      "groq"
    }

@app.get("/")
def root():
    return {
        "message": "Nigeria Auto AI is running. POST to /ask to query."
    }

# ── RUN SERVER ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )