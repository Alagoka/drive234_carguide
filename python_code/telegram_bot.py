import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes
)
from rag_engine import NigeriaAutoRAG

# ── CONFIG ────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger("TelegramBot")

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / "telegram.env")

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TELEGRAM_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN not found in telegram.env")

# ── LOAD RAG ENGINE ───────────────────────────────────────────────────────
logger.info("Loading RAG engine...")
rag = NigeriaAutoRAG()
logger.info("RAG engine ready.")

# ── WELCOME MESSAGE ───────────────────────────────────────────────────────
WELCOME_MESSAGE = """Welcome to the 234Drive & WatiNigeria AI Assistant!

I can help you with:
- Buying cars in Nigeria
- Car maintenance tips
- Repair advice
- Budget recommendations

Just ask me any car question. Example:
"What is the best car under 5 million naira?"
"My Toyota Camry is overheating, what should I check?"
"How often should I service my Honda Accord?"
"""

# ── COMMAND HANDLERS ──────────────────────────────────────────────────────
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command"""
    user_name = update.effective_user.first_name
    await update.message.reply_text(
        f"Hello {user_name}!\n\n{WELCOME_MESSAGE}"
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /help command"""
    await update.message.reply_text(WELCOME_MESSAGE)

async def about(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /about command"""
    await update.message.reply_text(
        "This AI assistant is trained on content from:\n\n"
        "234Drive - Car buying advice and Nigerian market pricing\n"
        "WatiNigeria - Car repair and maintenance tips\n\n"
        "Ask me anything about cars in Nigeria!"
    )

# ── MESSAGE HANDLER ───────────────────────────────────────────────────────
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle all incoming text messages"""
    user_message = update.message.text.strip()
    user_name    = update.effective_user.first_name
    chat_id      = update.effective_chat.id

    logger.info(f"Message from {user_name} ({chat_id}): {user_message[:60]}")

    # Message too short
    if len(user_message) < 5:
        await update.message.reply_text(
            "Please ask a full question about cars in Nigeria."
        )
        return

    # Show typing indicator
    await context.bot.send_chat_action(
        chat_id=chat_id,
        action="typing"
    )

    # Get AI answer
    try:
        result   = rag.ask(user_message, include_details=True)
        answer   = result["answer"]
        channels = result.get("metadata", {}).get("channels", [])

        # Add source credit
        if channels:
            source_line = " | ".join(channels)
            answer = f"{answer}\n\nSource: {source_line}"

        # Telegram message limit is 4096 chars
        if len(answer) > 4000:
            answer = answer[:3997] + "..."

        logger.info(f"Sending response to {user_name}: {answer[:80]}...")
        await update.message.reply_text(answer)

    except Exception as e:
        logger.error(f"Error processing message: {e}")
        await update.message.reply_text(
            "Sorry, I am having trouble right now. Please try again in a moment."
        )

# ── ERROR HANDLER ─────────────────────────────────────────────────────────
async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    logger.error(f"Update {update} caused error {context.error}")

# ── MAIN ──────────────────────────────────────────────────────────────────
def main():
    logger.info("Starting Telegram bot...")

    app = Application.builder().token(TELEGRAM_TOKEN).build()

    # Register command handlers
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("about", about))

    # Register message handler
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # Register error handler
    app.add_error_handler(error_handler)

    logger.info("Bot is running. Press Ctrl+C to stop.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()