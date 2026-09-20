# Nigeria Auto AI Assistant — NigeriaCarGuidebot

A conversational AI assistant that answers car-related questions for Nigerians.
Built on real content from two popular Nigerian automotive YouTube channels —
234Drive and WatiNigeria — covering car buying advice, maintenance tips, and
repair guidance tailored to Nigerian roads, budgets, and conditions.

Live demo on Telegram: @NigeriaCarGuidebot

---

## What This Project Does

Most car advice online is written for Western markets. Prices are in dollars,
recommendations assume highways and reliable fuel, and nobody mentions Tokunbo
or Ladipo market. This project fixes that.

The assistant knows:
- Which cars are worth buying at different Naira price points
- What repairs commonly fail on Nigerian roads and how much they cost locally
- How often to service specific car models given Nigerian fuel quality and road conditions
- What dealers hide when selling used cars in Nigeria
- Which cars are reliable for Lagos and Abuja traffic

---

## How It Was Built

The knowledge base comes entirely from transcribed YouTube videos. I downloaded
audio from 60 videos across both channels, transcribed them using OpenAI Whisper
running locally on CPU, then split the transcripts into chunks and stored them
in a ChromaDB vector database.

When a user asks a question, the system finds the most relevant chunks from the
knowledge base and passes them to a language model along with the question.
The model answers using only that retrieved content, which keeps responses
grounded in actual Nigerian automotive experience rather than generic AI output.

This approach is called Retrieval Augmented Generation (RAG).

---

## Tech Stack

| Component | Tool |
|---|---|
| Transcription | OpenAI Whisper (base model, CPU) |
| Vector database | ChromaDB |
| Embeddings | sentence-transformers all-MiniLM-L6-v2 |
| Language model | Llama 3.3 70B via Groq API |
| Backend API | FastAPI + Uvicorn |
| Bot interface | Telegram Bot API |
| Data collection | yt-dlp |

---

## Project Structure

drive234ai_project/
├── rag_engine.py          # Core RAG logic — retrieval, prompting, Groq API
├── api.py                 # FastAPI backend with WhatsApp webhook support
├── telegram_bot.py        # Telegram bot interface
├── chunk_and_embed.py     # Processes transcripts into ChromaDB
├── transcribe_offline.py  # Whisper transcription pipeline
├── download_audio.py      # Audio downloader using yt-dlp
├── get_videos.py          # Fetches video lists from YouTube channels
├── filter_videos.py       # Selects most relevant videos by keyword scoring
├── data/
│   ├── raw/               # Video metadata and selection lists
│   ├── transcripts/       # 60 JSON transcript files
│   └── processed/         # Chunked knowledge base
└── chroma_db/             # Persistent vector database

---

## Data Sources

**234Drive** (@234Drive on YouTube)
Focus: Car buying advice, Nigerian market pricing, ownership cost breakdowns,
new and Tokunbo car reviews tailored to Nigerian buyers.

**WatiNigeria** (@watinigeria on YouTube)
Focus: Car repair tips, maintenance guides, common faults on Nigerian roads,
practical mechanical advice for everyday Nigerian car owners.

Combined: 60 videos, approximately 357 knowledge chunks stored in ChromaDB.

---

## Knowledge Base Coverage

The assistant covers a wide range of topics including:

- Budget car recommendations from 1 million to 100 million Naira
- True ownership costs for popular models such as Toyota Camry, Lexus RX350,
  Honda Accord, Mercedes C300, and more
- Common problems with specific models on Nigerian roads
- Maintenance intervals adapted for Nigerian fuel quality and road conditions
- What to inspect before buying a Tokunbo car
- Red flags car dealers hide during sales
- Cheaper alternatives to popular but expensive models
- Cars suitable for ride-hailing services like Uber and Bolt in Nigeria

---

## Query Routing

The system automatically classifies each question into one of three categories
and routes it to the most relevant channel:

- Buying questions — prioritises 234Drive content
- Repair questions — prioritises WatiNigeria content
- Maintenance questions — prioritises WatiNigeria content
- General questions — searches both channels equally

---

## Running Locally

### Requirements
- Python 3.10
- Conda environment with dependencies installed
- Groq API key (free at console.groq.com)
- Telegram Bot token (free via @BotFather on Telegram)

### Setup

```bash
conda create -n drive234ai python=3.10 -y
conda activate drive234ai
pip install -r requirements.txt
```

Create a `.env` file:

### Run the Telegram bot

```bash
python telegram_bot.py
```

### Run the FastAPI backend

```bash
python api.py
```

---

## Limitations

The assistant only knows what is in the 60 transcribed videos. If a user asks
about a car model or topic not covered in those videos, it will say so honestly
rather than making something up. The knowledge base can be expanded by
transcribing more videos and re-running the embedding pipeline.

Groq free tier has rate limits. Under heavy usage the bot may ask users to
wait a few seconds between questions.

---

## Author

Built by Wilcox Alagoka as a practical AI engineering project demonstrating
end-to-end RAG system development, from raw YouTube content to a deployed
conversational assistant.

Skills demonstrated: data collection and transcription pipelines, vector
database design, retrieval augmented generation, API development, bot
deployment, and AI system design for low-resource environments.

Live demo on Telegram: @NigeriaCarGuidebot