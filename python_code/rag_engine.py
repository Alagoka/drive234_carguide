import os
import logging

# Force offline mode — model already cached locally
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path
from typing import Dict, List, Tuple

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

# ── SETUP LOGGING ──────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("NigeriaAutoRAG")

# ── CONFIGURATION ───────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"

load_dotenv(dotenv_path=BASE_DIR / ".env")

# ── CONSTANTS & MAPPINGS ────────────────────────────────────────────────────
CATEGORIES = {
    "buying": [
        "buy", "buying", "best car", "recommend", "budget", "price",
        "million", "tokunbo", "foreign used", "naira", "affordable",
        "cheap", "which car", "worth it", "compare", "under"
    ],
    "repair": [
        "fix", "repair", "spoil", "fault", "noise", "vibration", "leak",
        "overheat", "engine", "gear", "mechanic", "diagnose", "fail",
        "warning light", "brake", "suspension", "issue", "problem"
    ],
    "maintenance": [
        "maintain", "maintenance", "service", "oil change", "filter",
        "tyre", "tire", "battery", "mileage", "how often", "when to",
        "spark plug", "timing belt", "fluid", "kilometre", "interval"
    ]
}

CHANNEL_MAP = {
    "buying":      "234Drive",
    "repair":      "WatiNigeria",
    "maintenance": "WatiNigeria"
}

EXPANSIONS = {
    "5 million": "affordable cars 5 million naira Nigeria tokunbo budget",
    "3 million": "cheap reliable cars 3 million naira Nigeria budget",
    "10 million": "clean tokunbo cars 10 million naira Nigeria reliable",
    "1 million": "cheapest cars 1 million naira Nigeria budget",
    "7 million": "best cars 7 million naira Nigeria tokunbo value",
    "15 million": "best cars 15 million naira Nigeria SUV tokunbo",
    "20 million": "best cars 20 million naira Nigeria SUV tokunbo",
    "overheat": "engine overheating radiator cooling system thermostat repair",
    "noise": "suspension noise engine knocking sound vibration repair",
    "gear": "transmission problems gear shifting issues repair Nigeria",
    "toyota": "Toyota Corolla Camry Highlander Venza reliability Nigeria",
    "lexus": "Lexus RX350 ES350 maintenance cost Nigeria",
    "honda": "Honda Accord Civic CRV maintenance issues Nigeria",
    "hyundai": "Hyundai Elantra Sonata Santa Fe Nigeria",
    "mercedes": "Mercedes Benz C300 E400 GLK Nigeria maintenance",
    "flooded": "flooded cars auction salvage title problems Nigeria avoid",
    "tokunbo": "foreign used tokunbo cars buying guide Nigeria",
    "suv": "SUV cars Nigeria roads reliable tokunbo",
    "ride hailing": "ride hailing uber bolt cars Nigeria affordable fuel efficient",
    "fuel": "fuel efficient cars Nigeria petrol consumption economy",
}

# ── RAG ENGINE ────────────────────────────────────────────────────────────
class NigeriaAutoRAG:
    def __init__(self):
        logger.info("Initializing Nigeria Auto AI Engine...")

        # 1. Load Embedder from local cache only
        try:
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Embedder loaded from local cache.")
        except Exception as e:
            logger.error(f"Embedder Error: {e}")
            raise

        # 2. ChromaDB Setup
        try:
            self.db_client  = chromadb.PersistentClient(path=str(CHROMA_DIR))
            self.collection = self.db_client.get_collection("nigeria_auto_knowledge")
            logger.info(f"Connected to ChromaDB. Count: {self.collection.count()} chunks.")
        except Exception as e:
            logger.error(f"Database Connection Error: {e}")
            raise

        # 3. Groq Client
        groq_key = os.getenv("GROQ_API_KEY")
        if not groq_key:
            raise ValueError("GROQ_API_KEY not found in .env file")
        self.groq_client = Groq(api_key=groq_key)
        logger.info("Groq client initialized successfully.")
        logger.info("Nigeria Auto AI Engine ready.")

    def _get_category(self, query: str) -> str:
        q = query.lower()
        counts = {
            cat: sum(1 for word in words if word in q)
            for cat, words in CATEGORIES.items()
        }
        winner = max(counts, key=counts.get)
        return winner if counts[winner] > 0 else "general"

    def _expand_query(self, query: str) -> str:
        q = query.lower()
        active = [text for key, text in EXPANSIONS.items() if key in q]
        return f"{query} {' '.join(active)}".strip()

    def retrieve(self, query: str, n_results: int = 5) -> Tuple[List[str], List[dict], str]:
        category       = self._get_category(query)
        expanded_query = self._expand_query(query)
        target_channel = CHANNEL_MAP.get(category)
        query_vector   = self.embedder.encode(expanded_query).tolist()

        if target_channel:
            res_a = self.collection.query(
                query_embeddings=[query_vector],
                n_results=3,
                where={"source_channel": target_channel}
            )
            res_b = self.collection.query(
                query_embeddings=[query_vector],
                n_results=2,
                where={"source_channel": {"$ne": target_channel}}
            )
            docs  = (res_a["documents"][0] or []) + (res_b["documents"][0] or [])
            metas = (res_a["metadatas"][0] or []) + (res_b["metadatas"][0] or [])
        else:
            results = self.collection.query(
                query_embeddings=[query_vector],
                n_results=n_results
            )
            docs  = results["documents"][0]
            metas = results["metadatas"][0]

        return docs, metas, category

    def build_prompt(self, query: str, docs: List[str], metas: List[dict], category: str) -> str:
        context_block    = "\n---\n".join(docs)
        sources          = {m.get("source_channel", "Auto Expert") for m in metas if m}
        source_signature = f"[{' | '.join(sorted(sources))}]"

        focus = {
            "buying":      "Focus on budget, value for money, and Nigerian market prices in Naira.",
            "repair":      "Focus on repair steps, likely causes, and cost to fix in Nigeria.",
            "maintenance": "Focus on maintenance intervals, what to check, and local part availability.",
            "general":     "Give a well-rounded answer covering buying, maintenance, or repair."
        }.get(category, "")

        return f"""You are a professional Nigerian Automotive Consultant trained on content from 234Drive and WatiNigeria YouTube channels.

{focus}

KNOWLEDGE BASE:
{context_block}

USER QUESTION: {query}
CATEGORY: {category.upper()}

STRICT INSTRUCTIONS:
1. Answer using ONLY the knowledge base above
2. If the knowledge base does not cover the question say: I don't have enough data on that yet, but I can help with general advice
3. Use Nigerian context: mention Naira prices, bad roads, Tokunbo, local mechanics
4. Plain text only, no bold, no bullet points, no markdown symbols
5. Keep answer under 200 words for WhatsApp readability
6. End your answer with this exact tag: {source_signature}

ANSWER:"""

    def ask(self, query: str, include_details: bool = False) -> Dict:
        try:
            docs, metas, category = self.retrieve(query)

            if not docs:
                return {
                    "answer": "Oga, I could not find specific data for that question. Try asking about a specific car brand or repair issue.",
                    "metadata": {"category": "general", "sources": [], "channels": []}
                }

            prompt = self.build_prompt(query, docs, metas, category)

            response = self.groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.3
            )

            clean_answer = response.choices[0].message.content
            clean_answer = clean_answer.replace("*", "").replace("#", "").strip()

            metadata = {
                "category": category,
                "sources":  list(set(m.get("source_title", "N/A") for m in metas)),
                "channels": list(set(m.get("source_channel", "N/A") for m in metas))
            }

            if include_details:
                return {
                    "answer":   clean_answer,
                    "metadata": metadata
                }
            return {"answer": clean_answer}

        except Exception as e:
            logger.error(f"RAG Execution Error: {e}")
            return {
                "answer": "I am experiencing a connection issue right now. Please try again in a moment.",
                "metadata": {"category": "error", "sources": [], "channels": []}
            }


# ── TEST ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    engine = NigeriaAutoRAG()

    test_questions = [
        "What is the best car to buy in Nigeria under 5 million naira?",
        "My Honda Accord is overheating, what should I check?",
        "How often should I service my Toyota Camry in Nigeria?",
        "Is the Lexus RX350 a good buy in Nigeria?",
        "Is it okay to buy a flooded Lexus in Nigeria?"
    ]

    for question in test_questions:
        print(f"\nQUERY: {question}")
        print("-" * 40)
        result = engine.ask(question, include_details=True)
        print(f"CATEGORY : {result.get('metadata', {}).get('category', 'N/A')}")
        print(f"CHANNELS : {result.get('metadata', {}).get('channels', 'N/A')}")
        print(f"RESPONSE :\n{result['answer']}")
        print()