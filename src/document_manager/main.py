from dotenv import load_dotenv
import os
from pathlib import Path
from fastapi import FastAPI
from starlette.responses import FileResponse
from document_manager.router import router as main_router
from document_manager.LLM.open_router import OpenRouter
from document_manager.db import get_connection, init_db

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL")

STATIC_DIR = Path(__file__).parent / "static"

print("worked/")
app = FastAPI()


def load_system_prompt():
    try:
        with open("src/document_manager/prompts/system_prompt.md", "r") as f:
            return f.read()
    except FileNotFoundError:
        return None


system_prompt = load_system_prompt()

if not OPENROUTER_API_KEY:
    raise ValueError("There is no API key for OpenRouter.")

ai = OpenRouter(
    api_key=OPENROUTER_API_KEY,
    system_prompt=system_prompt,
    base_url=OPENROUTER_BASE_URL,
    model=DEFAULT_MODEL,
)

db = get_connection()
init_db(db)

app.state.ai = ai
app.state.db = db
app.include_router(main_router)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
