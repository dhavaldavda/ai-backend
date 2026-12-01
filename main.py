import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from google import genai
from google.genai import types

SYSTEM_PROMPT = "You are a helpful assistant. Answer clearly and concisely, in plain English."

load_dotenv()

app = FastAPI()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

class SummarizeRequest(BaseModel):
    text: str = Field(min_length=10, max_length=5000)
    max_sentences: int = Field(default=3, ge=1, le=10)


class SummarizeResponse(BaseModel):
    summary: str
    input_chars: int

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)

class ChatResponse(BaseModel):
    reply: str    


@app.get("/")
def root():
    return {"message": "Hello from ai-backend"}


@app.post("/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest):
    # Day 3 will call Gemini here. Today: a stub that echoes.
    words = req.text.split()[:40]
    return {
        "summary": " ".join(words) + ("…" if len(words) == 40 else ""),
        "input_chars": len(req.text),
    }

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if client is None:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not set. Add it to the .env file and restart the server.",
        )
    try:

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=req.message,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT
            )
        )

        return {"reply": response.text or "(no reply returned)"}   

    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini call failed: {e}")
    
