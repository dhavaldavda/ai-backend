from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()


class SummarizeRequest(BaseModel):
    text: str = Field(min_length=10, max_length=5000)
    max_sentences: int = Field(default=3, ge=1, le=10)


class SummarizeResponse(BaseModel):
    summary: str
    input_chars: int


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