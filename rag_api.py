import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pydantic import BaseModel, Field

load_dotenv()

if not os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
    raise SystemExit("No Gemini API key found. Add GEMINI_API_KEY to the .env file in ai-backend.")

store_dir = Path("chroma_store")
if not store_dir.exists():
    raise SystemExit("No chroma_store folder found. Run embed_search.py first so the index exists.")


embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vector_store = Chroma(
    collection_name="ai_notes",
    embedding_function=embeddings,
    persist_directory=str(store_dir),
)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use only the following pieces of retrieved context to answer the question. "
    "If the answer is not in the context, say that you do not know. "
    "Do not use knowledge outside the context.\n\n{context}"
)
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)
chain = prompt | llm | StrOutputParser()


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


app = FastAPI(title="RAG API")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class Source(BaseModel):
    source: str
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/ask_docs", response_model=AskResponse)
def ask_docs(request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    try:
        docs = retriever.invoke(question)
        answer = chain.invoke({"context": format_docs(docs), "input": question})
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="RAG service failed. Please try again.",
        ) from exc

    return AskResponse(
        answer=answer,
        sources=[
            Source(
                source=Path(doc.metadata.get("source", "")).name,
                text=doc.page_content,
            )
            for doc in docs
        ],
    )