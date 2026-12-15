import os
from pathlib import Path
import json
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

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

contextualize_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)
contextualize_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)
rewrite_chain = contextualize_prompt | llm | StrOutputParser()

qa_system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use only the following pieces of retrieved context to answer the question. "
    "If the answer is not in the context, say that you do not know. "
    "Do not use knowledge outside the context.\n\n{context}"
)
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)
qa_chain = qa_prompt | llm | StrOutputParser()


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


chat_history = []


def ask(question):
    if chat_history:
        standalone = rewrite_chain.invoke(
            {"chat_history": chat_history, "input": question}
        )
    else:
        standalone = question


    standalone = standalone.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        standalone = json.loads(standalone)["query"]
    except (json.JSONDecodeError, KeyError, TypeError):
        pass
    standalone = standalone.strip().strip('"')

    print("Standalone question used for search:", repr(standalone))    
    docs = retriever.invoke(standalone)
    context = format_docs(docs)
    answer = qa_chain.invoke(
        {"context": context, "chat_history": chat_history, "input": question}
    )
    print(f"\nQuestion: {question}")
    print(f"Standalone question used for search: {standalone}")
    print(f"Answer: {answer}")
    print("Sources:")
    for doc in docs:
        source = Path(doc.metadata.get("source", "")).name
        print(f"- {source}: {doc.page_content[:80]!r}")
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=answer))


ask("How does streaming show a reply word by word in Flutter?")
ask("And which widget rebuilds when a new value arrives?")
ask("How does the app call Gemini without a backend server?")
ask("What protects that call?")