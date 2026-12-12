import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

if not os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
    raise SystemExit("No Gemini API key found. Add GEMINI_API_KEY to the .env file in ai-backend.")

docs_dir = Path("rag_docs")
loader = DirectoryLoader(str(docs_dir), glob="**/*.txt", loader_cls=TextLoader)
docs = loader.load()
print(f"Loaded {len(docs)} documents")

if not docs:
    raise SystemExit("No documents found in rag_docs. Run rag_example.py first so the note files exist.")

spillter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = spillter.split_documents(docs)
print(f"Split into {len(chunks)} chunks")

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

sample = embeddings.embed_query("How does streaming work in Flutter?")
print(f"One piece of text becomes {len(sample)} numbers")

store_dir = Path("chroma_store")
if store_dir.exists():
    shutil.rmtree(store_dir)

vector_store = Chroma.from_documents(
    chunks,
    embeddings,
    collection_name="ai_notes",
    persist_directory=str(store_dir)
)

queries = [
    "How does streaming show a reply word by word in Flutter?",
    "How does the app call Gemini without a backend server?",
]

for querie in queries:
    print(f"\nQuestion: {querie}")
    results = vector_store.similarity_search_with_score(querie, k=2)
    for doc, score in results:
        source = Path(doc.metadata.get("source", "")).name
        print(f"score={score:.4f} source={source}: {doc.page_content[:120]!r}")
    print("Lower score = closer in meaning.") 


