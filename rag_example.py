from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

docs_dir = Path("rag_docs")
docs_dir.mkdir(exist_ok=True)

notes = {
    "flutter_notes.txt": """Flutter builds user interfaces from widgets. A widget describes what its view should look like given its current configuration and state. When state changes, Flutter rebuilds only the widgets that depend on that state, and the framework compares the new widget tree with the old one to update the screen efficiently.

Streaming in Flutter uses a Stream and a StreamBuilder. The stream emits values over time, and the StreamBuilder rebuilds its child whenever a new value arrives. In Week 2 Day 4, a streamed Gemini reply was shown this way, with each new chunk of text appended to the reply on screen as it arrived.

State management keeps data and the screen in sync. A StatefulWidget holds mutable state in its State object, and setState tells Flutter to rebuild. For larger apps, a bloc or provider holds the state outside the widget, so many screens can read the same data without passing it down by hand.""",
    "gemini_notes.txt": """Firebase AI Logic lets a Flutter app call Gemini directly, with no backend server and no API key in the app code. The app is registered with Firebase, App Check protects the call, and the model name is given when the generative model is created.

Function calling lets the model ask for data it does not have. The app declares each tool with a name, a description, and a schema for its arguments. The model replies with a function call, the app runs the matching Dart function, and the result is sent back so the model can write its final answer.

In Week 2 Day 5, two fake tools were proved in Dart: get_weather and find_restaurants. The weather card showed Ahmedabad at 29 degrees and Sunny and dry, and the restaurant cards showed Agashiye at 4.7 and Gordhan Thal at 4.6. The final reply was streamed word by word after the tool turns finished.""",
}

for name, text in notes.items():
    (docs_dir / name).write_text(text,encoding="utf-8")

loader = DirectoryLoader(
    str(docs_dir),
    glob="**/*.txt",
    loader_cls=TextLoader
)

docs = loader.load()

print(f"Loaded {len(docs)} documents:")
for doc in docs:
    print(f" {doc.metadata.get("source")}: {len(doc.page_content)} chars")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)

print(f"\n Split into {len(chunks)} chunks")
for i, chunk in enumerate(chunks):
    print(f"Chunks {i} ({len(chunk.page_content)} chars), source = {chunk.metadata.get("source")}:")


if len(chunks) > 1:
    print("\nOverlap check:")
    print(repr(chunks[0].page_content[-50:]))
    print(repr(chunks[1].page_content[:50]))
