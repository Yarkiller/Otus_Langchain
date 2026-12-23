from pathlib import Path
from config import *
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from pypdf import PdfReader
import shutil

shutil.rmtree(CHROMA_DIR, ignore_errors=True)

embeddings = OllamaEmbeddings(model=EMBER_MODEL)
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
chroma = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings )

docs = []

def load_file(path: Path) -> list[Document]:
    if path.suffix == ".pdf":
        reader = PdfReader(path)
        return [
            Document(page_content=page.extract_text() or "",
                     metadata={"source": str(path), "page": i})
            for i, page in enumerate(reader.pages)
        ]
    return [Document(page_content=path.read_text(encoding="utf-8"),
                     metadata={"source": str(path)})]

for file in Path(DOCS_DIR).iterdir():
    docs += load_file(file)

chunks = splitter.split_documents(docs)
chroma.add_documents(chunks)

print(len(chunks))
print(len(docs))
print(len(chroma.get()["ids"]))