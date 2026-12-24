from langchain_chroma import Chroma
from langchain_ollama import  OllamaEmbeddings
from config import *


embedder = OllamaEmbeddings(model=EMBER_MODEL)
chroma = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedder)

ask = "Сколько дней отпуска?"
rag_answer = chroma.similarity_search(ask, k=TOP_K)
prompt = f"""документы по теме: {rag_answer}"""
print(prompt)