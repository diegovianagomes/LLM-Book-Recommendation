import pandas as pd
import os
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

print("Iniciando a criação do índice...")

load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")


books = pd.read_csv("books_cleaned.csv")
books["description"].fillna("", inplace=True)

filtro = ~books['description'].str.contains("reproduction of the original artefact", na=False)
livros_limpos = books[filtro]
print(f"Número de livros após limpeza: {len(livros_limpos)}")

livros_limpos["tagged_description"] = livros_limpos["isbn13"].astype(str) + " " + livros_limpos["description"]

documents = [Document(page_content=row) for row in livros_limpos["tagged_description"]]

embeddings_model = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=google_api_key
)

db_books = Chroma.from_documents(
    documents=documents,
    embedding=embeddings_model,
    persist_directory="./chroma_db"
)

print("✅ SUCESSO: Índice Chroma criado e salvo na pasta 'chroma_db'.")