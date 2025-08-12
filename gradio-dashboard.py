import gradio as gr
import pandas as pd
import os
from dotenv import load_dotenv
from transformers import pipeline

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

print("Carregando modelos e dados... Por favor, aguarde.")

load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

books_df = pd.read_csv("books_cleaned.csv")

pipe_classificacao = pipeline("zero-shot-classification",
                              model="valhalla/distilbart-mnli-12-1")

embeddings_model = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=google_api_key
)

db_books = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings_model
)

print("✅ Modelos e dados carregados com sucesso. Aplicação pronta.")


def classify_text(text):
    fiction_categories = ["Fiction", "Nonfiction"]

    result = pipe_classificacao(text, candidate_labels=fiction_categories)
    return {result['labels'][i]: result['scores'][i] for i in range(len(result['labels']))}

def find_similar_books(query):
    docs = db_books.similarity_search(query, k=5)

    results_list = []
    for doc in docs:
        try:
            isbn = int(doc.page_content.split()[0].strip('"'))
            book_info = books_df[books_df["isbn13"] == isbn].iloc[0]
            results_list.append({
                "Título": book_info["title"],
                "Autor": book_info["authors"],
                "Ano": book_info["published_year"],
                "Avaliação": book_info["average_rating"]
            })
        except (ValueError, IndexError):
            continue

    return pd.DataFrame(results_list)


with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 📚 Dashboard de Exploração de Livros")

    with gr.Tab("Classificador de Ficção"):
        with gr.Row():
            classify_input = gr.Textbox(label="Texto para Classificar", lines=5)
            classify_output = gr.Label(label="Resultado")
        classify_button = gr.Button("Classificar")

    with gr.Tab("Recomendador de Livros"):
        with gr.Row():
            recommend_input = gr.Textbox(label="O que você gostaria de ler?", lines=2)
            recommend_output = gr.DataFrame(label="Livros Recomendados")
        recommend_button = gr.Button("Recomendar")

    classify_button.click(fn=classify_text, inputs=classify_input, outputs=classify_output)
    recommend_button.click(fn=find_similar_books, inputs=recommend_input, outputs=recommend_output)

demo.launch(share=True, inbrowser=True)