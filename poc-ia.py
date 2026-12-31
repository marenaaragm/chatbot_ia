import os
import requests
from bs4 import BeautifulSoup

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate

from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, OllamaLLM

# =========================
# CONFIGURAÇÕES
# =========================
URL_ALVO = "https://docs.python.org/3/tutorial/classes.html"
FAISS_INDEX = "faiss_index_python_docs"
MODELO = "llama3.2:1b"

# =========================
# FASE 1 — EXTRAÇÃO HTML
# =========================
def fase_1_extracao_html():
    print("\n[1/3] Extraindo dados da documentação do Python...")

    response = requests.get(
        URL_ALVO,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # remove ruído
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()

    main = soup.find("div", {"role": "main"})
    texto = main.get_text(separator=" ", strip=True)

    return texto


# =========================
# FASE 2 — INDEXAÇÃO
# =========================
def fase_2_indexacao(texto):
    print("[2/3] Criando base FAISS...")

    # Ajuste crítico para reduzir CPU
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=100
    )

    partes = splitter.split_text(texto)
    docs = [Document(page_content=p) for p in partes]

    embeddings = OllamaEmbeddings(model=MODELO)
    vector_db = FAISS.from_documents(docs, embeddings)

    os.makedirs(FAISS_INDEX, exist_ok=True)
    vector_db.save_local(FAISS_INDEX)

    print(f"Base salva em: {FAISS_INDEX}")
    return vector_db


# =========================
# FASE 3 — CHAT (RAG)
# =========================
def fase_3_chat(vector_db):
    print("[3/3] Chatbot pronto. Digite 'sair' para encerrar.\n")

    llm = OllamaLLM(model=MODELO)

    # Recuperação mais ampla
    retriever = vector_db.as_retriever(
        search_kwargs={"k": 6}
    )

    # Prompt ajustado para modelo pequeno
    prompt = PromptTemplate(
        input_variables=["contexto", "pergunta"],
        template="""
Você é um assistente técnico.
Com base no contexto abaixo, responda a pergunta de forma clara e objetiva.
Se o conceito estiver descrito indiretamente, explique com suas próprias palavras,
sem inventar informações que não estejam apoiadas no texto.

Contexto:
{contexto}

Pergunta:
{pergunta}

Resposta:
"""
    )

    while True:
        pergunta = input("\nPergunta: ").strip()
        if pergunta.lower() in ("sair", "exit"):
            break

        print("Pensando...")

        docs = retriever.invoke(pergunta)
        contexto = "\n\n".join(d.page_content for d in docs)

        resposta = llm.invoke(
            prompt.format(
                contexto=contexto,
                pergunta=pergunta
            )
        )

        print(f"\nIA: {resposta}\n")


# =========================
# MAIN
# =========================
if __name__ == "__main__":

    if not os.path.isdir(FAISS_INDEX):
        texto = fase_1_extracao_html()
        db = fase_2_indexacao(texto)
    else:
        print("[AVISO] Carregando base existente...")
        embeddings = OllamaEmbeddings(model=MODELO)
        db = FAISS.load_local(
            FAISS_INDEX,
            embeddings,
            allow_dangerous_deserialization=True
        )

    fase_3_chat(db)