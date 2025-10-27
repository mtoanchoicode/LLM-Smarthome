import ollama
import bs4

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from pathlib import Path
from langchain_core.documents import Document


SCRAPED_DATA_DIR = Path("/Users/macbook/Documents/LLM_SM/model/smarthome_data/smarthome_wiki")  # Adjust path if needed

# 1️⃣ Load Data from Scraped Markdown Files
def load_scraped_articles():
    """Load all Markdown files from the scraped data directory."""
    docs = []
    
    if not SCRAPED_DATA_DIR.exists():
        print("Scraped data directory does not exist. Run the scraper first.")
        return []

    for file in SCRAPED_DATA_DIR.glob("article_smarthome_wiki_*.md"):
        with open(file, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                docs.append(Document(page_content=content))
    
    print(f"Loaded {len(docs)} scraped articles.")
    return docs

# Fetch articles
docs = load_scraped_articles()
if not docs:
    exit()  # Stop execution if no data is available
text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
splits = text_splitter.split_documents(docs)

# 2. Create Ollama embeddings and vector store
embeddings = OllamaEmbeddings(model="llama3")

vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)  # Assuming 'splits' is defined elsewhere

# 3. Call Ollama Llama3 model
def ollama_llm(question, context):
    formatted_prompt = f"Question: {question}\n\nContext: {context}"
    response = ollama.chat(model='llama3', messages=[{'role': 'user', 'content': formatted_prompt}])
    return response['message']['content']

# 4. RAG Setup
retriever = vectorstore.as_retriever()

def combine_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
def rag_chain(question):
    retrieved_docs = retriever.invoke(question)
    formatted_context = combine_docs(retrieved_docs)
    return ollama_llm(question, formatted_context)

# 5. Use the RAG App
result = rag_chain("What is Task Decomposition?")
print(result)
