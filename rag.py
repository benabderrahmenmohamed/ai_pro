import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from openai import OpenAI

# -----------------------------
# 1. LOAD PDF
# -----------------------------
loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()

# -----------------------------
# 2. CHUNKING
# -----------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

# -----------------------------
# 3. EMBEDDINGS MODEL
# -----------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------
# 4. VECTOR DATABASE (CHROMA)
# -----------------------------
db = Chroma.from_documents(
    chunks,
    embedding_model,
    persist_directory="db"
)

# -----------------------------
# 5. USER QUESTION
# -----------------------------
query = "what are the most important points of the prompt engineering "

# -----------------------------
# 6. RETRIEVAL
# -----------------------------
results = db.similarity_search(query, k=3)

context = "\n\n".join([r.page_content for r in results])

# -----------------------------
# 7. GROQ CLIENT (SAFE)
# -----------------------------
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# -----------------------------
# 8. PROMPT
# -----------------------------
prompt = f"""
You are a helpful assistant.
Answer ONLY using the context below.

Context:
{context}

Question:
{query}
"""

# -----------------------------
# 9. LLM RESPONSE
# -----------------------------
response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[
        {"role": "user", "content": prompt}
    ]
)

# -----------------------------
# 10. OUTPUT
# -----------------------------
print("\nFINAL ANSWER:\n")
print(response.choices[0].message.content)