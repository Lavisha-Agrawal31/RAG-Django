import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document
from langchain.vectorstores import Chroma
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.llms import HuggingFaceHub
from langchain.chains.question_answering import load_qa_chain

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def chunk_text(text, max_tokens=500):
    import textwrap
    # Simple chunking by character count (approximate token control)
    chunks = textwrap.wrap(text, max_tokens)
    return chunks

def embed_chunks(chunks):
    model = SentenceTransformer('all-MiniLM-L6-v2')  # Lightweight and fast
    embeddings = model.encode(chunks)
    return embeddings

def store_chunks_in_chroma(chunks, paper_title):
    # Convert chunks to LangChain Documents
    docs = [Document(page_content=chunk, metadata={"source": paper_title}) for chunk in chunks]

    # Use HuggingFace embeddings (or OpenAI if preferred)
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Create Chroma DB
    db = Chroma.from_documents(docs, embedding_model, persist_directory=f"chroma_db/{paper_title}")
    db.persist()
    return db

def retrieve_relevant_chunks(query, paper_title, k=4):
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma(persist_directory=f"chroma_db/{paper_title}", embedding_function=embedding_model)
    retriever = db.as_retriever(search_kwargs={"k": k})
    results = retriever.get_relevant_documents(query)
    return results


