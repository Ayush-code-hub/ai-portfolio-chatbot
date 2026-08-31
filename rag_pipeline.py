import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

def create_knowledge_base():
    # 1. Load your resume
    loader = PyPDFLoader("docs/Ayush_Kashyap_cv.pdf")
    documents = loader.load()
    
    # 2. Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)
    
    # 3. Embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 4. Store in FAISS
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local("faiss_index")
    return vector_store

def get_vector_store():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # FIX: If faiss_index does not exist on the server, create it automatically!
    if not os.path.exists("faiss_index"):
        return create_knowledge_base()
        
    return FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

if __name__ == "__main__":
    create_knowledge_base()
    print("Free knowledge base created successfully!")