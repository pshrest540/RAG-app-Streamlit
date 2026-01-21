
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma 
from langchain_ollama import OllamaEmbeddings
# 1. Update this to your file's name!
FILE_NAME = "resume_Pranav Shrestha_2.pdf" 

if os.path.exists(FILE_NAME):
    loader = PyPDFLoader(FILE_NAME)
    pages = loader.load()
    
    # We break the PDF into 1000-character pieces
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(pages)

    # 2. This turns the text into "math" for searching
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=OllamaEmbeddings(model="mxbai-embed-large"),
        persist_directory="./chroma_db"
    )
    print(f"✅ Success! Created {len(chunks)} chunks in ./chroma_db")
else:
    print(f"❌ Error: {FILE_NAME} not found.")