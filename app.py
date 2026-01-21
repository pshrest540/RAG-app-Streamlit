import streamlit as st
import os
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.callbacks import get_openai_callback
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.chains.summarize import load_summarize_chain
# 1. Page Configuration
st.set_page_config(page_title="Advanced RAG Assistant", page_icon="🧠", layout="wide")
st.title("🧠 Precision PDF Assistant")

# Securely Load Gemini Key
if "GOOGLE_API_KEY" in st.secrets:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
else:
    st.error("Please add GOOGLE_API_KEY to your .streamlit/secrets.toml file.")
    st.stop()

# 2. Sidebar Settings & Utilities
with st.sidebar:
    st.title("⚙️ Settings")
    model_choice = st.radio("Select Model Brain:", ("Ollama (Local)", "Gemini (Cloud)"))
    
    st.divider()
    use_compression = st.toggle("Enable Contextual Compression", value=True, help="Uses a second pass to 'clean' chunks of irrelevant info.")
    
    # Reset Button: Clears chat history and the index to start fresh
    if st.button("🗑️ Reset Chat & Index"):
        for key in ["messages", "qa_chain"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

# 3. Model & Embedding Initialization
# Note: Using 'mxbai-embed-large' locally keeps your 'memory' costs at $0
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

if model_choice == "Ollama (Local)":
    llm = ChatOllama(model="llama3.2", num_ctx=8192)
else:
    # 'gemini-flash-latest' points to the fastest, cheapest stable Gemini model
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)

# 4. File Upload & Indexing
uploaded_file = st.file_uploader("📂 Upload PDF Document", type="pdf")

if uploaded_file:
    if "qa_chain" not in st.session_state:
        # Save temp file for the loader
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        with st.spinner("Indexing document with structural awareness..."):
            loader = PyPDFLoader("temp.pdf")
            data = loader.load()
            
            # Structural splitting (1200 char chunks with overlap for context continuity)
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1200, 
                chunk_overlap=250,
                separators=["\n\n", "\n", " ", "","?","!",".",","]
            )
            chunks = text_splitter.split_documents(data)

            # Build Local Vector Store
            vector_db = Chroma.from_documents(documents=chunks, embedding=embeddings)
            retriever = vector_db.as_retriever(search_kwargs={"k": 5})

            if use_compression:
                compressor = LLMChainExtractor.from_llm(llm)
                final_retriever = ContextualCompressionRetriever(
                    base_compressor=compressor, base_retriever=retriever
                )
            else:
                final_retriever = retriever
            # Create & Persist the QA Chain
            st.session_state.qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=final_retriever,
                return_source_documents=True
            )
            
            # Safe cleanup of temp file
            if os.path.exists("temp.pdf"):
                os.remove("temp.pdf")
                
            st.success("✅ Indexing complete. Assistant is ready.")

# 5. Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display persistent message history
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("🔍 Retrieved Sources"):
                for doc in msg["sources"]:
                    st.caption(f"Page {doc.metadata.get('page', '?')}")
                    st.info(doc.page_content)

# New Message Logic
if prompt := st.chat_input("Ask about your PDF content..."):
    # Check if index exists before attempting to chat
    if "qa_chain" not in st.session_state:
        st.warning("⚠️ Please upload a PDF first.")
    else:
        # Add user message to UI and history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing document..."):
                # CALLBACK: This is the ONLY way to get exact Gemini/OpenAI token counts in RAG
                with get_openai_callback() as cb:
                    response = st.session_state.qa_chain.invoke(prompt)
                    result = response["result"]
                    source_docs = response["source_documents"]
                    with st.expander("🔍 Retrieved Source Chunks"):
                        for i, doc in enumerate(source_docs):
                            st.markdown(f"**Chunk {i+1} (Page {doc.metadata.get('page', 'N/A')}):**")
                            st.info(doc.page_content)
                    
                    # Prepare usage metadata
                    if model_choice == "Gemini (Cloud)":
                        usage_stats = {
                            "Model": "Gemini 2.5 Flash",
                            "Prompt Tokens": cb.prompt_tokens,
                            "Completion Tokens": cb.completion_tokens,
                            "Total Tokens": cb.total_tokens,
                            "Estimated Cost (USD)": f"${cb.total_cost:.5f}"
                        }
                    else:
                        usage_stats = {
                            "Model": "Ollama (Llama 3.2)",
                            "Cost": "$0.00 (Local Hardware)",
                            "Tokens": "Unlimited"
                        }

                # Display Result
                st.markdown(result)
                with st.expander("📊 Usage Details"):
                    st.json(usage_stats)

                # Save assistant message to history
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": result,
                    "usage": usage_stats,
                    "sources": source_docs
                })