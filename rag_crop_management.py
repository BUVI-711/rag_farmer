import os
import pickle
import streamlit as st
from langchain.vectorstores import FAISS
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI

# Set OpenAI API key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("Please set your OPENAI_API_KEY environment variable.")
    st.stop()

# Load FAISS index if exists
if os.path.exists("faiss_index.pkl"):
    with open("faiss_index.pkl", "rb") as f:
        vector_store = pickle.load(f)
else:
    # Load PDF and create index if not exists
    loader = PyPDFLoader("farmer_annual_report.pdf")
    documents = loader.load()
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    texts = text_splitter.split_documents(documents)
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    vector_store = FAISS.from_documents(texts, embeddings)
    with open("faiss_index.pkl", "wb") as f:
        pickle.dump(vector_store, f)

# Set up the QA system
qa = RetrievalQA.from_chain_type(
    llm=OpenAI(openai_api_key=OPENAI_API_KEY),
    chain_type="stuff",
    retriever=vector_store.as_retriever()
)

# Streamlit UI
st.title("🌱 Farmer Crop Management RAG System")
query = st.text_input("Ask a question about the farmer's crop report:")

if st.button("Get Answer") and query:
    with st.spinner("Retrieving answer..."):
        answer = qa.run(query)
    st.success("Answer:")
    st.write(answer)
