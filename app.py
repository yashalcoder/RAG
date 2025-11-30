# app.py (UPDATED)
import streamlit as st
from rag_system import ClinicalRAG
import os

st.set_page_config(
    page_title="Clinical RAG System",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Clinical Notes RAG System")
st.markdown("*Ask questions about clinical diagnoses and symptoms*")

# Sidebar - LLM settings
with st.sidebar:
    st.header("⚙️ Settings")
    use_llm = st.checkbox(
        "Use LLM (OpenAI)", 
        value=False,
        help="Enable for better quality answers (requires API key)"
    )
    
    if use_llm:
        api_key = st.text_input("OpenAI API Key:", type="password")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key

# Initialize RAG
@st.cache_resource
def load_rag():
    return ClinicalRAG()

rag = load_rag()

# Main interface
query = st.text_input(
    "Enter your clinical question:",
    placeholder="e.g., What are the symptoms of heart failure?"
)

if st.button("🔍 Search", type="primary"):
    if query:
        with st.spinner("🔍 Searching and analyzing clinical notes..."):
            result = rag.answer_query(query, use_llm=True)
        
        # Display answer
        st.markdown("---")
        st.subheader("💬 Answer")
        st.success(result["answer"])
    # Display sources with full text
        st.markdown("---")
        st.subheader(f"📚 Sources ({len(result['documents_used'])} documents)")

        for i, doc in enumerate(result['documents_used']):
            name = doc['name']
            text = doc['text']
            relevance = doc['relevance']
            
            with st.expander(f"📄 Source  (Relevance: {relevance:.0%})"):
               
                st.markdown("**Clinical Note:**")
                st.text_area(
                    "Full Content",
                    text,
                    height=300,
                    key=f"source_{i}"
                )
