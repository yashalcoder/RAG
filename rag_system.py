# rag_system_fixed.py
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os

class ClinicalRAG:
    def __init__(self):
        print("🔧 Initializing RAG System...")
        
        # 1. Load documents
        self.documents = self.load_documents()
        
        # 2. Create embeddings
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = self.build_index()
        
        print("✅ RAG System Ready!")
    
    def load_documents(self):
        """Load clinical notes"""
        from prepare_documents import load_all_clinical_notes
        return load_all_clinical_notes()
    
    def build_index(self):
        """Create FAISS index for retrieval"""
        print("📊 Building search index...")
        
        # Get all document texts
        texts = [doc['text'] for doc in self.documents]
        
        # Create embeddings
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        # Build FAISS index
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings.astype('float32'))
        
        print(f"✅ Indexed {len(texts)} documents")
        return index
    
    def retrieve(self, query, k=3):
        """Find relevant documents"""
        # Encode query
        query_embedding = self.model.encode([query])
        
        # Search
        distances, indices = self.index.search(
            query_embedding.astype('float32'), k
        )
        
        # Get documents with scores
        results = []
        for distance, idx in zip(distances[0], indices[0]):
            results.append({
                'document': self.documents[idx],
                'score': float(distance),
                'relevance': 1 / (1 + distance)  # Convert distance to relevance
            })
        
        return results
    
    def extract_relevant_info(self, query, document_text):
        """
        Extract most relevant sentences from document
        """
        # Split into sentences
        sentences = document_text.split('\n')
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Simple keyword matching for relevance
        query_words = set(query.lower().split())
        
        relevant_sentences = []
        for sentence in sentences:
            sentence_words = set(sentence.lower().split())
            # Count matching words
            overlap = len(query_words & sentence_words)
            if overlap > 0:
                relevant_sentences.append((overlap, sentence))
        
        # Sort by relevance and take top 5
        relevant_sentences.sort(reverse=True, key=lambda x: x[0])
        return [sent for _, sent in relevant_sentences[:5]]
    def answer_query(self, query, use_llm=True):
        # 1. Retrieve relevant documents
        retrieved = self.retrieve(query, k=3)

        # 2. Build context (combine all retrieved texts)
        context = ""
        for result in retrieved:
            context += result["document"]["text"] + "\n\n"

        # 3. Build final RAG prompt
        prompt = f"""
    You are a medical AI assistant. Use ONLY the provided clinical notes.

    CLINICAL NOTES:
    {context}

    USER QUESTION:
    {query}

    INSTRUCTIONS:
    - Base your answer strictly on the clinical notes.
    - Provide a concise, medically accurate explanation.
    - Do NOT mention which document you used.
    - Do NOT mention retrieval, context, or database.
    - Just answer clearly and professionally.

    ANSWER:
    """

        # Generate answer
        answer=''
        if use_llm:
            try:
                from dotenv import load_dotenv
                load_dotenv()

                from openai import OpenAI
                client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
                print("🔹 Using LLM to generate answer...")
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=400
                )
                answer = response.choices[0].message.content
                print("✅ Answer generated using LLM.",answer)

            except Exception:
                print("⚠️  LLM not available, using simple generation")
            
        else:
            print("🔹 Using simple extraction for answer...")
            answer_sentences = []
            for result in retrieved:
                doc_text = result["document"]["text"]
                relevant_info = self.extract_relevant_info(query, doc_text)
                answer_sentences.extend(relevant_info)
            
            # Combine and limit to top 5 sentences
            
        # 4. Return both answer and documents used
        docs_info = [
            {
                "name": result["document"].get("name", "Unnamed Document"),
                "text": result["document"]["text"],
                "score": result["score"],
                "relevance": result["relevance"]
            }
            for result in retrieved
        ]

        return {
            "answer": answer,
            "documents_used": docs_info
        }


# Test with different queries
if __name__ == "__main__":
    rag = ClinicalRAG()
    
    # Test queries
    test_queries = [
        "What are the symptoms of heart failure?",
        "What diagnostic tests were performed?",
        "What is the patient's medical history?",
        "What treatments were given?"
    ]
    
    for query in test_queries:
        result = rag.answer_query("What are the symptoms of diabetes?", use_llm=True)
        print(result["answer"])
        for doc in result["documents_used"]:
            print(doc["name"])
            print(doc["text"])
