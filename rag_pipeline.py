import os
import sys
import argparse
import json
from typing import List, Tuple, Optional
import numpy as np
import warnings
warnings.filterwarnings('ignore')
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'

from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv

load_dotenv()

try:
    import PyPDF2
    PDF_SUPPORT = True
except ImportError:
    PyPDF2 = None
    PDF_SUPPORT = False


class GeminiClient:
    
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)
        self.model_name = 'gemini-2.5-flash'
    
    def generate(self, prompt: str, debug: bool = False) -> dict:
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )
            
            result = {
                "text": response.text,
                "success": True
            }
            
            if debug:
                result["raw_payload"] = {
                    "candidates": str(response.candidates),
                    "usage_metadata": str(getattr(response, 'usage_metadata', 'N/A'))
                }
            
            return result
            
        except Exception as e:
            return {
                "text": "",
                "success": False,
                "error": str(e)
            }


class VectorStore:
    
    def __init__(self, model_name: str = "intfloat/e5-small-v2"):
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = None
    
    def add_documents(self, documents: List[str]):
        self.documents = documents
        prefixed_docs = [f"passage: {doc}" for doc in documents]
        self.embeddings = self.model.encode(prefixed_docs, convert_to_numpy=True)
    
    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        if self.embeddings is None or len(self.documents) == 0:
            return []
        
        query_embedding = self.model.encode(f"query: {query}", convert_to_numpy=True)
        
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = [(self.documents[idx], float(similarities[idx])) for idx in top_indices]
        return results


class RAGPipeline:
    
    def __init__(self, gemini_api_key: str, embedding_model: str = "intfloat/e5-small-v2"):
        self.gemini_client = GeminiClient(gemini_api_key)
        self.vector_store = VectorStore(embedding_model)
    
    def load_documents(self, documents: List[str]):
        self.vector_store.add_documents(documents)
    
    def load_pdf(self, pdf_path: str, chunk_by: str = "paragraph") -> List[str]:
        if not PDF_SUPPORT:
            raise ImportError("PyPDF2 is required to load PDF files. Install with: pip install PyPDF2")
        
        chunks = []
        
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            
            for page_num, page in enumerate(pdf_reader.pages):
                text = page.extract_text()
                if not text.strip():
                    continue
                
                if chunk_by == "page":
                    chunks.append(f"[Page {page_num + 1}]\n{text.strip()}")
                elif chunk_by == "paragraph":
                    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
                    chunks.extend(paragraphs)
                elif chunk_by == "sentence":
                    sentences = [s.strip() for s in text.replace('\n', ' ').split('. ') if s.strip()]
                    chunks.extend(sentences)
        
        return chunks
    
    def load_text_file(self, file_path: str) -> List[str]:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        chunks = [p.strip() for p in text.split('\n\n') if p.strip()]
        return chunks
    
    def query(self, query: str, top_k: int = 3, debug: bool = False) -> dict:
        results = self.vector_store.search(query, top_k=top_k)
        
        if not results:
            return {
                "answer": "No documents found in the vector store.",
                "success": False,
                "retrieved_documents": []
            }
        
        context = "\n\n".join([f"[Document {i+1} (relevance: {score:.3f})]:\n{doc}" 
                                for i, (doc, score) in enumerate(results)])
        
        prompt = f"""Based on the following context, answer the question accurately and concisely.

Context:
{context}

Question: {query}

Answer (be specific and cite relevant information from the context):"""
        
        gemini_response = self.gemini_client.generate(prompt, debug=debug)
        
        result = {
            "answer": gemini_response.get("text", ""),
            "success": gemini_response.get("success", False),
            "retrieved_documents": [{"text": doc, "score": score} for doc, score in results]
        }
        
        if "error" in gemini_response:
            result["error"] = gemini_response["error"]
        
        if debug:
            result["debug_info"] = {
                "context": context,
                "prompt": prompt,
                "gemini_raw": gemini_response.get("raw_payload", {})
            }
        
        return result


def test_similarity_search():
    
    documents = [
        "Machine learning is a subset of artificial intelligence that focuses on building systems that learn from data.",
        "Deep learning uses neural networks with multiple layers to learn hierarchical representations of data.",
        "Natural language processing enables computers to understand, interpret, and generate human language.",
        "Computer vision allows machines to interpret and understand visual information from the world.",
        "Reinforcement learning trains agents to make decisions by rewarding desired behaviors."
    ]
    
    vector_store = VectorStore("intfloat/e5-small-v2")
    vector_store.add_documents(documents)
    
    test_queries = [
        "What is deep learning?",
        "How do computers understand language?",
        "Explain machine learning"
    ]
    
    for query in test_queries:
        print(f"\n📝 Query: {query}")
        print("-" * 70)
        results = vector_store.search(query, top_k=2)
        
        for i, (doc, score) in enumerate(results, 1):
            print(f"\n{i}. Similarity Score: {score:.4f}")
            print(f"   Document: {doc}")
    


def test_gemini_api(api_key: str):
    
    client = GeminiClient(api_key)
    
    prompts = [
        "What is 2+2? Answer in one sentence.",
        "Write a one-sentence definition of artificial intelligence.",
    ]
    
    for prompt in prompts:
        print(f"\n📝 Prompt: {prompt}")
        
        result = client.generate(prompt, debug=False)
        
        if result["success"]:
            print(f"✓ Response: {result['text']}")
        else:
            print(f"✗ Error: {result.get('error', 'Unknown error')}")
    


def cli_rag_query(api_key: str, query: str, top_k: int, debug: bool, 
                  pdf_path: Optional[str], text_path: Optional[str]):
    
    rag = RAGPipeline(api_key)
    
    if pdf_path and os.path.exists(pdf_path):
        chunks = rag.load_pdf(pdf_path)
        rag.load_documents(chunks)
    elif text_path and os.path.exists(text_path):
        chunks = rag.load_text_file(text_path)
        rag.load_documents(chunks)
    else:
        documents = [
            "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing algorithms that can access data and use it to learn for themselves.",
            "Deep learning is a type of machine learning based on artificial neural networks with multiple layers. These neural networks attempt to simulate the behavior of the human brain, allowing it to learn from large amounts of data.",
            "Natural language processing (NLP) is a branch of AI that helps computers understand, interpret, and manipulate human language. NLP draws from many disciplines, including computer science and computational linguistics.",
            "Computer vision is a field of artificial intelligence that trains computers to interpret and understand the visual world. Using digital images and deep learning models, machines can accurately identify and classify objects.",
            "Supervised learning is a type of machine learning where the algorithm learns from labeled training data. The algorithm makes predictions based on input data and is corrected when those predictions are wrong.",
            "Unsupervised learning is a type of machine learning that looks for previously undetected patterns in a data set with no pre-existing labels. It is commonly used for clustering and association problems.",
            "Neural networks are computing systems inspired by biological neural networks that constitute animal brains. They consist of interconnected nodes (neurons) that process information and can learn to perform tasks by considering examples.",
            "Transfer learning is a machine learning method where a model developed for one task is reused as the starting point for a model on a second task. It is a popular approach in deep learning where pre-trained models are used as the starting point."
        ]
        rag.load_documents(documents)
    
    result = rag.query(query, top_k=top_k, debug=debug)
    
    if result["success"]:
        print(f"Answer: {result['answer']}")
    else:
        print(f"Error: {result.get('error', 'Unknown error')}")


def main():
    parser = argparse.ArgumentParser(
        description="RAG Pipeline with Gemini 2.0 Flash and Hugging Face Embeddings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python rag_pipeline.py
  python rag_pipeline.py --pdf document.pdf
  python rag_pipeline.py --text notes.txt
  python rag_pipeline.py --test-similarity
  python rag_pipeline.py --test-gemini
        """
    )
    
    parser.add_argument("--test-similarity", action="store_true",
                        help="Test vector similarity search only (no API key needed)")
    parser.add_argument("--test-gemini", action="store_true",
                        help="Test Gemini API connection")
    
    parser.add_argument("--query", type=str,
                        help="Query string for RAG pipeline")
    parser.add_argument("--api-key", type=str,
                        help="Gemini API key (or set GEMINI_API_KEY env var)")
    
    parser.add_argument("--top-k", type=int, default=3,
                        help="Number of documents to retrieve (default: 3)")
    parser.add_argument("--debug", action="store_true",
                        help="Enable debug mode with detailed output")
    parser.add_argument("--pdf", type=str,
                        help="Path to PDF file to use as knowledge base")
    parser.add_argument("--text", type=str,
                        help="Path to text file to use as knowledge base")
    
    args = parser.parse_args()
    
    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    
    if args.test_similarity:
        test_similarity_search()
        return
    
    if args.test_gemini:
        if not api_key:
            print("Error: --api-key required for Gemini API test")
            sys.exit(1)
        test_gemini_api(api_key)
        return
    
    if not api_key:
        print("Error: --api-key required or set GEMINI_API_KEY environment variable")
        sys.exit(1)
    
    if not args.query:
        query = input("\nEnter your query: ")
        if not query.strip():
            print("Error: Query cannot be empty")
            sys.exit(1)
    else:
        query = args.query
    
    cli_rag_query(api_key, query, args.top_k, args.debug, args.pdf, args.text)


if __name__ == "__main__":
    main()
