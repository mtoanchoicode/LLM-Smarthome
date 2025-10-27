import pickle
import numpy as np
import faiss
from nltk.tokenize import word_tokenize
from sentence_transformers import SentenceTransformer, CrossEncoder
from typing import List, Tuple, Dict, Set
import logging
import ollama
import openai
import anthropic
import os
from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CaregivingHybridRetriever:
    def __init__(self, gpt_api_key: str = "", claude_api_key: str = "", index_path: str = "./caregiving_hybrid_index_with_pdfs.pkl", bin_path: str = "./caregiving_faiss_index.bin"):
        """
        Initialize the hybrid caregiving retriever with BM25 + FAISS + Cross-encoder reranking
        
        Args:
            index_path: Path to the pickle file containing index data
        """
        print("Loading hybrid caregiving index...")
        try:
            with open(index_path, "rb") as f:
                data = pickle.load(f)
                self.bm25 = data["bm25"]
                self.tfidf_vectorizer = data.get("tfidf_vectorizer")
                self.tfidf_matrix = data.get("tfidf_matrix")
                self.embeddings = data["embeddings"]
                self.documents = data["documents"]
                self.chunk_ids = data["chunk_ids"]
                self.metadata = data["metadata"]
                self.source_files = data["source_files"]
                faiss_index_path = data.get("faiss_index_path", "caregiving_faiss_index.bin")
        except FileNotFoundError:
            raise FileNotFoundError(f"Index file not found: {index_path}")
        except Exception as e:
            raise Exception(f"Error loading index from {index_path}: {e}")

        # Load FAISS index from binary file
        faiss_index_path = bin_path # Change to ./RAG/caregiving_faiss_index.bin when running evaluation
        try:
            self.faiss_index = faiss.read_index(faiss_index_path)
        except Exception as e:
            raise Exception(f"Error loading FAISS index from {faiss_index_path}: {e}")

        # Load models
        self.openai_client = openai.OpenAI(api_key=gpt_api_key) if gpt_api_key else None
        self.claude_client = anthropic.Anthropic(api_key=claude_api_key) if claude_api_key else None

        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer('BAAI/bge-base-en-v1.5')
        
        print("Loading cross-encoder reranker...")
        # self.reranker = CrossEncoder('BAAI/bge-reranker-base')
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        print(f"Loaded caregiving retriever with {len(self.documents)} chunks")
        print(f"Source files: {self.source_files}")

    def retrieve_bm25(self, query: str, k: int = 20) -> List[Tuple[int, float]]:
        """
        Retrieve using BM25
        Returns list of (index, score) tuples
        """
        tokenized_query = word_tokenize(query.lower())
        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = np.argsort(scores)[::-1][:k]
        return [(idx, scores[idx]) for idx in ranked_indices]
    
    def retrieve_tfidf(self, query: str, k: int = 20) -> List[Tuple[int, float]]:
        """
        Retrieve using TF-IDF
        Returns list of (index, score) tuples
        """
        if self.tfidf_vectorizer is None or self.tfidf_matrix is None:
            raise ValueError("TF-IDF index not available. Ensure the index was built with TF-IDF support.")
        
        # Transform query into TF-IDF vector
        query_vector = self.tfidf_vectorizer.transform([query])
        
        # Compute cosine similarity between query and documents
        scores = (self.tfidf_matrix * query_vector.T).toarray().flatten()
        
        # Get top k results
        ranked_indices = np.argsort(scores)[::-1][:k]
        return [(idx, scores[idx]) for idx in ranked_indices]

    def retrieve_semantic(self, query: str, k: int = 20) -> List[Tuple[int, float]]:
        """
        Retrieve using semantic search (FAISS)
        Returns list of (index, score) tuples
        """
        query_embedding = self.embedding_model.encode([query])
        # query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
        
        try:
            scores, indices = self.faiss_index.search(query_embedding.astype('float32'), k)
            scores = 1 / (1 + scores)
            return [(indices[0][i], scores[0][i]) for i in range(len(indices[0]))]
        except Exception as e:
            print(f"Error during FAISS search: {e}")
            return []

    def merge_results(self, bm25_results: List[Tuple[int, float]], 
                     semantic_results: List[Tuple[int, float]], 
                     alpha: float = 0.5) -> List[Tuple[int, float]]:
        """
        Merge BM25 and semantic search results using weighted score combination
        alpha: weight for BM25 (1-alpha for semantic)
        """
        def normalize_scores(results):
            if not results:
                return []
            scores = [score for _, score in results]
            min_score, max_score = min(scores), max(scores)
            if max_score == min_score:
                return [(idx, 1.0) for idx, _ in results]
            return [(idx, (score - min_score) / (max_score - min_score)) 
                for idx, score in results]
        
        bm25_norm = normalize_scores(bm25_results)
        semantic_norm = normalize_scores(semantic_results)
        
        combined_scores = {}
        
        for idx, score in bm25_norm:
            combined_scores[idx] = alpha * score
        
        for idx, score in semantic_norm:
            if idx in combined_scores:
                combined_scores[idx] += (1 - alpha) * score
            else:
                combined_scores[idx] = (1 - alpha) * score
        
        sorted_results = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results

    def rerank_results(self, query: str, candidates: List[Tuple[int, float]], 
                    top_k: int = 10) -> List[Tuple[str, str, float, Dict]]:
        if not candidates:
            return []
        
        query_doc_pairs = []
        candidate_info = []
        
        for idx, score in candidates[:top_k * 2]:
            chunk_text = self.documents[idx]
            chunk_id = self.chunk_ids[idx]
            metadata = self.metadata[chunk_id]
            query_doc_pairs.append([query, chunk_text])
            candidate_info.append((chunk_id, chunk_text, idx, metadata, score))
        
        if not query_doc_pairs:
            return []
        
        try:
            rerank_scores = self.reranker.predict(query_doc_pairs)
        except Exception as e:
            print(f"Error during reranking: {e}")
            # Return original candidates with their scores if reranking fails
            return [(chunk_id, chunk_text, score, metadata) 
                    for chunk_id, chunk_text, _, metadata, score in candidate_info][:top_k]
        
        reranked_results = []
        for i, (chunk_id, chunk_text, idx, metadata, _) in enumerate(candidate_info):
            rerank_score = float(rerank_scores[i])
            reranked_results.append((chunk_id, chunk_text, rerank_score, metadata))
        
        reranked_results.sort(key=lambda x: x[2], reverse=True)
        return reranked_results[:top_k]

    def retrieve(self, query: str, k: int = 10, alpha: float = 0.4, search_mode: str = 'hybrid') -> List[Tuple[str, str, float, Dict]]:
        if search_mode not in ['hybrid', 'bm25', 'tfidf', 'semantic', 'semanreranktic']:
            raise ValueError("search_mode must be, 'semanreranktic', 'hybrid', 'bm25', or 'semantic'")
        
        if search_mode == 'bm25':
            candidates = self.retrieve_bm25(query, k=k)
            # Convert BM25 results to final format without reranking
            results = []
            for idx, score in candidates[:k]:
                chunk_text = self.documents[idx]
                chunk_id = self.chunk_ids[idx]
                metadata = self.metadata[chunk_id]
                results.append((chunk_id, chunk_text, score, metadata))
            return results
        
        elif search_mode == 'semantic':
            candidates = self.retrieve_semantic(query, k=k)
            # Convert semantic results to final format without reranking
            results = []
            for idx, score in candidates[:k]:
                chunk_text = self.documents[idx]
                chunk_id = self.chunk_ids[idx]
                metadata = self.metadata[chunk_id]
                results.append((chunk_id, chunk_text, score, metadata))
            return results

        elif search_mode == 'semanreranktic':
            candidates = self.retrieve_semantic(query, k=k*2)
            # Convert semantic results to final format without reranking
            return self.rerank_results(query, candidates, top_k=k)
        
        elif search_mode == 'tfidf':
            candidates = self.retrieve_tfidf(query, k=k)
            # Convert BM25 results to final format without reranking
            results = []
            for idx, score in candidates[:k]:
                chunk_text = self.documents[idx]
                chunk_id = self.chunk_ids[idx]
                metadata = self.metadata[chunk_id]
                results.append((chunk_id, chunk_text, score, metadata))
            return results

        else:  # hybrid mode
            bm25_results = self.retrieve_bm25(query, k=k*2)
            semantic_results = self.retrieve_semantic(query, k=k*2)
            candidates = self.merge_results(bm25_results, semantic_results, alpha)
            return self.rerank_results(query, candidates, top_k=k)

    def get_context_for_question(self, question: str, max_context_length: int = 2000, 
                                search_mode: str = 'hybrid', alpha: float = 0.5) -> str:
        results = self.retrieve(question, k=5, alpha=alpha, search_mode=search_mode)
        
        context_parts = []
        current_length = 0
        
        for chunk_id, chunk_text, score, metadata in results:
            if current_length + len(chunk_text) > max_context_length:
                remaining_space = max_context_length - current_length
                if remaining_space > 100:
                    context_parts.append(chunk_text[:remaining_space] + "...")
                break
            
            context_parts.append(chunk_text)
            current_length += len(chunk_text)
        
        return "\n\n".join(context_parts)
    
    def generate_response_ollama(self, question: str, context: str) -> str:
        """
        Generate response using LLaMA 3.2 via Ollama.
        
        Args:
            question: Input question
            context: Retrieved context
            
        Returns:
            Generated answer
        """
        try:
            prompt = f"Context: {context}\n\nQuestion: {question}\nAnswer:"
            response = ollama.generate(model="llama3.2", prompt=prompt)
            return response["response"].strip()
        except Exception as e:
            logger.error(f"Error generating Ollama response: {e}")
            return ""

    def generate_response_gpt(self, question: str, context: str) -> str:
        """
        Generate response using GPT-3.5 API.
        
        Args:
            question: Input question
            context: Retrieved context
            
        Returns:
            Generated answer
        """
        if not self.openai_client:
            print("OpenAI client not initialized. Please set the OPENAI_API_KEY environment variable.")
            return ""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": f"You are an empathic and caring assistant in a smart home, interacting with elderly users. Use the next action to suggest a 3 to 4 action list for smarthome robot to help them for next activity"}, # The robot can perform these actions (Object can refer to a particular thing in house): Pick up object, Put object, Drop object, Throw object, Push object, Pull object, Open object, Close object, Toggle on, Toggle off, Slice object, Break object, Dirty object, Clean object, Fill object with liquid, Empty liquid from object, Use up object, Set global temperature decay time, Disable temperature decay.
                    {"role": "user", "content": f"Prompt: {question}\n Next action for suggesting task for robot: {context}\nAnswer:"}
                ],
                max_tokens=800
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error generating GPT response: {e}")
            return ""
        
    def generate_response_gpt_4o(self, question: str, context: str) -> str:
        """
        Generate response using GPT-4o API.
        
        Args:
            question: Input question
            context: Retrieved context
            
        Returns:
            Generated answer
        """
        if not self.openai_client:
            return ""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant. Answer questions directly and concisely using the provided context. If the context lacks the necessary information, provide a high-level, general response."},
                    {"role": "user", "content": f"Question: {question}\nContext: {context}\n Answer:"}
                ],
                max_tokens=150
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error generating GPT response: {e}")
            return ""

    def generate_response_claude(self, question: str, context: str) -> str:
        """
        Generate response using Claude API.
        
        Args:
            question: Input question
            context: Retrieved context
            
        Returns:
            Generated answer
        """
        if not self.claude_client:
            return ""
        
        try:
            response = self.claude_client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=150,
                messages=[
                    {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}\nAnswer:"}
                ]
            )
            return response.content[0].text.strip()
        except Exception as e:
            logger.error(f"Error generating Claude response: {e}")
            return ""

    def demo_retrieval(self, query: str, k: int = 5, alpha: float = 0.5, search_mode: str = 'hybrid'):
        """
        Demonstrate retrieval for a specific query
        """
        print(f"\n" + "="*80)
        print(f"DEMO: {search_mode.capitalize()} Retrieval")
        print("="*80)
        print(f"Query: {query}")
        if search_mode == 'hybrid':
            print(f"Hybrid weight (α): {alpha} (BM25={alpha}, Semantic={1-alpha})")
        
        results = self.retrieve(query, k=k, alpha=alpha, search_mode=search_mode)
        
        print(f"\nTop-{k} Retrieved Chunks (after reranking):")
        print("-" * 80)
        
        for i, (chunk_id, chunk_text, score, metadata) in enumerate(results, 1):
            print(f"{i}. {chunk_id} (rerank score: {score:.4f})")
            print(f"   Title: {metadata['title']}")
            print(f"   URL: {metadata['url']}")
            print(f"   Text: {chunk_text[:150]}...")
            print()
        
        print("="*80)

if __name__ == "__main__":
    # Configuration
    gpt_api_key = os.getenv("OPENAI_API_KEY", "")  
    claude_api_key = os.getenv("ANTHROPIC_API_KEY", "")  
    
    # Initialize the retriever
    retriever = CaregivingHybridRetriever(gpt_api_key=gpt_api_key, claude_api_key=claude_api_key)
    
    # Example question
    question = "What is one of the most common signs that someone with Parkinson's disease is progressing?"
    
    # Get context for the question
    context = retriever.get_context_for_question(question, max_context_length=2000, search_mode='hybrid', alpha=0.7)
    
    # Generate response (using Ollama as default, can be modified to use GPT or Claude)
    response = retriever.generate_response_gpt_4o(question, context)
    
    # Print the response
    print(f"Question: {question}")
    print(f"Context: {context}...")  # Print first 500 chars of context
    print(f"Response: {response}")