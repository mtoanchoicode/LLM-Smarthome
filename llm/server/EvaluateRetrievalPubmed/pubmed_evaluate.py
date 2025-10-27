import pickle
import numpy as np
import faiss
from nltk.tokenize import word_tokenize
from sentence_transformers import SentenceTransformer, CrossEncoder
from typing import List, Tuple, Dict, Set
import logging
import random
from collections import defaultdict
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PubmedQAHybridRetriever:
    def __init__(self, index_path: str = "./pubmedqa_hybrid_index.pkl"):
        """
        Initialize the hybrid PubmedQA retriever for evaluation
        
        Args:
            index_path: Path to the pickle file containing index data
        """
        print("Loading PubmedQA hybrid index...")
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
                self.qa_pairs = data["qa_pairs"]
                self.dataset_info = data.get("dataset_info", {})
                faiss_index_path = data.get("faiss_index_path", "pubmedqa_faiss_index.bin")
        except FileNotFoundError:
            raise FileNotFoundError(f"Index file not found: {index_path}")
        except Exception as e:
            raise Exception(f"Error loading index from {index_path}: {e}")

        # Load FAISS index from binary file
        try:
            self.faiss_index = faiss.read_index(faiss_index_path)
        except Exception as e:
            raise Exception(f"Error loading FAISS index from {faiss_index_path}: {e}")

        # Load models
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer('BAAI/bge-base-en-v1.5')
        
        print("Loading cross-encoder reranker...")
        self.reranker = CrossEncoder('BAAI/bge-reranker-base')
        # self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

        
        print(f"Loaded PubmedQA retriever with {len(self.documents)} chunks")
        print(f"QA pairs: {len(self.qa_pairs)}")
        print(f"Dataset info: {self.dataset_info}")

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
            raise ValueError("TF-IDF index not available.")
        
        query_vector = self.tfidf_vectorizer.transform([query])
        scores = (self.tfidf_matrix * query_vector.T).toarray().flatten()
        ranked_indices = np.argsort(scores)[::-1][:k]
        return [(idx, scores[idx]) for idx in ranked_indices]

    def retrieve_semantic(self, query: str, k: int = 20) -> List[Tuple[int, float]]:
        """
        Retrieve using semantic search (FAISS)
        Returns list of (index, score) tuples
        """
        query_embedding = self.embedding_model.encode([query])
        
        try:
            scores, indices = self.faiss_index.search(query_embedding.astype('float32'), k)
            scores = 1 / (1 + scores)  # Convert distance to similarity
            return [(indices[0][i], scores[0][i]) for i in range(len(indices[0]))]
        except Exception as e:
            print(f"Error during FAISS search: {e}")
            return []

    def merge_results(self, bm25_results: List[Tuple[int, float]], 
                     semantic_results: List[Tuple[int, float]], 
                     alpha: float = 0.5) -> List[Tuple[int, float]]:
        """
        Merge BM25 and semantic search results using weighted score combination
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
        """
        Rerank results using cross-encoder
        """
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
            return [(chunk_id, chunk_text, score, metadata) 
                    for chunk_id, chunk_text, _, metadata, score in candidate_info][:top_k]
        
        reranked_results = []
        for i, (chunk_id, chunk_text, idx, metadata, _) in enumerate(candidate_info):
            rerank_score = float(rerank_scores[i])
            reranked_results.append((chunk_id, chunk_text, rerank_score, metadata))
        
        reranked_results.sort(key=lambda x: x[2], reverse=True)
        return reranked_results[:top_k]

    def retrieve(self, query: str, k: int = 10, alpha: float = 0.4, search_mode: str = 'hybrid') -> List[Tuple[str, str, float, Dict]]:
        """
        Main retrieval function supporting different modes
        """
        if search_mode not in ['hybrid', 'bm25', 'tfidf', 'semantic', 'hybridNoRerank']:
            raise ValueError("search_mode must be 'hybrid', 'bm25', 'tfidf', 'semantic', or 'semanreranktic'")
        
        if search_mode == 'bm25':
            candidates = self.retrieve_bm25(query, k=k)
            results = []
            for idx, score in candidates[:k]:
                chunk_text = self.documents[idx]
                chunk_id = self.chunk_ids[idx]
                metadata = self.metadata[chunk_id]
                results.append((chunk_id, chunk_text, score, metadata))
            return results
        
        elif search_mode == 'semantic':
            candidates = self.retrieve_semantic(query, k=k)
            results = []
            for idx, score in candidates[:k]:
                chunk_text = self.documents[idx]
                chunk_id = self.chunk_ids[idx]
                metadata = self.metadata[chunk_id]
                results.append((chunk_id, chunk_text, score, metadata))
            return results

        elif search_mode == 'hybridNoRerank':
            bm25_results = self.retrieve_bm25(query, k=k)
            semantic_results = self.retrieve_semantic(query, k=k)
            candidates = self.merge_results(bm25_results, semantic_results, 0.8)
            results = []
            for idx, score in candidates[:k]:
                chunk_text = self.documents[idx]
                chunk_id = self.chunk_ids[idx]
                metadata = self.metadata[chunk_id]
                results.append((chunk_id, chunk_text, score, metadata))
            return results
        
        elif search_mode == 'tfidf':
            candidates = self.retrieve_tfidf(query, k=k)
            results = []
            for idx, score in candidates[:k]:
                chunk_text = self.documents[idx]
                chunk_id = self.chunk_ids[idx]
                metadata = self.metadata[chunk_id]
                results.append((chunk_id, chunk_text, score, metadata))
            return results

        else:  # hybrid mode
            bm25_results = self.retrieve_bm25(query, k=k*2)
            semantic_results = self.retrieve_semantic(query, k=k*3)
            candidates = self.merge_results(bm25_results, semantic_results, alpha)
            return self.rerank_results(query, candidates, top_k=k)

def evaluate_retrieval_accuracy(retriever: PubmedQAHybridRetriever, 
                              num_eval_samples: int = 100, 
                              top_k_values: List[int] = [5, 10],
                              search_modes: List[str] = ['bm25', 'tfidf', 'semantic', 'hybridNoRerank', 'hybrid'],
                              alpha: float = 0.3) -> Dict:
    """
    Evaluate retrieval accuracy using binary scoring.
    
    Args:
        retriever: The retriever instance
        num_eval_samples: Number of QA pairs to evaluate
        top_k_values: List of k values to evaluate (e.g., [5, 10])
        search_modes: List of search modes to evaluate
        alpha: Alpha value for hybrid search
    
    Returns:
        results: Dictionary with evaluation results
    """
    print(f"Starting evaluation with {num_eval_samples} samples...")
    
    # Select random samples for evaluation
    eval_samples = random.sample(retriever.qa_pairs, min(num_eval_samples, len(retriever.qa_pairs)))
    
    results = {
        'evaluation_config': {
            'num_samples': len(eval_samples),
            'top_k_values': top_k_values,
            'search_modes': search_modes,
            'alpha': alpha
        },
        'results': {}
    }
    
    for search_mode in search_modes:
        print(f"\nEvaluating {search_mode} search mode...")
        mode_results = {}
        
        for top_k in top_k_values:
            print(f"  Evaluating top-{top_k}...")
            
            correct_retrievals = 0
            total_samples = 0
            
            for i, qa_pair in enumerate(eval_samples):
                question = qa_pair['question']
                ground_truth_chunk_ids = set(qa_pair['associated_chunk_ids'])
                
                try:
                    # Retrieve top-k results
                    retrieved_results = retriever.retrieve(
                        query=question, 
                        k=top_k, 
                        alpha=alpha, 
                        search_mode=search_mode
                    )
                    
                    # Extract retrieved chunk IDs
                    retrieved_chunk_ids = set([result[0] for result in retrieved_results])
                    
                    # Binary scoring: 1 if any ground truth chunk is in retrieved chunks, 0 otherwise
                    if ground_truth_chunk_ids.intersection(retrieved_chunk_ids):
                        correct_retrievals += 1
                    
                    total_samples += 1
                    
                    if (i + 1) % 20 == 0:
                        print(f"    Processed {i + 1}/{len(eval_samples)} samples...")
                        
                except Exception as e:
                    print(f"    Error processing sample {i}: {e}")
                    continue
            
            accuracy = correct_retrievals / total_samples if total_samples > 0 else 0.0
            mode_results[f'top_{top_k}'] = {
                'accuracy': accuracy,
                'correct_retrievals': correct_retrievals,
                'total_samples': total_samples
            }
            
            print(f"    Top-{top_k} Accuracy: {accuracy:.4f} ({correct_retrievals}/{total_samples})")
        
        results['results'][search_mode] = mode_results
    
    return results

def print_detailed_results(results: Dict):
    """
    Print detailed evaluation results in a formatted way
    """
    print("\n" + "="*80)
    print("DETAILED EVALUATION RESULTS")
    print("="*80)
    
    config = results['evaluation_config']
    print(f"Evaluation Configuration:")
    print(f"  - Samples evaluated: {config['num_samples']}")
    print(f"  - Top-k values: {config['top_k_values']}")
    print(f"  - Search modes: {config['search_modes']}")
    print(f"  - Alpha (for hybrid): {config['alpha']}")
    
    print(f"\nResults Summary:")
    print("-" * 50)
    
    # Create a summary table
    modes = list(results['results'].keys())
    top_k_values = config['top_k_values']
    
    # Print header
    print(f"{'Search Mode':<15} ", end="")
    for k in top_k_values:
        print(f"{'Top-' + str(k):<12}", end="")
    print()
    print("-" * (15 + 12 * len(top_k_values)))
    
    # Print results for each mode
    for mode in modes:
        print(f"{mode:<15} ", end="")
        for k in top_k_values:
            accuracy = results['results'][mode][f'top_{k}']['accuracy']
            print(f"{accuracy:<12.4f}", end="")
        print()
    
    print("\nDetailed Results:")
    print("-" * 50)
    
    for mode in modes:
        print(f"\n{mode.upper()} Search Mode:")
        for k in top_k_values:
            result = results['results'][mode][f'top_{k}']
            print(f"  Top-{k}: {result['accuracy']:.4f} ({result['correct_retrievals']}/{result['total_samples']})")

def run_evaluation():
    """
    Main evaluation function
    """
    # Initialize retriever
    print("Initializing PubmedQA retriever...")
    retriever = PubmedQAHybridRetriever(index_path="./pubmedqa_hybrid_index.pkl")
    
    # Configuration
    num_eval_samples = 800  # Adjust based on your needs
    top_k_values = [1, 3, 5]
    search_modes = ['bm25', 'tfidf', 'semantic', 'hybridNoRerank', 'hybrid'] #'bm25', 'tfidf', 
    alpha = 0.3
    
    print(f"Available QA pairs for evaluation: {len(retriever.qa_pairs)}")
    
    # Run evaluation
    start_time = time.time()
    results = evaluate_retrieval_accuracy(
        retriever=retriever,
        num_eval_samples=num_eval_samples,
        top_k_values=top_k_values,
        search_modes=search_modes,
        alpha=alpha
    )
    end_time = time.time()
    
    # Print results
    print_detailed_results(results)
    
    print(f"\nEvaluation completed in {end_time - start_time:.2f} seconds")
    
    # Save results
    import json
    with open("pubmedqa_evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to: pubmedqa_evaluation_results.json")
    
    return results

if __name__ == "__main__":
    # Run the evaluation
    results = run_evaluation()