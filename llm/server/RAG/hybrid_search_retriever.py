import pickle
import numpy as np
from nltk.tokenize import word_tokenize
from sentence_transformers import SentenceTransformer, CrossEncoder
from typing import List, Tuple, Dict, Set

class HybridNDARetriever:
    def __init__(self, index_path="./nda_hybrid_index.pkl"):
        """
        Initialize the hybrid NDA retriever with BM25 + FAISS + Cross-encoder reranking
        """
        print("Loading hybrid index...")
        with open(index_path, "rb") as f:
            data = pickle.load(f)
            self.bm25 = data["bm25"]
            self.faiss_index = data["faiss_index"]
            self.embeddings = data["embeddings"]
            self.documents = data["documents"]
            self.chunk_ids = data["chunk_ids"]
            self.ground_truth = data["ground_truth"]
            self.labels = data["labels"]
        
        # Load models
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        print("Loading cross-encoder reranker...")
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        print(f"Loaded hybrid NDA retriever with {len(self.documents)} chunks")
        print(f"Available hypotheses: {len(self.labels)}")

    def retrieve_bm25(self, query: str, k: int = 20) -> List[Tuple[int, float]]:
        """
        Retrieve using BM25
        Returns list of (index, score) tuples
        """
        tokenized_query = word_tokenize(query.lower())
        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = np.argsort(scores)[::-1][:k]
        return [(idx, scores[idx]) for idx in ranked_indices]

    def retrieve_semantic(self, query: str, k: int = 20) -> List[Tuple[int, float]]:
        """
        Retrieve using semantic search (FAISS)
        Returns list of (index, score) tuples
        """
        query_embedding = self.embedding_model.encode([query])
        query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
        
        scores, indices = self.faiss_index.search(query_embedding.astype('float32'), k)
        return [(indices[0][i], scores[0][i]) for i in range(len(indices[0]))]

    def merge_results(self, bm25_results: List[Tuple[int, float]], 
                     semantic_results: List[Tuple[int, float]], 
                     alpha: float = 0.5) -> List[Tuple[int, float]]:
        """
        Merge BM25 and semantic search results using weighted score combination
        alpha: weight for BM25 (1-alpha for semantic)
        """
        # Normalize scores to [0, 1] range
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
        
        # Combine scores
        combined_scores = {}
        
        # Add BM25 scores
        for idx, score in bm25_norm:
            combined_scores[idx] = alpha * score
        
        # Add semantic scores
        for idx, score in semantic_norm:
            if idx in combined_scores:
                combined_scores[idx] += (1 - alpha) * score
            else:
                combined_scores[idx] = (1 - alpha) * score
        
        # Sort by combined score
        sorted_results = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results

    def rerank_results(self, query: str, candidates: List[Tuple[int, float]], 
                      top_k: int = 10) -> List[Tuple[str, str, float]]:
        """
        Rerank candidates using cross-encoder
        Returns list of (chunk_id, chunk_text, rerank_score) tuples
        """
        if not candidates:
            return []
        
        # Prepare query-document pairs for reranking
        query_doc_pairs = []
        candidate_info = []
        
        for idx, _ in candidates[:top_k * 2]:  # Take more for reranking
            chunk_text = self.documents[idx]
            chunk_id = self.chunk_ids[idx]
            query_doc_pairs.append([query, chunk_text])
            candidate_info.append((chunk_id, chunk_text, idx))
        
        if not query_doc_pairs:
            return []
        
        # Get reranking scores
        rerank_scores = self.reranker.predict(query_doc_pairs)
        
        # Combine with candidate info and sort
        reranked_results = []
        for i, (chunk_id, chunk_text, idx) in enumerate(candidate_info):
            rerank_score = float(rerank_scores[i])
            reranked_results.append((chunk_id, chunk_text, rerank_score))
        
        # Sort by rerank score and return top k
        reranked_results.sort(key=lambda x: x[2], reverse=True)
        return reranked_results[:top_k]

    def retrieve(self, query: str, k: int = 10, alpha: float = 0.5, search_mode: str = 'semantic') -> List[Tuple[str, str, float]]:
        """
        Retrieve using specified search mode (hybrid, bm25, or semantic) with reranking
        
        Args:
            query: search query
            k: number of final results
            alpha: weight for BM25 vs semantic (0.5 = equal weight, ignored if search_mode != 'hybrid')
            search_mode: 'hybrid', 'bm25', or 'semantic'
        
        Returns:
            List of (chunk_id, chunk_text, rerank_score) tuples
        """
        if search_mode not in ['hybrid', 'bm25', 'semantic']:
            raise ValueError("search_mode must be 'hybrid', 'bm25', or 'semantic'")
        
        # Step 1: Retrieve initial candidates
        if search_mode == 'bm25':
            candidates = self.retrieve_bm25(query, k=20)
        elif search_mode == 'semantic':
            candidates = self.retrieve_semantic(query, k=20)
        else:  # hybrid
            bm25_results = self.retrieve_bm25(query, k=20)
            semantic_results = self.retrieve_semantic(query, k=20)
            candidates = self.merge_results(bm25_results, semantic_results, alpha)
        
        # Step 2: Rerank using cross-encoder
        final_results = self.rerank_results(query, candidates, top_k=k)
        
        return final_results

    def get_ground_truth(self, hypothesis_key: str) -> Set[str]:
        """
        Get ground truth chunk IDs for a hypothesis
        """
        return self.ground_truth.get(hypothesis_key, set())

    def get_hypothesis_text(self, hypothesis_key: str) -> str:
        """
        Get hypothesis text for a given key
        """
        return self.labels.get(hypothesis_key, {}).get('hypothesis', '')

    def evaluate_retrieval(self, hypothesis_key: str, k_values: List[int] = [1, 3, 5, 10], 
                          alpha: float = 0.5, search_mode: str = 'semantic') -> Dict[str, Dict[int, float]]:
        """
        Evaluate retrieval performance for a specific hypothesis
        
        Args:
            hypothesis_key: key for the hypothesis
            k_values: list of k values for evaluation
            alpha: weight for BM25 vs semantic (ignored if search_mode != 'hybrid')
            search_mode: 'hybrid', 'bm25', or 'semantic'
        
        Returns:
            Dictionary with precision and recall metrics for each k
        """
        hypothesis_text = self.get_hypothesis_text(hypothesis_key)
        if not hypothesis_text:
            return {}
        
        ground_truth_chunks = self.get_ground_truth(hypothesis_key)
        if not ground_truth_chunks:
            return {}
        
        # Retrieve chunks using hypothesis as query
        max_k = max(k_values)
        retrieved_results = self.retrieve(hypothesis_text, k=max_k, alpha=alpha, search_mode=search_mode)
        retrieved_chunk_ids = [chunk_id for chunk_id, _, _ in retrieved_results]
        
        metrics = {'precision': {}, 'recall': {}}
        
        for k in k_values:
            # Get top-k retrieved chunk IDs
            top_k_retrieved = set(retrieved_chunk_ids[:k])
            
            # Calculate metrics
            true_positives = len(top_k_retrieved.intersection(ground_truth_chunks))
            
            # Precision@k = TP / k
            precision_k = true_positives / k if k > 0 else 0.0
            
            # Recall@k = TP / total_relevant
            recall_k = true_positives / len(ground_truth_chunks) if len(ground_truth_chunks) > 0 else 0.0
            
            metrics['precision'][k] = precision_k
            metrics['recall'][k] = recall_k
        
        return metrics

    def evaluate_all_hypotheses(self, k_values: List[int] = [1, 3, 5, 10], 
                               alpha: float = 0.5, search_mode: str = 'semantic') -> Dict[str, Dict[str, Dict[int, float]]]:
        """
        Evaluate retrieval performance for all hypotheses
        
        Args:
            k_values: list of k values for evaluation
            alpha: weight for BM25 vs semantic (ignored if search_mode != 'hybrid')
            search_mode: 'hybrid', 'bm25', or 'semantic'
        
        Returns:
            Dictionary with metrics for each hypothesis
        """
        all_results = {}
        
        print(f"Evaluating {len([k for k in self.labels.keys() if k in self.ground_truth and self.ground_truth[k]])} hypotheses...")
        
        for i, hypothesis_key in enumerate(self.labels.keys()):
            if hypothesis_key in self.ground_truth and self.ground_truth[hypothesis_key]:
                if i % 10 == 0:
                    print(f"Processing hypothesis {i+1}...")
                
                metrics = self.evaluate_retrieval(hypothesis_key, k_values, alpha, search_mode)
                if metrics:
                    all_results[hypothesis_key] = metrics
        
        return all_results

    def print_evaluation_summary(self, results: Dict[str, Dict[str, Dict[int, float]]], 
                                k_values: List[int] = [1, 3, 5, 10]):
        """
        Print a summary of evaluation results
        """
        if not results:
            print("No evaluation results to display.")
            return
        
        print("\n" + "="*80)
        print("HYBRID RETRIEVAL EVALUATION SUMMARY")
        print("="*80)
        
        # Calculate averages
        avg_precision = {k: [] for k in k_values}
        avg_recall = {k: [] for k in k_values}
        
        for hypothesis_key, metrics in results.items():
            for k in k_values:
                if k in metrics['precision']:
                    avg_precision[k].append(metrics['precision'][k])
                if k in metrics['recall']:
                    avg_recall[k].append(metrics['recall'][k])
        
        print(f"\nAverage Performance across {len(results)} hypotheses:")
        print("-" * 60)
        print(f"{'Metric':<15} {'@1':<8} {'@3':<8} {'@5':<8} {'@10':<8}")
        print("-" * 60)
        
        # Precision row
        precision_row = "Precision"
        for k in k_values:
            if avg_precision[k]:
                avg_p = np.mean(avg_precision[k])
                precision_row += f"{avg_p:<8.3f}"
            else:
                precision_row += f"{'N/A':<8}"
        print(precision_row)
        
        # Recall row
        recall_row = "Recall"
        for k in k_values:
            if avg_recall[k]:
                avg_r = np.mean(avg_recall[k])
                recall_row += f"{avg_r:<8.3f}"
            else:
                recall_row += f"{'N/A':<8}"
        print(recall_row)
        
        print("\n" + "="*80)
        
        # Show individual results for first few hypotheses
        print(f"\nIndividual Results (showing first 5):")
        print("-" * 80)
        
        for i, (hypothesis_key, metrics) in enumerate(results.items()):
            if i >= 5:  # Show only first 5
                break
                
            hypothesis_text = self.get_hypothesis_text(hypothesis_key)
            print(f"\n{hypothesis_key}: {hypothesis_text[:60]}...")
            print(f"Ground truth chunks: {len(self.get_ground_truth(hypothesis_key))}")
            
            for metric_type in ['precision', 'recall']:
                row = f"{metric_type.capitalize():<12}"
                for k in k_values:
                    if k in metrics[metric_type]:
                        value = metrics[metric_type][k]
                        row += f"{value:<8.3f}"
                    else:
                        row += f"{'N/A':<8}"
                print(row)

    def demo_retrieval(self, hypothesis_key: str, k: int = 5, alpha: float = 0.5, search_mode: str = 'semantic'):
        """
        Demonstrate retrieval for a specific hypothesis
        
        Args:
            hypothesis_key: key for the hypothesis
            k: number of results to retrieve
            alpha: weight for BM25 vs semantic (ignored if search_mode != 'hybrid')
            search_mode: 'hybrid', 'bm25', or 'semantic'
        """
        hypothesis_text = self.get_hypothesis_text(hypothesis_key)
        ground_truth_chunks = self.get_ground_truth(hypothesis_key)
        
        print(f"\n" + "="*80)
        print(f"DEMO: {search_mode.capitalize()} Retrieval for {hypothesis_key}")
        print("="*80)
        print(f"Query (Hypothesis): {hypothesis_text}")
        print(f"Ground Truth Chunks: {len(ground_truth_chunks)}")
        print(f"Ground Truth IDs: {sorted(ground_truth_chunks)}")
        if search_mode == 'hybrid':
            print(f"Hybrid weight (α): {alpha} (BM25={alpha}, Semantic={1-alpha})")
        
        # Get retrieval results
        results = self.retrieve(hypothesis_text, k=k, alpha=alpha, search_mode=search_mode)
        
        print(f"\nTop-{k} Retrieved Chunks (after reranking):")
        print("-" * 80)
        
        for i, (chunk_id, chunk_text, score) in enumerate(results, 1):
            is_relevant = chunk_id in ground_truth_chunks
            relevance_marker = "✓" if is_relevant else "✗"
            
            print(f"{i}. [{relevance_marker}] {chunk_id} (rerank score: {score:.4f})")
            print(f"   Text: {chunk_text[:100]}...")
            print()
        
        # Calculate metrics for this demo
        retrieved_ids = set(chunk_id for chunk_id, _, _ in results)
        true_positives = len(retrieved_ids.intersection(ground_truth_chunks))
        precision = true_positives / k
        recall = true_positives / len(ground_truth_chunks) if ground_truth_chunks else 0
        
        print(f"Metrics for top-{k}:")
        print(f"Precision@{k}: {precision:.3f}")
        print(f"Recall@{k}: {recall:.3f}")
        print("="*80)