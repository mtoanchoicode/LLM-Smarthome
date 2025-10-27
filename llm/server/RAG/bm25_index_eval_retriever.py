import pickle
import numpy as np
from nltk.tokenize import word_tokenize
from typing import List, Tuple, Dict, Set

class NDARetriever:
    def __init__(self, index_path="./nda_bm25_index.pkl"):
        """
        Initialize the NDA retriever with pre-built BM25 index
        """
        with open(index_path, "rb") as f:
            data = pickle.load(f)
            self.bm25 = data["bm25"]
            self.documents = data["documents"]
            self.chunk_ids = data["chunk_ids"]
            self.ground_truth = data["ground_truth"]
            self.labels = data["labels"]
        
        print(f"Loaded NDA retriever with {len(self.documents)} chunks")
        print(f"Available hypotheses: {len(self.labels)}")

    def retrieve(self, query: str, k: int = 10) -> List[Tuple[str, str, float]]:
        """
        Retrieve top-k chunks for a given query
        
        Returns:
            List of (chunk_id, chunk_text, score) tuples
        """
        tokenized_query = word_tokenize(query.lower())
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k results
        ranked_indices = np.argsort(scores)[::-1][:k]
        
        results = []
        for idx in ranked_indices:
            chunk_id = self.chunk_ids[idx]
            chunk_text = self.documents[idx]
            score = scores[idx]
            results.append((chunk_id, chunk_text, score))
        
        return results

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

    def evaluate_retrieval(self, hypothesis_key: str, k_values: List[int] = [1, 3, 5, 10]) -> Dict[str, Dict[int, float]]:
        """
        Evaluate retrieval performance for a specific hypothesis
        
        Returns:
            Dictionary with precision@k and recall@k metrics
        """
        hypothesis_text = self.get_hypothesis_text(hypothesis_key)
        if not hypothesis_text:
            return {}
        
        ground_truth_chunks = self.get_ground_truth(hypothesis_key)
        if not ground_truth_chunks:
            return {}
        
        # Retrieve chunks using hypothesis as query
        max_k = max(k_values)
        retrieved_results = self.retrieve(hypothesis_text, k=max_k)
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

    def evaluate_all_hypotheses(self, k_values: List[int] = [1, 3, 5, 10]) -> Dict[str, Dict[str, Dict[int, float]]]:
        """
        Evaluate retrieval performance for all hypotheses
        
        Returns:
            Dictionary with results for each hypothesis
        """
        all_results = {}
        
        for hypothesis_key in self.labels.keys():
            if hypothesis_key in self.ground_truth and self.ground_truth[hypothesis_key]:
                metrics = self.evaluate_retrieval(hypothesis_key, k_values)
                if metrics:
                    all_results[hypothesis_key] = metrics
        
        return all_results

    def print_evaluation_summary(self, results: Dict[str, Dict[str, Dict[int, float]]], k_values: List[int] = [1, 3, 5, 10]):
        """
        Print a summary of evaluation results
        """
        if not results:
            print("No evaluation results to display.")
            return
        
        print("\n" + "="*80)
        print("RETRIEVAL EVALUATION SUMMARY")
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

    def demo_retrieval(self, hypothesis_key: str, k: int = 5):
        """
        Demonstrate retrieval for a specific hypothesis
        """
        hypothesis_text = self.get_hypothesis_text(hypothesis_key)
        ground_truth_chunks = self.get_ground_truth(hypothesis_key)
        
        print(f"\n" + "="*80)
        print(f"DEMO: Retrieval for {hypothesis_key}")
        print("="*80)
        print(f"Query (Hypothesis): {hypothesis_text}")
        print(f"Ground Truth Chunks: {len(ground_truth_chunks)}")
        print(f"Ground Truth IDs: {sorted(ground_truth_chunks)}")
        
        # Get retrieval results
        results = self.retrieve(hypothesis_text, k=k)
        
        print(f"\nTop-{k} Retrieved Chunks:")
        print("-" * 80)
        
        for i, (chunk_id, chunk_text, score) in enumerate(results, 1):
            is_relevant = chunk_id in ground_truth_chunks
            relevance_marker = "✓" if is_relevant else "✗"
            
            print(f"{i}. [{relevance_marker}] {chunk_id} (score: {score:.4f})")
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