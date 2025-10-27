import json
import nltk
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
from sentence_transformers import SentenceTransformer, CrossEncoder
from typing import List, Tuple, Dict, Set
import statistics
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer

# Download required NLTK data
try:
    nltk.download("punkt", quiet=True)
except:
    pass

class JSONLRetrievalEvaluator:
    def __init__(self):
        """Initialize the retrieval evaluator with models"""
        print("Loading models...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        print("Models loaded successfully!")
    
    def build_index_for_record(self, record: dict) -> dict:
        """Build FAISS and BM25 indices for a single record"""
        # Extract all sentences from passages
        documents = []
        sentence_to_passage = {}  # Track which passage each sentence belongs to
        
        for passage_idx, passage in enumerate(record['passages']):
            for sentence_idx, sentence in enumerate(passage['sentences']):
                documents.append(sentence)
                sentence_to_passage[len(documents) - 1] = {
                    'passage_idx': passage_idx,
                    'sentence_idx': sentence_idx,
                    'title': passage['title'],
                    'sentence': sentence
                }
        
        if not documents:
            return None
        
        # Build BM25 index
        tokenized_corpus = [word_tokenize(doc.lower()) for doc in documents]
        bm25 = BM25Okapi(tokenized_corpus)
        
        # Build FAISS index
        embeddings = self.embedding_model.encode(documents)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        dimension = embeddings.shape[1]
        faiss_index = faiss.IndexFlatIP(dimension)
        faiss_index.add(embeddings.astype('float32'))
        
        return {
            'bm25': bm25,
            'faiss_index': faiss_index,
            'embeddings': embeddings,
            'documents': documents,
            'sentence_to_passage': sentence_to_passage,
            'tokenized_corpus': tokenized_corpus
        }
    
    def retrieve_tfidf(self, query: str, index_data: dict, k: int = 20) -> List[Tuple[int, float]]:
        """Retrieve using TF-IDF"""
        # Initialize TF-IDF vectorizer
        vectorizer = TfidfVectorizer(tokenizer=word_tokenize, lowercase=True)
        
        # Compute TF-IDF matrix for the corpus
        tfidf_matrix = vectorizer.fit_transform(index_data['documents'])
        
        # Transform the query into a TF-IDF vector
        query_vector = vectorizer.transform([query])
        
        # Compute cosine similarity between query and documents
        scores = np.dot(query_vector, tfidf_matrix.T).toarray()[0]
        
        # Get top k indices and scores
        ranked_indices = np.argsort(scores)[::-1][:k]
        return [(int(idx), float(scores[idx])) for idx in ranked_indices]
    
    def retrieve_bm25(self, query: str, index_data: dict, k: int = 20) -> List[Tuple[int, float]]:
        """Retrieve using BM25"""
        tokenized_query = word_tokenize(query.lower())
        scores = index_data['bm25'].get_scores(tokenized_query)
        ranked_indices = np.argsort(scores)[::-1][:k]
        return [(idx, scores[idx]) for idx in ranked_indices]
    
    def retrieve_semantic(self, query: str, index_data: dict, k: int = 20) -> List[Tuple[int, float]]:
        """Retrieve using semantic search (FAISS)"""
        query_embedding = self.embedding_model.encode([query])
        query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
        
        scores, indices = index_data['faiss_index'].search(query_embedding.astype('float32'), k)
        return [(indices[0][i], scores[0][i]) for i in range(len(indices[0]))]
    
    def merge_results(self, bm25_results: List[Tuple[int, float]], 
                     semantic_results: List[Tuple[int, float]], 
                     k: int = 60) -> List[Tuple[int, float]]:
        """Merge BM25 and semantic search results using Reciprocal Rank Fusion (RRF)"""
        
        # Create rank-based dictionaries
        bm25_ranks = {idx: rank + 1 for rank, (idx, _) in enumerate(bm25_results)}
        semantic_ranks = {idx: rank + 1 for rank, (idx, _) in enumerate(semantic_results)}
        
        # Get all unique document indices
        all_indices = set(bm25_ranks.keys()) | set(semantic_ranks.keys())
        
        # Calculate RRF scores
        rrf_scores = {}
        for idx in all_indices:
            rrf_score = 0
            
            # Add BM25 RRF contribution
            if idx in bm25_ranks:
                rrf_score += 1 / (k + bm25_ranks[idx])
            
            # Add semantic RRF contribution  
            if idx in semantic_ranks:
                rrf_score += 1 / (k + semantic_ranks[idx])
            
            rrf_scores[idx] = rrf_score
        
        # Sort by RRF score (higher is better)
        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results

    def merge_results_alpha(self, bm25_results: List[Tuple[int, float]], 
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
                      index_data: dict, top_k: int = 10) -> List[Tuple[int, str, float]]:
        """Rerank candidates using cross-encoder"""
        if not candidates:
            return []
        
        # Prepare query-document pairs for reranking
        query_doc_pairs = []
        candidate_info = []
        
        for idx, _ in candidates[:top_k * 2]:  # Take more for reranking
            chunk_text = index_data['documents'][idx]
            query_doc_pairs.append([query, chunk_text])
            candidate_info.append((idx, chunk_text))
        
        if not query_doc_pairs:
            return []
        
        # Get reranking scores
        rerank_scores = self.reranker.predict(query_doc_pairs)
        
        # Combine with candidate info and sort
        reranked_results = []
        for i, (idx, chunk_text) in enumerate(candidate_info):
            rerank_score = float(rerank_scores[i])
            reranked_results.append((idx, chunk_text, rerank_score))
        
        # Sort by rerank score and return top k
        reranked_results.sort(key=lambda x: x[2], reverse=True)
        return reranked_results[:top_k]
    
    def retrieve_hybrid(self, query: str, index_data: dict, k: int = 10, 
                       alpha: float = 0.5, use_reranking: bool = True) -> List[Tuple[int, str, float]]:
        """Retrieve using hybrid approach with optional reranking"""
        # Step 1: Get initial candidates
        bm25_results = self.retrieve_bm25(query, index_data, k=k)
        semantic_results = self.retrieve_semantic(query, index_data, k=k)
        
        # Step 2: Merge results
        merged_results = self.merge_results_alpha(bm25_results, semantic_results, alpha=alpha)
        
        # Step 3: Optional reranking
        if use_reranking:
            return self.rerank_results(query, merged_results, index_data, top_k=k)
        else:
            # Return without reranking
            results = []
            for idx, score in merged_results[:k]:
                chunk_text = index_data['documents'][idx]
                results.append((idx, chunk_text, score))
            return results
    
    def filter_by_score_threshold(self, results: List[Tuple[int, str, float]], 
                                 threshold: float = 0.5) -> List[Tuple[int, str, float]]:
        """Filter results by score threshold"""
        return [result for result in results if result[2] >= threshold]
    
    def calculate_metrics(self, retrieved_sentences: List[str], 
                         gold_sentences: List[str], k: int) -> Dict[str, float]:
        """Calculate Precision@k, Recall@k, F1@k, and Accuracy"""
        retrieved_set = set(retrieved_sentences[:k])
        gold_set = set(gold_sentences)
        
        # True positives: sentences that are both retrieved and in gold
        true_positives = len(retrieved_set.intersection(gold_set))
        
        # Precision@k = TP / k (or number of retrieved if less than k)
        precision_k = true_positives / len(retrieved_set) if len(retrieved_set) > 0 else 0.0
        
        # Recall@k = TP / total_relevant
        recall_k = true_positives / len(gold_set) if len(gold_set) > 0 else 0.0
        
        # F1@k = 2 * (precision * recall) / (precision + recall)
        f1_k = 2 * (precision_k * recall_k) / (precision_k + recall_k) if (precision_k + recall_k) > 0 else 0.0
        
        # Accuracy = TP / (TP + FP + FN)
        false_positives = len(retrieved_set - gold_set)
        false_negatives = len(gold_set - retrieved_set)
        total_predictions = true_positives + false_positives + false_negatives
        accuracy = true_positives / total_predictions if total_predictions > 0 else 0.0
        
        return {
            'precision_k': precision_k,
            'recall_k': recall_k,
            'f1_k': f1_k,
            'accuracy': accuracy,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives
        }
    
    def evaluate_single_record(self, record: dict, k_values: List[int] = [1, 3, 5]) -> Dict[str, Dict[int, Dict[str, float]]]:
        """Evaluate a single record with different k values and approaches"""
        # Build index for this record
        index_data = self.build_index_for_record(record)
        if not index_data:
            return {}
        
        query = record['input']
        gold_sentences = record['output'][0]['selected_sentences']
        
        results = {}
        
        # Evaluate different approaches
        approaches = ['tfidf', 'bm25','vectorstore', 'hybrid']
        
        for approach in approaches:
            results[approach] = {}
            
            for k in k_values:
                # Retrieve based on approach
                if approach == 'vectorstore':
                    # Pure semantic search - no reranking, just top k
                    semantic_results = self.retrieve_semantic(query, index_data, k=k)
                    retrieved_sentences = [index_data['documents'][idx] for idx, _ in semantic_results]
                
                elif approach == 'bm25':
                    # Pure BM25 - no reranking, just top k
                    bm25_results = self.retrieve_bm25(query, index_data, k=k)
                    retrieved_sentences = [index_data['documents'][idx] for idx, _ in bm25_results]
                
                elif approach == 'tfidf':
                    tfidf_results = self.retrieve_tfidf(query, index_data, k=k)
                    retrieved_sentences = [index_data['documents'][idx] for idx, _ in tfidf_results]
                
                elif approach == 'hybrid':
                    # Hybrid approach with reranking
                    hybrid_results = self.retrieve_hybrid(query, index_data, k=k, alpha=0.4, use_reranking=True)
                    retrieved_sentences = [result[1] for result in hybrid_results]
                
                # Calculate metrics
                metrics = self.calculate_metrics(retrieved_sentences, gold_sentences, k)
                results[approach][k] = metrics
        
        return results
    
    def evaluate_jsonl_file(self, jsonl_file_path: str, k_values: List[int] = [1, 3, 5]) -> Dict[str, Dict[str, Dict[int, float]]]:
        """Evaluate all records in a JSONL file"""
        print(f"Loading data from {jsonl_file_path}...")
        
        # Load JSONL file
        records = []
        with open(jsonl_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        
        print(f"Found {len(records)} records to evaluate")
        records = records[:50]  # Limit to first 100 records for testing

        # Store results for each approach and k value
        all_results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        
        # Process each record
        for i, record in enumerate(records):
            print(f"Processing record {i+1}/{len(records)}...")
            
            record_results = self.evaluate_single_record(record, k_values)
            
            # Aggregate results
            for approach in record_results:
                for k in record_results[approach]:
                    metrics = record_results[approach][k]
                    for metric_name, metric_value in metrics.items():
                        all_results[approach][metric_name][k].append(metric_value)
        
        # Calculate average metrics
        final_results = {}
        for approach in all_results:
            final_results[approach] = {}
            for metric_name in all_results[approach]:
                final_results[approach][metric_name] = {}
                for k in all_results[approach][metric_name]:
                    values = all_results[approach][metric_name][k]
                    final_results[approach][metric_name][k] = {
                        'mean': statistics.mean(values),
                        'std': statistics.stdev(values) if len(values) > 1 else 0.0,
                        'count': len(values)
                    }
        
        return final_results
    
    def print_evaluation_results(self, results: Dict[str, Dict[str, Dict[int, Dict[str, float]]]]):
        """Print evaluation results in a formatted way"""
        print("\n" + "="*80)
        print("RETRIEVAL SYSTEM EVALUATION RESULTS")
        print("="*80)
        
        approaches = ['tfidf', 'bm25','vectorstore', 'hybrid']
        approach_names = {
            'tfidf': 'Pure TF-IDF',
            'bm25': 'Pure BM25',
            'vectorstore': 'Pure Semantic Search (FAISS)',
            'hybrid': 'Hybrid (BM25 + Semantic + Reranking)',
            
        }
        
        for approach in approaches:
            if approach in results:
                print(f"\n{approach_names[approach]}")
                print("-" * 60)
                
                # Print header
                print(f"{'Metric':<15} {'k=1':<12} {'k=3':<12} {'k=5':<12}")
                print("-" * 60)
                
                # Print main metrics
                main_metrics = ['precision_k', 'recall_k', 'f1_k', 'accuracy']
                for metric in main_metrics:
                    if metric in results[approach]:
                        row = f"{metric:<15}"
                        for k in [1, 3, 5]:
                            if k in results[approach][metric]:
                                mean_val = results[approach][metric][k]['mean']
                                std_val = results[approach][metric][k]['std']
                                row += f"{mean_val:.3f}±{std_val:.3f} "
                            else:
                                row += f"{'N/A':<12}"
                        print(row)
                
                # Print count info
                if 'precision_k' in results[approach] and 1 in results[approach]['precision_k']:
                    count = results[approach]['precision_k'][1]['count']
                    print(f"\nEvaluated on {count} records")

# Example usage
if __name__ == "__main__":
    # Initialize evaluator
    evaluator = JSONLRetrievalEvaluator()
    
    # Evaluate JSONL file
    jsonl_file = "./eval_data/clapnq/clapnq_train_answerable.jsonl"
    k_values = [1, 3, 5]
    
    try:
        results = evaluator.evaluate_jsonl_file(jsonl_file, k_values)
        evaluator.print_evaluation_results(results)
        
        # Save results to JSON file
        with open("evaluation_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nDetailed results saved to 'evaluation_results.json'")
        
    except FileNotFoundError:
        print(f"Error: File '{jsonl_file}' not found!")
        print("Please make sure your test.jsonl file is in the current directory.")
    except Exception as e:
        print(f"Error during evaluation: {e}")
        raise