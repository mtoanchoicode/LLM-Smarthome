import os
import json
import pandas as pd
from datasets import Dataset, load_dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness,
    answer_similarity
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from sklearn.metrics import f1_score, precision_score, recall_score
import numpy as np
from typing import List, Dict, Any
import requests
from sentence_transformers import SentenceTransformer
from RAG.bm25 import BM25Retriever
import re

# Add ROUGE and BLEU imports
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class RAGEvaluator:
    def __init__(self, 
                 ollama_url="http://localhost:11434/api/generate",
                 model_name="llama3.2",
                 embedding_model="nomic-embed-text"):
        
        # Initialize LLM and embeddings for RAGAS
        self.llm = LangchainLLMWrapper(Ollama(model=model_name, base_url="http://localhost:11434"))
        self.embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=embedding_model, base_url="http://localhost:11434"))
        
        # Initialize your RAG components
        self.bm25_retriever = BM25Retriever(docs_folder="documents")
        self.ollama_url = ollama_url
        self.model_name = model_name
        
        # Initialize sentence transformer for similarity calculations
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize ROUGE scorer
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        # Initialize BLEU smoothing function
        self.smoothing_function = SmoothingFunction().method1
        
    def load_hotpot_qa_sample(self, n_samples=100):
        """Load a sample of HotpotQA dataset for evaluation"""
        try:
            # Load HotpotQA dataset
            dataset = load_dataset("hotpot_qa", "fullwiki", split="validation")
            sample_dataset = dataset.select(range(min(n_samples, len(dataset))))
            
            eval_data = []
            for item in sample_dataset:
                # Flatten the list of sentence lists
                all_sentences = [sentence for para in item["context"]["sentences"] for sentence in para]
                
                # Filter out empty or non-string sentences and limit to 5
                cleaned_contexts = [s for s in all_sentences if isinstance(s, str) and s.strip()]

                eval_data.append({
                    "question": item["question"],
                    "ground_truth": item["answer"],
                    "contexts": cleaned_contexts
                })
            
            return eval_data
        except Exception as e:
            print(f"Error loading HotpotQA: {e}")
            # Fallback to custom dataset
            return self.create_sample_dataset()

    
    def create_sample_dataset(self):
        """Create a sample dataset for evaluation if HotpotQA is not available"""
        return [
            {
                "question": "What is the capital of France?",
                "ground_truth": "Paris",
                "contexts": ["Paris is the capital and most populous city of France.", 
                           "France is a country in Western Europe.", 
                           "The city of Paris is located in northern France."]
            },
            {
                "question": "How do I turn on the lights in the living room?",
                "ground_truth": "You can turn on the lights by using the light switch or smart home voice command.",
                "contexts": ["Smart home systems allow voice control of lights.",
                           "Light switches are typically located near room entrances.",
                           "Living room lights can be controlled via mobile apps."]
            },
            {
                "question": "What is machine learning?",
                "ground_truth": "Machine learning is a subset of artificial intelligence that enables computers to learn and make decisions from data without being explicitly programmed.",
                "contexts": ["Machine learning is a method of data analysis that automates analytical model building.",
                           "It is a branch of artificial intelligence based on the idea that systems can learn from data.",
                           "Machine learning algorithms build mathematical models based on training data."]
            }
        ]
    
    def get_rag_response(self, question: str, contexts: List[str] = None) -> Dict[str, Any]:
        """Get response from your RAG system"""
        if contexts is None:
            # Use BM25 retriever to get contexts
            retrieved_docs = self.bm25_retriever.get_top_k_docs(question, k=5)
            contexts = retrieved_docs
        
        # Prepare prompt for your RAG system
        context_text = "\n".join(contexts)
        combined_prompt = f"""
        Use the provided context to answer the question accurately.
        
        Context:
        {context_text}
        
        Question: {question}
        Answer:"""
        
        # Make request to Ollama
        payload = {
            "model": self.model_name,
            "prompt": combined_prompt,
            "stream": False
        }
        
        try:
            response = requests.post(self.ollama_url, json=payload, timeout=180)
            if response.status_code == 200:
                result = response.json()
                answer = result.get("response", "").strip()
                return {
                    "answer": answer,
                    "contexts": contexts,
                    "question": question
                }
            else:
                return {
                    "answer": "Error generating response",
                    "contexts": contexts,
                    "question": question
                }
        except Exception as e:
            return {
                "answer": f"Error: {str(e)}",
                "contexts": contexts,
                "question": question
            }
    
    def calculate_rouge_scores(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L)"""
        rouge_scores = {
            'rouge1_f': [],
            'rouge1_p': [],
            'rouge1_r': [],
            'rouge2_f': [],
            'rouge2_p': [],
            'rouge2_r': [],
            'rougeL_f': [],
            'rougeL_p': [],
            'rougeL_r': []
        }
        
        for pred, ref in zip(predictions, references):
            # Calculate ROUGE scores for this prediction-reference pair
            scores = self.rouge_scorer.score(ref, pred)
            
            # ROUGE-1 scores
            rouge_scores['rouge1_f'].append(scores['rouge1'].fmeasure)
            rouge_scores['rouge1_p'].append(scores['rouge1'].precision)
            rouge_scores['rouge1_r'].append(scores['rouge1'].recall)
            
            # ROUGE-2 scores
            rouge_scores['rouge2_f'].append(scores['rouge2'].fmeasure)
            rouge_scores['rouge2_p'].append(scores['rouge2'].precision)
            rouge_scores['rouge2_r'].append(scores['rouge2'].recall)
            
            # ROUGE-L scores
            rouge_scores['rougeL_f'].append(scores['rougeL'].fmeasure)
            rouge_scores['rougeL_p'].append(scores['rougeL'].precision)
            rouge_scores['rougeL_r'].append(scores['rougeL'].recall)
        
        # Calculate mean scores
        return {key: np.mean(values) for key, values in rouge_scores.items()}
    
    def calculate_bleu_scores(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate BLEU scores (BLEU-1, BLEU-2, BLEU-3, BLEU-4)"""
        bleu_scores = {
            'bleu1': [],
            'bleu2': [],
            'bleu3': [],
            'bleu4': []
        }
        
        for pred, ref in zip(predictions, references):
            # Tokenize the sentences
            pred_tokens = pred.lower().split()
            ref_tokens = [ref.lower().split()]  # BLEU expects a list of reference token lists
            
            # Calculate BLEU scores with different n-gram weights
            try:
                # BLEU-1 (unigrams only)
                bleu1 = sentence_bleu(ref_tokens, pred_tokens, weights=(1, 0, 0, 0), 
                                    smoothing_function=self.smoothing_function)
                bleu_scores['bleu1'].append(bleu1)
                
                # BLEU-2 (up to bigrams)
                bleu2 = sentence_bleu(ref_tokens, pred_tokens, weights=(0.5, 0.5, 0, 0), 
                                    smoothing_function=self.smoothing_function)
                bleu_scores['bleu2'].append(bleu2)
                
                # BLEU-3 (up to trigrams)
                bleu3 = sentence_bleu(ref_tokens, pred_tokens, weights=(0.33, 0.33, 0.33, 0), 
                                    smoothing_function=self.smoothing_function)
                bleu_scores['bleu3'].append(bleu3)
                
                # BLEU-4 (up to 4-grams)
                bleu4 = sentence_bleu(ref_tokens, pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), 
                                    smoothing_function=self.smoothing_function)
                bleu_scores['bleu4'].append(bleu4)
                
            except Exception as e:
                # Handle edge cases (empty strings, etc.)
                print(f"Error calculating BLEU for prediction: '{pred}', reference: '{ref}': {e}")
                bleu_scores['bleu1'].append(0.0)
                bleu_scores['bleu2'].append(0.0)
                bleu_scores['bleu3'].append(0.0)
                bleu_scores['bleu4'].append(0.0)
        
        # Calculate mean scores
        return {key: np.mean(values) for key, values in bleu_scores.items()}
    
    def calculate_exact_match(self, predictions: List[str], references: List[str]) -> float:
        """Calculate Exact Match score"""
        exact_matches = sum(1 for pred, ref in zip(predictions, references) 
                          if pred.strip().lower() == ref.strip().lower())
        return exact_matches / len(predictions) if predictions else 0.0
    
    def calculate_f1_score(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate F1, Precision, and Recall scores based on word overlap"""
        f1_scores = []
        precision_scores = []
        recall_scores = []
        
        for pred, ref in zip(predictions, references):
            pred_words = set(pred.lower().split())
            ref_words = set(ref.lower().split())
            
            if len(pred_words) == 0 and len(ref_words) == 0:
                f1_scores.append(1.0)
                precision_scores.append(1.0)
                recall_scores.append(1.0)
            elif len(pred_words) == 0 or len(ref_words) == 0:
                f1_scores.append(0.0)
                precision_scores.append(0.0)
                recall_scores.append(0.0)
            else:
                common_words = pred_words.intersection(ref_words)
                precision = len(common_words) / len(pred_words)
                recall = len(common_words) / len(ref_words)
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                
                f1_scores.append(f1)
                precision_scores.append(precision)
                recall_scores.append(recall)
        
        return {
            "f1": np.mean(f1_scores),
            "precision": np.mean(precision_scores),
            "recall": np.mean(recall_scores)
        }
    
    def prepare_ragas_dataset(self, eval_data: List[Dict]) -> Dataset:
        """Prepare dataset for RAGAS evaluation"""
        ragas_data = []
        
        print("Generating RAG responses for evaluation...")
        for i, item in enumerate(eval_data):
            print(f"Processing item {i+1}/{len(eval_data)}")
            
            # Get RAG response
            rag_result = self.get_rag_response(item["question"], item["contexts"])
            
            ragas_data.append({
                "question": item["question"],
                "answer": rag_result["answer"],
                "contexts": rag_result["contexts"],
                "ground_truth": item["ground_truth"]
            })
        
        return Dataset.from_list(ragas_data)
    
    def evaluate_rag_system(self, n_samples=50):
        """Comprehensive evaluation of the RAG system"""
        print("Starting RAG System Evaluation...")
        
        # Load evaluation data
        print("Loading evaluation dataset...")
        eval_data = self.load_hotpot_qa_sample(n_samples)
        
        # Prepare RAGAS dataset
        ragas_dataset = self.prepare_ragas_dataset(eval_data)
        
        # Define RAGAS metrics
        ragas_metrics = [
            # faithfulness,
            answer_relevancy,
            # context_precision,
            # context_recall,
            # answer_correctness,
            # answer_similarity
        ]
        
        print("Running RAGAS evaluation...")
        # Run RAGAS evaluation
        # try:
        #     ragas_results = evaluate(
        #         dataset=ragas_dataset,
        #         metrics=ragas_metrics,
        #         llm=self.llm,
        #         embeddings=self.embeddings
        #     )
        #     ragas_scores = ragas_results.to_dict()
        # except Exception as e:
        #     print(f"RAGAS evaluation error: {e}")
        #     ragas_scores = {}
        
        # Calculate custom metrics
        print("Calculating custom metrics...")
        predictions = [item["answer"] for item in ragas_dataset]
        references = [item["ground_truth"] for item in ragas_dataset]
        print(f"Number of predictions: {len(predictions)}")
        print(f"Number of references: {len(references)}")
        print(predictions[:3])  # Debug: print first 3 predictions
        print(references[:3])
        exact_match = self.calculate_exact_match(predictions, references)
        f1_metrics = self.calculate_f1_score(predictions, references)
        print(f"Exact Match: {exact_match:.4f}")
        print(f"F1 Score: {f1_metrics['f1']:.4f}, Precision: {f1_metrics['precision']:.4f}, Recall: {f1_metrics['recall']:.4f}")
        # Calculate ROUGE scores
        print("Calculating ROUGE scores...")
        rouge_scores = self.calculate_rouge_scores(predictions, references)
        print(f"ROUGE scores: {rouge_scores}")
        
        # Calculate BLEU scores
        print("Calculating BLEU scores...")
        bleu_scores = self.calculate_bleu_scores(predictions, references)
        print(f"BLEU scores: {bleu_scores}")
        
        # Combine all results
        evaluation_results = {
            "dataset_size": len(eval_data),
            "exact_match": exact_match,
            "f1_score": f1_metrics["f1"],
            "precision": f1_metrics["precision"],
            "recall": f1_metrics["recall"],
            # **rouge_scores,
            # **bleu_scores,
            # **ragas_scores
        }
        
        return evaluation_results, ragas_dataset
    
    def print_evaluation_report(self, results: Dict[str, float], dataset: Dataset = None):
        """Print a comprehensive evaluation report"""
        print("\n" + "="*60)
        print("RAG SYSTEM EVALUATION REPORT")
        print("="*60)
        
        print(f"\nDataset Size: {results.get('dataset_size', 'N/A')}")
        
        print("\n--- RETRIEVAL METRICS ---")
        print(f"Context Precision: {results.get('context_precision', 'N/A'):.4f}")
        print(f"Context Recall: {results.get('context_recall', 'N/A'):.4f}")
        print(f"Context Relevancy: {results.get('context_relevancy', 'N/A'):.4f}")
        
        print("\n--- GENERATION METRICS ---")
        print(f"Faithfulness: {results.get('faithfulness', 'N/A'):.4f}")
        print(f"Answer Relevancy: {results.get('answer_relevancy', 'N/A'):.4f}")
        print(f"Answer Correctness: {results.get('answer_correctness', 'N/A'):.4f}")
        print(f"Answer Similarity: {results.get('answer_similarity', 'N/A'):.4f}")
        
        print("\n--- ROUGE METRICS ---")
        print(f"ROUGE-1 F1: {results.get('rouge1_f', 'N/A'):.4f}")
        print(f"ROUGE-1 Precision: {results.get('rouge1_p', 'N/A'):.4f}")
        print(f"ROUGE-1 Recall: {results.get('rouge1_r', 'N/A'):.4f}")
        print(f"ROUGE-2 F1: {results.get('rouge2_f', 'N/A'):.4f}")
        print(f"ROUGE-2 Precision: {results.get('rouge2_p', 'N/A'):.4f}")
        print(f"ROUGE-2 Recall: {results.get('rouge2_r', 'N/A'):.4f}")
        print(f"ROUGE-L F1: {results.get('rougeL_f', 'N/A'):.4f}")
        print(f"ROUGE-L Precision: {results.get('rougeL_p', 'N/A'):.4f}")
        print(f"ROUGE-L Recall: {results.get('rougeL_r', 'N/A'):.4f}")
        
        print("\n--- BLEU METRICS ---")
        print(f"BLEU-1: {results.get('bleu1', 'N/A'):.4f}")
        print(f"BLEU-2: {results.get('bleu2', 'N/A'):.4f}")
        print(f"BLEU-3: {results.get('bleu3', 'N/A'):.4f}")
        print(f"BLEU-4: {results.get('bleu4', 'N/A'):.4f}")
        
        print("\n--- CUSTOM METRICS ---")
        print(f"Exact Match: {results.get('exact_match', 'N/A'):.4f}")
        print(f"F1 Score: {results.get('f1_score', 'N/A'):.4f}")
        print(f"Precision: {results.get('precision', 'N/A'):.4f}")
        print(f"Recall: {results.get('recall', 'N/A'):.4f}")
        
        if dataset:
            print("\n--- SAMPLE PREDICTIONS ---")
            for i in range(min(3, len(dataset))):
                item = dataset[i]
                print(f"\nExample {i+1}:")
                print(f"Question: {item['question']}")
                print(f"Ground Truth: {item['ground_truth']}")
                print(f"Generated Answer: {item['answer'][:100]}...")
        
        print("\n" + "="*60)
    
    def save_results(self, results: Dict[str, float], dataset: Dataset, output_file="rag_evaluation_results.json"):
        """Save evaluation results to file"""
        # Convert dataset to list for JSON serialization
        dataset_list = [dict(item) for item in dataset]
        
        output_data = {
            "evaluation_metrics": results,
            "sample_predictions": dataset_list[:10]  # Save first 10 examples
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"Results saved to {output_file}")


def main():
    print("Starting RAG System Evaluation...")
    """Main evaluation function"""
    # Initialize evaluator
    evaluator = RAGEvaluator()
    
    # Run evaluation
    results, dataset = evaluator.evaluate_rag_system(n_samples=5)  # Start with small sample
    
    # Print report
    evaluator.print_evaluation_report(results, dataset)
    
    # Save results
    # evaluator.save_results(results, dataset)

if __name__ == "__main__":
    main()