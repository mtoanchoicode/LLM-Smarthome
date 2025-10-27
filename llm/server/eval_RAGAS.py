"""
NDA Dataset Evaluation Script with RAGAS

This script evaluates the HybridNDARetriever on the NDA dataset using RAGAS metrics:
- Context Precision (NonLLMContextPrecisionWithReference)
- Context Recall (LLMContextRecall)

Usage:
    python ragas_eval_NDA.py [--dataset nda_dataset.json] [--index nda_hybrid_index.pkl] [--evaluate] [--demo hypothesis_key]
"""
from langchain_openai import ChatOpenAI
import argparse
import os
import sys
import json
import asyncio
import numpy as np
from ragas import SingleTurnSample
from ragas.metrics import NonLLMContextPrecisionWithReference, NonLLMContextRecall
from ragas.llms import LangchainLLMWrapper
from langchain_community.llms import LlamaCpp
from RAG.hybrid_search_retriever import HybridNDARetriever
from RAG.hybrid_search_index_builder import load_nda_dataset
from langchain_community.llms import Ollama

async def evaluate_ragas_single_hypothesis(retriever, hypothesis_key: str, k: int = 5, alpha: float = 0.5):
    """
    Evaluate a single hypothesis using RAGAS Context Precision and Non-LLM Context Recall
    """
    hypothesis_text = retriever.get_hypothesis_text(hypothesis_key)
    ground_truth_chunks = retriever.get_ground_truth(hypothesis_key)
    
    if not hypothesis_text or not ground_truth_chunks:
        return None
    
    # Retrieve chunks using the hybrid retriever
    retrieved_results = retriever.retrieve(hypothesis_text, k=k, alpha=alpha)
    retrieved_contexts = [chunk_text for _, chunk_text, _ in retrieved_results]
    retrieved_chunk_ids = [chunk_id for chunk_id, _, _ in retrieved_results]
    
    # Get ground truth texts (reference contexts)
    reference_contexts = [retriever.documents[retriever.chunk_ids.index(chunk_id)] 
                         for chunk_id in ground_truth_chunks 
                         if chunk_id in retriever.chunk_ids]
    
    # Initialize RAGAS metrics
    context_precision = NonLLMContextPrecisionWithReference()
    context_recall = NonLLMContextRecall()
    
    # Create RAGAS sample
    sample = SingleTurnSample(
        user_input=hypothesis_text,
        response="",  # Not needed for context metrics
        reference="",  # Not needed for context metrics
        retrieved_contexts=retrieved_contexts,
        reference_contexts=reference_contexts
    )
    
    # Calculate metrics
    try:
        precision_score = await context_precision.single_turn_ascore(sample)
        recall_score = await context_recall.single_turn_ascore(sample)
    except Exception as e:
        print(f"Error calculating RAGAS metrics for hypothesis {hypothesis_key}: {e}")
        return None
    
    return {
        'context_precision': float(precision_score) if precision_score is not None else 0.0,
        'context_recall': float(recall_score) if recall_score is not None else 0.0,
        'retrieved_chunk_ids': retrieved_chunk_ids,
        'ground_truth_count': len(ground_truth_chunks)
    }

async def evaluate_all_hypotheses_ragas(retriever, k_values: list = [1, 3, 5, 10], alpha: float = 0.5):
    """
    Evaluate all hypotheses using RAGAS metrics
    """
    all_results = {}
    total_hypotheses = len([k for k in retriever.labels.keys() if k in retriever.ground_truth and retriever.ground_truth[k]])
    
    print(f"Evaluating {total_hypotheses} hypotheses with RAGAS metrics...")
    
    for i, hypothesis_key in enumerate(retriever.labels.keys()):
        if hypothesis_key in retriever.ground_truth and retriever.ground_truth[hypothesis_key]:
            if i % 10 == 0:
                print(f"Processing hypothesis {i+1}/{total_hypotheses}...")
            
            metrics = {}
            for k in k_values:
                result = await evaluate_ragas_single_hypothesis(retriever, hypothesis_key, k=k, alpha=alpha)
                if result:
                    metrics[k] = {
                        'context_precision': result['context_precision'],
                        'context_recall': result['context_recall']
                    }
            if metrics:
                all_results[hypothesis_key] = metrics
    
    return all_results

def print_ragas_evaluation_summary(retriever, results: dict, k_values: list = [1, 3, 5, 10]):
    """
    Print a summary of RAGAS evaluation results
    """
    if not results:
        print("No RAGAS evaluation results to display.")
        return
    
    print("\n" + "="*80)
    print("RAGAS EVALUATION SUMMARY")
    print("="*80)
    
    # Calculate averages
    avg_precision = {k: [] for k in k_values}
    avg_recall = {k: [] for k in k_values}
    
    for hypothesis_key, metrics in results.items():
        for k in k_values:
            if k in metrics:
                avg_precision[k].append(metrics[k]['context_precision'])
                avg_recall[k].append(metrics[k]['context_recall'])
    
    print(f"\nAverage Performance across {len(results)} hypotheses:")
    print("-" * 60)
    print(f"{'Metric':<15} {'@1':<8} {'@3':<8} {'@5':<8} {'@10':<8}")
    print("-" * 60)
    
    # Precision row
    precision_row = "Context Precision"
    for k in k_values:
        if avg_precision[k]:
            avg_p = np.mean(avg_precision[k])
            precision_row += f"{avg_p:<8.3f}"
        else:
            precision_row += f"{'N/A':<8}"
    print(precision_row)
    
    # Recall row
    recall_row = "Context Recall"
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
        
        hypothesis_text = retriever.get_hypothesis_text(hypothesis_key)
        print(f"\n{hypothesis_key}: {hypothesis_text[:60]}...")
        print(f"Ground truth chunks: {len(retriever.get_ground_truth(hypothesis_key))}")
        
        for metric_type in ['context_precision', 'context_recall']:
            row = f"{metric_type.replace('_', ' ').title():<20}"
            for k in k_values:
                if k in metrics:
                    value = metrics[k][metric_type]
                    row += f"{value:<8.3f}"
                else:
                    row += f"{'N/A':<8}"
            print(row)

async def demo_ragas_retrieval(retriever, hypothesis_key: str, k: int = 5, alpha: float = 0.5):
    """
    Demonstrate RAGAS evaluation for a specific hypothesis
    """
    hypothesis_text = retriever.get_hypothesis_text(hypothesis_key)
    ground_truth_chunks = retriever.get_ground_truth(hypothesis_key)
    
    print(f"\n" + "="*80)
    print(f"DEMO: RAGAS Evaluation for {hypothesis_key}")
    print("="*80)
    print(f"Query (Hypothesis): {hypothesis_text}")
    print(f"Ground Truth Chunks: {len(ground_truth_chunks)}")
    print(f"Ground Truth IDs: {sorted(ground_truth_chunks)}")
    print(f"Hybrid weight (α): {alpha} (BM25={alpha}, Semantic={1-alpha})")
    
    # Run evaluation
    result = await evaluate_ragas_single_hypothesis(retriever, hypothesis_key, k=k, alpha=alpha)
    
    if not result:
        print("Failed to compute RAGAS metrics.")
        return
    
    # Display retrieved chunks
    print(f"\nTop-{k} Retrieved Chunks:")
    print("-" * 80)
    
    for i, chunk_id in enumerate(result['retrieved_chunk_ids'], 1):
        chunk_text = retriever.documents[retriever.chunk_ids.index(chunk_id)]
        is_relevant = chunk_id in ground_truth_chunks
        relevance_marker = "✓" if is_relevant else "✗"
        print(f"{i}. [{relevance_marker}] {chunk_id}")
        print(f"   Text: {chunk_text[:100]}...")
        print()
    
    # Display metrics
    print(f"RAGAS Metrics for top-{k}:")
    print(f"Context Precision: {result['context_precision']:.3f}")
    print(f"Context Recall: {result['context_recall']:.3f}")
    print("="*80)

def main():
    parser = argparse.ArgumentParser(description='Evaluate HybridNDARetriever with RAGAS metrics')
    parser.add_argument('--dataset', default='nda_dataset.json', 
                       help='Path to NDA dataset JSON file')
    parser.add_argument('--index', default='./RAG/nda_hybrid_index.pkl',
                       help='Path to hybrid index file')
    parser.add_argument('--build-index', action='store_true',
                       help='Build hybrid index from dataset')
    parser.add_argument('--evaluate', action='store_true',
                       help='Run RAGAS evaluation on all hypotheses')
    parser.add_argument('--demo', type=str, metavar='HYPOTHESIS_KEY',
                       help='Run RAGAS demo for specific hypothesis (e.g., nda-1)')
    parser.add_argument('--k-values', nargs='+', type=int, default=[1, 3, 5, 10],
                       help='K values for evaluation (default: 1 3 5 10)')
    
    args = parser.parse_args()
    
    # If no action specified, show help
    if not any([args.build_index, args.evaluate, args.demo]):
        parser.print_help()
        return
    
    # Build index if requested
    if args.build_index:
        print("Building hybrid index...")
        if not os.path.exists(args.dataset):
            print(f"Error: Dataset file '{args.dataset}' not found!")
            return
        
        try:
            docs, chunk_ids, ground_truth, labels = load_nda_dataset(args.dataset)
            # build_and_save_hybrid_index(docs, chunk_ids, ground_truth, labels, args.index)
            print("Index built successfully!")
        except Exception as e:
            print(f"Error building index: {e}")
            return
    
    # Check if index exists for evaluation/demo
    if (args.evaluate or args.demo) and not os.path.exists(args.index):
        print(f"Error: Index file '{args.index}' not found!")
        print("Please build the index first using --build-index")
        return
    
    # Initialize retriever
    try:
        retriever = HybridNDARetriever(args.index)
    except Exception as e:
        print(f"Error loading retriever: {e}")
        return
    
    # Run evaluation
    if args.evaluate:
        print("Running RAGAS evaluation on all hypotheses...")
        results = asyncio.run(evaluate_all_hypotheses_ragas(retriever, args.k_values))
        
        if results:
            print_ragas_evaluation_summary(retriever, results, args.k_values)
            
            # Save detailed results to file
            output_file = "ragas_evaluation_results.json"
            with open(output_file, 'w') as f:
                serializable_results = {}
                for hyp_key, metrics in results.items():
                    serializable_results[hyp_key] = {
                        'metrics': metrics,
                        'hypothesis': retriever.get_hypothesis_text(hyp_key),
                        'ground_truth_count': len(retriever.get_ground_truth(hyp_key))
                    }
                json.dump(serializable_results, f, indent=2)
            
            print(f"\nDetailed results saved to: {output_file}")
        else:
            print("No RAGAS evaluation results generated. Check if dataset has proper annotations.")
    
    # Run demo
    if args.demo:
        if args.demo not in retriever.labels:
            print(f"Error: Hypothesis '{args.demo}' not found in dataset.")
            print(f"Available hypotheses: {list(retriever.labels.keys())}")
            return
        
        asyncio.run(demo_ragas_retrieval(retriever, args.demo, k=5))

if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        print("No arguments provided. Run with --help to see available options.")