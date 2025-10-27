#!/usr/bin/env python3
"""
NDA Dataset Evaluation Script

This script evaluates BM25 retrieval performance on the NDA dataset.
It builds an index from document spans and evaluates using Precision@k and Recall@k metrics.

Usage:
    python nda_evaluation.py [--dataset nda_dataset.json] [--build-index] [--evaluate] [--demo hypothesis_key]
"""

import argparse
import os
import sys
# from RAG.bm25_index_eval_builder import load_nda_dataset, build_and_save_bm25_index
# from RAG.bm25_index_eval_retriever import NDARetriever

from RAG.hybrid_search_index_builder import load_nda_dataset, build_and_save_hybrid_index
from RAG.hybrid_search_retriever import HybridNDARetriever

def main():
    parser = argparse.ArgumentParser(description='Evaluate BM25 retrieval on NDA dataset')
    parser.add_argument('--dataset', default='nda_dataset.json', 
                       help='Path to NDA dataset JSON file')
    parser.add_argument('--index', default='./RAG/nda_hybrid_index.pkl',
                       help='Path to BM25 index file')
    parser.add_argument('--build-index', action='store_true',
                       help='Build BM25 index from dataset')
    parser.add_argument('--evaluate', action='store_true',
                       help='Run evaluation on all hypotheses')
    parser.add_argument('--demo', type=str, metavar='HYPOTHESIS_KEY',
                       help='Run demo retrieval for specific hypothesis (e.g., nda-1)')
    parser.add_argument('--k-values', nargs='+', type=int, default=[1, 3, 5, 10],
                       help='K values for evaluation (default: 1 3 5 10)')
    
    args = parser.parse_args()
    
    # If no action specified, show help
    if not any([args.build_index, args.evaluate, args.demo]):
        parser.print_help()
        return
    
    # Build index if requested
    if args.build_index:
        print("Building BM25 index...")
        if not os.path.exists(args.dataset):
            print(f"Error: Dataset file '{args.dataset}' not found!")
            return
        
        try:
            docs, chunk_ids, ground_truth, labels = load_nda_dataset(args.dataset)
            build_and_save_hybrid_index(docs, chunk_ids, ground_truth, labels, args.index)
            print("Index built successfully!")
        except Exception as e:
            print(f"Error building index: {e}")
            return
    
    # Check if index exists for evaluation/demo
    if (args.evaluate or args.demo) and not os.path.exists(args.index):
        print(f"Error: Index file '{args.index}' not found!")
        print("Please build the index first using --build-index")
        return
    
    # Initialize retriever if needed
    if args.evaluate or args.demo:
        try:
            retriever = HybridNDARetriever(args.index)
        except Exception as e:
            print(f"Error loading retriever: {e}")
            return
    
    # Run evaluation
    if args.evaluate:
        print("Running evaluation on all hypotheses...")
        results = retriever.evaluate_all_hypotheses(args.k_values)
        
        if results:
            retriever.print_evaluation_summary(results, args.k_values)
            
            # Save detailed results to file
            import json
            output_file = "evaluation_results.json"
            with open(output_file, 'w') as f:
                # Convert sets to lists for JSON serialization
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
            print("No evaluation results generated. Check if dataset has proper annotations.")
    
    # Run demo
    if args.demo:
        if args.demo not in retriever.labels:
            print(f"Error: Hypothesis '{args.demo}' not found in dataset.")
            print(f"Available hypotheses: {list(retriever.labels.keys())}")
            return
        
        retriever.demo_retrieval(args.demo, k=5)

def run_full_pipeline(dataset_path="nda_dataset.json"):
    """
    Convenience function to run the full evaluation pipeline
    """
    print("="*80)
    print("NDA DATASET EVALUATION PIPELINE")
    print("="*80)
    
    # Step 1: Build index
    print("\nStep 1: Building BM25 index...")
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset file '{dataset_path}' not found!")
        return
    
    try:
        docs, chunk_ids, ground_truth, labels = load_nda_dataset(dataset_path)
        index_data = build_and_save_hybrid_index(docs, chunk_ids, ground_truth, labels)
        print("✓ Index built successfully!")
    except Exception as e:
        print(f"✗ Error building index: {e}")
        return
    
    # Step 2: Initialize retriever
    print("\nStep 2: Initializing retriever...")
    try:
        retriever = HybridNDARetriever(index_path="./RAG/nda_hybrid_index.pkl")
        print("✓ Retriever initialized successfully!")
    except Exception as e:
        print(f"✗ Error initializing retriever: {e}")
        return
    
    # Step 3: Run evaluation
    print("\nStep 3: Running evaluation...")
    try:
        results = retriever.evaluate_all_hypotheses([1, 3, 5, 10])
        if results:
            retriever.print_evaluation_summary(results)
            print("✓ Evaluation completed successfully!")
            
            # Show a demo for the first hypothesis
            first_hyp = list(results.keys())[0]
            print(f"\nStep 4: Demo retrieval for '{first_hyp}'...")
            retriever.demo_retrieval(first_hyp, k=5)
            
        else:
            print("✗ No evaluation results generated.")
    except Exception as e:
        print(f"✗ Error during evaluation: {e}")
        return
    
    print("\n" + "="*80)
    print("EVALUATION PIPELINE COMPLETED")
    print("="*80)

if __name__ == "__main__":
    # Check if running with arguments
    if len(sys.argv) > 1:
        main()
    else:
        # Run full pipeline if no arguments provided
        print("No arguments provided. Running full evaluation pipeline...")
        print("Use --help to see available options.")
        print()
        run_full_pipeline()