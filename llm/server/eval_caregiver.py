import pandas as pd
import numpy as np
from datasets import load_dataset
from bert_score import score as bert_score
from sentence_transformers import SentenceTransformer
import ollama
import openai
import anthropic
from typing import List, Dict, Tuple
from RAG.caregiving_context_retriever import CaregivingHybridRetriever
import os
import logging
from dotenv import load_dotenv
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RAGEvaluator:
    def __init__(self, index_path: str = "./caregiving_hybrid_index.pkl", 
                 gpt_api_key: str = "", 
                 claude_api_key: str = "",
                 use_dataset_context: bool = False):
        """
        Initialize RAG Evaluator with retriever and API clients.
        
        Args:
            index_path: Path to the hybrid index
            gpt_api_key: OpenAI GPT API key
            claude_api_key: Anthropic Claude API key
            use_dataset_context: If True, use context from datasets instead of RAG retrieval
        """
        logger.info("Initializing RAG Evaluator...")
        
        # Store configuration
        self.use_dataset_context = use_dataset_context
        
        # Initialize retriever
        self.retriever = CaregivingHybridRetriever(gpt_api_key=gpt_api_key, 
                                      claude_api_key=claude_api_key,
                                      index_path=index_path,
                                      bin_path="./RAG/caregiving_faiss_index.bin")
        
        # Initialize models
        self.embedding_model = SentenceTransformer('BAAI/bge-base-en-v1.5')
        self.openai_client = openai.OpenAI(api_key=gpt_api_key) if gpt_api_key else None
        self.claude_client = anthropic.Anthropic(api_key=claude_api_key) if claude_api_key else None
        
        logger.info("RAG Evaluator initialized successfully")

    def load_datasets(self, custom_csv_path: str) -> Tuple[List[Dict], List[Dict]]:
        """
        Load HotpotQA dataset and custom CSV dataset.
        
        Args:
            custom_csv_path: Path to custom CSV file with Questions and Answers columns
        
        Returns:
            hotpotqa_data: List of HotpotQA question-answer pairs
            custom_data: List of custom question-answer pairs
        """
        logger.info("Loading datasets...")
        
        # Load HotpotQA dataset
        hotpotqa_dataset = load_dataset("hotpot_qa", "fullwiki", split="validation")
        hotpotqa_data = [
            {
                "question": item["question"], 
                "answer": item["answer"],
                "context": " ".join(
                    sent
                    for sentence_group in item["context"]["sentences"]
                    for sent in sentence_group
                )
            }
            for item in hotpotqa_dataset
        ]
        
        # Load PubMedQA dataset
        pubmedqa_dataset = load_dataset("pubmed_qa", "pqa_labeled", split="train")
        print("pubmedqa_dataset", pubmedqa_dataset[:1])  # Debugging line to check data format
        pubmedqa_data = [
            {
                "question": item["question"], 
                "answer": item["long_answer"],
                "context": item.get("context", {}).get("contexts", [""])[0] if item.get("context") else ""
            }
            for item in pubmedqa_dataset
        ]

        # Load Natural Questions dataset
        try:
            nq_dataset = load_dataset("sentence-transformers/natural-questions", split="train")
            nq_data = [
                {
                    "question": item["query"], 
                    "answer": item["answer"],
                    "context": item.get("corpus", "") if item.get("corpus") else ""
                }
                for item in nq_dataset
            ]
            print("nq_data", nq_dataset[:1])  # Debugging line to check data format
            logger.info(f"Loaded {len(nq_data)} Natural Questions samples")
        except Exception as e:
            logger.error(f"Error loading Natural Questions dataset: {e}")
            nq_data = []
        
        
        # Load custom CSV dataset
        if not os.path.exists(custom_csv_path):
            raise FileNotFoundError(f"Custom CSV file not found: {custom_csv_path}")
        
        custom_df = pd.read_csv(custom_csv_path)
        if 'Questions' not in custom_df.columns or 'Answers' not in custom_df.columns:
            raise ValueError("CSV must contain 'Questions' and 'Answers' columns")
        
        custom_data = [
            {"question": row["Questions"], "answer": row["Answers"], "context": ""}
            for _, row in custom_df.iterrows()
        ]
        
        logger.info(f"Loaded {len(hotpotqa_data)} HotpotQA samples and {len(custom_data)} custom samples")
        return hotpotqa_data[:100], custom_data[:100], pubmedqa_data[:100], nq_data[:100]  # Limit to 100 samples each for evaluation

    def generate_response_ollama(self, question: str, context: str = None) -> str:
        """
        Generate response using LLaMA 3.2 via Ollama.
        
        Args:
            question: Input question
            context: Retrieved context (optional, for zero-shot mode this will be None)
            
        Returns:
            Generated answer
        """
        try:
            if context is None:
                # Zero-shot mode: answer without context
                prompt = f"Answer the following question in general:\n\nQuestion: {question}\nAnswer:"
            else:
                # RAG mode: answer with context
                prompt = f"Answer questions short and concisely using the provided context.\n\nQuestion: {question}\n\nContext: {context}\nAnswer:"
            
            response = ollama.generate(model="llama3.2", prompt=prompt)
            return response["response"].strip()
        except Exception as e:
            logger.error(f"Error generating Ollama response: {e}")
            return ""

    def generate_response_gpt_35(self, question: str, context: str = None) -> str:
        """
        Generate response using GPT-3.5 API.
        
        Args:
            question: Input question
            context: Retrieved context (optional, for zero-shot mode this will be None)
            
        Returns:
            Generated answer
        """
        if not self.openai_client:
            return ""
        
        try:
            if context is None:
                # Zero-shot mode: answer without context
                messages = [
                    {"role": "system", "content": "You are a helpful assistant. Answer questions in general."},
                    {"role": "user", "content": f"Question: {question}\nAnswer:"}
                ]
            else:
                # RAG mode: answer with context
                messages = [
                    {"role": "system", "content": "You are a helpful assistant. Answer questions short and concisely using the provided context."},
                    {"role": "user", "content": f"Question: {question}\n\nContext: {context}\nAnswer:"}
                ]
            
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=messages,
                max_tokens=150
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error generating GPT response: {e}")
            return ""
        
    def generate_response_gpt_4o(self, question: str, context: str = None) -> str:
        """
        Generate response using GPT-4o API.
        
        Args:
            question: Input question
            context: Retrieved context (optional, for zero-shot mode this will be None)
            
        Returns:
            Generated answer
        """
        if not self.openai_client:
            return ""
        
        try:
            if context is None:
                # Zero-shot mode: answer without context
                messages = [
                    {"role": "system", "content": "You are a helpful assistant. Answer questions in general."},
                    {"role": "user", "content": f"Question: {question}\nAnswer:"}
                ]
            else:
                # RAG mode: answer with context
                messages = [
                    {"role": "system", "content": "You are a helpful assistant. Answer questions short and concisely using the provided context."}, #If the context lacks the necessary information, provide a high-level, general response.
                    {"role": "user", "content": f"Question: {question}\n\nContext: {context}\nAnswer:"}
                ]
            
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                max_tokens=150
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error generating GPT response: {e}")
            return ""

    def evaluate_response(self, question: str, reference: str, generated: str, 
                         retrieved_chunks: List[Tuple[str, str, float, Dict]], 
                         context: str) -> Dict:
        """
        Evaluate a single response using BERTScore only.
        
        Args:
            reference: Ground truth answer
            generated: Generated answer
            
        Returns:
            Dictionary with BERTScore metrics
        """
        if not generated or not reference:
            return {"bertscore": 0.0, "bertscore_precision": 0.0, "bertscore_recall": 0.0}
        
        # BERTScore
        P, R, F1 = bert_score([generated], [reference], lang="en", verbose=False)
        
        return {
            "bertscore": F1.item(),
            "bertscore_precision": P.mean().item(),
            "bertscore_recall": R.mean().item(),
        }

    def evaluate(self, custom_csv_path: str, max_samples: int = 1, dump_file_path: str = "./sample_evaluations.csv") -> Dict:
        """
        Evaluate RAG system on HotpotQA and custom dataset for different search modes.
        
        Args:
            custom_csv_path: Path to custom CSV dataset
            max_samples: Maximum number of samples to evaluate per dataset
            dump_file_path: Path to save the file containing question, answer, and ground truth
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info("Starting evaluation...")
        
        hotpotqa_data, custom_data, pubmedqa_data, nq_data = self.load_datasets(custom_csv_path)
        
        search_modes = ['hybrid', 'zero-shot']  # Added zero-shot mode
        results = {
            "hotpotqa": {mode: {"llama3.2": [], "gpt3.5": [], "gpt4o": []} for mode in search_modes},
            "custom": {mode: {"llama3.2": [], "gpt3.5": [], "gpt4o": []} for mode in search_modes},
            "pubmedqa": {mode: {"llama3.2": [], "gpt3.5": [], "gpt4o": []} for mode in search_modes},
            "natural_questions": {mode: {"llama3.2": [], "gpt3.5": [], "gpt4o": []} for mode in search_modes}
        }
        
        # List to store sample data for dumping
        sample_data = []
        
        for dataset_name, dataset in [("hotpotqa", hotpotqa_data), ("custom", custom_data), 
                                ("pubmedqa", pubmedqa_data), ("natural_questions", nq_data)]:
            logger.info(f"Evaluating on {dataset_name} dataset...")
            
            for i, item in enumerate(dataset[:max_samples]):
                question = item["question"]
                reference_answer = item["answer"]
                dataset_context = item.get("context", "")  # Get context from dataset
                
                for search_mode in search_modes:
                    logger.info(f"Testing with search_mode: {search_mode}")
                    
                    # Handle different search modes
                    if search_mode == 'zero-shot':
                        # Zero-shot mode: no context retrieval
                        retrieved_chunks = []
                        context = None
                    elif search_mode == 'hybrid' and self.use_dataset_context and dataset_context and dataset_name != 'custom':
                        # Use dataset context instead of RAG retrieval for non-custom datasets
                        retrieved_chunks = []
                        context = dataset_context
                        logger.info(f"Using dataset context instead of RAG retrieval for {dataset_name}")
                    else:
                        # RAG modes: retrieve context
                        retrieved_chunks = self.retriever.retrieve(question, k=5, alpha=0.7 if search_mode == 'hybrid' else None, search_mode=search_mode)
                        context = "\n\n".join([chunk_text for _, chunk_text, _, _ in retrieved_chunks])
                    
                    # Generate responses (context will be None for zero-shot)
                    llama_response = self.generate_response_ollama(question, context)
                    gpt_response = self.generate_response_gpt_35(question, context)
                    gpt4o_response = self.generate_response_gpt_4o(question, context)
                    
                    # Evaluate responses and store sample data
                    for model, response in [
                        ("llama3.2", llama_response),
                        ("gpt3.5", gpt_response),
                        ("gpt4o", gpt4o_response)
                    ]:
                        metrics = self.evaluate_response(
                            question, reference_answer, response, retrieved_chunks, context
                        )
                        results[dataset_name][search_mode][model].append({
                            "question": question,
                            "reference": reference_answer,
                            "generated": response,
                            "metrics": metrics,
                            "search_mode": search_mode
                        })
                        
                        # Add sample data for dumping
                        sample_data.append({
                            "Dataset": dataset_name,
                            "Search Mode": search_mode,
                            "Model": model,
                            "Question": question,
                            "Reference Answer": reference_answer,
                            "Generated Answer": response
                        })
                    
                    logger.info(f"Processed sample {i+1}/{min(max_samples, len(dataset))} for {search_mode}")
        
        # Save sample data to CSV
        df_samples = pd.DataFrame(sample_data)
        df_samples.to_csv(dump_file_path, index=False)
        logger.info(f"Saved sample evaluations to: {dump_file_path}")
        
        # Aggregate results
        aggregated_results = {
            "hotpotqa": {mode: {} for mode in search_modes},
            "custom": {mode: {} for mode in search_modes},
            "pubmedqa": {mode: {} for mode in search_modes},
            "natural_questions": {mode: {} for mode in search_modes}
        }
        
        for dataset_name in ["hotpotqa", "custom", "pubmedqa", "natural_questions"]:
            for search_mode in search_modes:
                for model in ["llama3.2", "gpt3.5", "gpt4o"]:
                    metrics_list = [item["metrics"] for item in results[dataset_name][search_mode][model]]
                    aggregated_results[dataset_name][search_mode][model] = {
                        "avg_bertscore": np.mean([m["bertscore"] for m in metrics_list]) if metrics_list else 0.0,
                        "avg_bertscore_precision": np.mean([m["bertscore_precision"] for m in metrics_list]) if metrics_list else 0.0,
                        "avg_bertscore_recall": np.mean([m["bertscore_recall"] for m in metrics_list]) if metrics_list else 0.0,
                        "num_samples": len(metrics_list)
                    }
        
        return aggregated_results

    def print_results(self, results: Dict, save_path: str = "./evaluation_results.csv"):
        """
        Print and save evaluation results in a formatted way.

        Args:
            results: Evaluation results dictionary
            save_path: File path to save results table (CSV or Excel)
        """
        import logging
        logger = logging.getLogger(__name__)

        logger.info("\n" + "=" * 80)
        logger.info("Evaluation Results")
        logger.info("=" * 80)

        table_data = []
        search_modes = ['hybrid', 'zero-shot']  # Updated to include zero-shot

        for dataset_name in ["hotpotqa", "custom", "pubmedqa", "natural_questions"]: # 
            for search_mode in search_modes:
                logger.info(f"\n{dataset_name.upper()} Dataset (Search Mode: {search_mode}):")
                logger.info("-" * 40)

                for model in ["llama3.2", "gpt3.5", "gpt4o"]:
                    metrics = results[dataset_name][search_mode][model]
                    logger.info(f"\n{model.upper()}:")
                    logger.info(f"Number of samples: {metrics['num_samples']}")
                    logger.info(f"Average BERTScore: {metrics['avg_bertscore']:.4f}")
                    logger.info(f"Average BERTScore Precision: {metrics['avg_bertscore_precision']:.4f}")
                    logger.info(f"Average BERTScore Recall: {metrics['avg_bertscore_recall']:.4f}")

                    # Add to table for saving
                    row = {
                        "Dataset": dataset_name,
                        "Search Mode": search_mode,
                        "Model": model,
                        "Num Samples": metrics["num_samples"],
                        "BERTScore": metrics["avg_bertscore"],
                        "BERTScore Precision": metrics["avg_bertscore_precision"],
                        "BERTScore Recall": metrics["avg_bertscore_recall"],
                    }
                    table_data.append(row)

        # Save table
        df = pd.DataFrame(table_data)
        ext = os.path.splitext(save_path)[1].lower()
        if ext == ".csv":
            df.to_csv(save_path, index=False)
        elif ext in [".xls", ".xlsx"]:
            df.to_excel(save_path, index=False)
        else:
            logger.warning(f"Unsupported file extension: {ext}. Defaulting to CSV.")
            df.to_csv("./evaluation_results.csv", index=False)

        logger.info(f"\nSaved evaluation results to: {save_path}")
        logger.info("=" * 80)

if __name__ == "__main__":
    # Configuration
    index_path = "./RAG/caregiving_hybrid_index_with_pdfs.pkl"
    custom_csv_path = "./data2/caregiving_qa_dataset.csv"  
    gpt_api_key = os.getenv("OPENAI_API_KEY", "")  
    claude_api_key = os.getenv("ANTHROPIC_API_KEY", "") 
    use_dataset_context = True  # Set to True to use dataset context instead of RAG retrieval
    
    try:
        # Initialize evaluator
        evaluator = RAGEvaluator(
            index_path=index_path,
            gpt_api_key=gpt_api_key,
            claude_api_key=claude_api_key,
            use_dataset_context=use_dataset_context
        )
        
        # Run evaluation
        results = evaluator.evaluate(custom_csv_path=custom_csv_path, max_samples=1)
        
        # Print results
        evaluator.print_results(results)
        
    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        raise