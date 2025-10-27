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
import collections
import string
import re
import nltk
from rouge_score import rouge_scorer
from nltk.translate import meteor_score as ms

load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

class SQuADRAGEvaluator:
    def __init__(self, index_path: str = "./caregiving_hybrid_index.pkl", 
                 gpt_api_key: str = "", 
                 claude_api_key: str = ""):
        """
        Initialize SQuAD RAG Evaluator with retriever and API clients.
        
        Args:
            index_path: Path to the hybrid index
            gpt_api_key: OpenAI GPT API key
            claude_api_key: Anthropic Claude API key
        """
        logger.info("Initializing SQuAD RAG Evaluator...")
        
        # Initialize retriever
        self.retriever = CaregivingHybridRetriever(
            gpt_api_key=gpt_api_key, 
            claude_api_key=claude_api_key,
            index_path=index_path,
            bin_path="./RAG/caregiving_faiss_index.bin"
        )
        
        # Initialize models
        self.embedding_model = SentenceTransformer('BAAI/bge-base-en-v1.5')
        self.openai_client = openai.OpenAI(api_key=gpt_api_key) if gpt_api_key else None
        self.claude_client = anthropic.Anthropic(api_key=claude_api_key) if claude_api_key else None
        
        logger.info("SQuAD RAG Evaluator initialized successfully")

    def load_qa_dataset(self, dataset_name: str, config_name: str = None, split: str = "validation", max_samples: int = 100) -> List[Dict]:
        """
        Load QA dataset from Hugging Face, supporting multiple datasets.
        
        Args:
            dataset_name: Name of the dataset (e.g., "squad", "pubmed_qa", "medmcqa")
            config_name: Config name for the dataset (e.g., "pqa_labeled" for pubmed_qa)
            split: Dataset split to load
            max_samples: Maximum number of samples to load
        
        Returns:
            List of QA triplets: {"question": str, "answer": str, "context": str, "title": str}
        """
        start_sample = 35 #30
        logger.info(f"Loading {dataset_name} dataset (config: {config_name}, split: {split})...")

        qa_dataset = load_dataset(dataset_name, config_name, split=split)

        qa_data = []
        for i, item in enumerate(qa_dataset):
            if i < start_sample:
                continue
            if i >= start_sample + max_samples:
                break

            if dataset_name == "squad":
                qa_data.append({
                    "question": item["question"],
                    "answer": item["answers"]["text"][0] if item["answers"]["text"] else "",
                    "context": item["context"],
                    "title": item["title"]
                })
            elif dataset_name == "pubmed_qa":
                qa_data.append({
                    "question": item["question"],
                    "answer": item["long_answer"],
                    "context": "\n\n".join(item["context"]["contexts"]),
                    "title": str(item["pubid"])
                })
            elif dataset_name == "medmcqa":  # openlifescienceai/medmcqa
                ops = [item["opa"], item["opb"], item["opc"], item["opd"]]
                correct_answer = ops[item["cop"]] if 0 <= item["cop"] < 4 else ""
                context = item["exp"] if item["exp"] else ""
                qa_data.append({
                    "question": item["question"],
                    "answer": correct_answer,
                    "context": context,
                    "title": f"{item['subject_name']} - {item['topic_name']}"
                })
            else:
                raise ValueError(f"Unsupported dataset: {dataset_name}")

        logger.info(f"Loaded {len(qa_data)} samples from {dataset_name} (from {start_sample} to {start_sample + max_samples})")
        return qa_data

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
                prompt = f"Answer the following question:\n\nQuestion: {question}\nAnswer:" # directly and concisely
            else:
                # RAG mode: answer with context
                prompt = f"""Answer the following question using only information from the provided context.Answer the question concisely for example 'Convalescent carrier". If there is no good answer in the context, say "I don't know".

                Context: {context}

                Question: {question}
                Answer:"""
            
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
                    {"role": "system", "content": "You are a helpful assistant. Answer questions directly and concisely."},
                    {"role": "user", "content": f"Question: {question}\nAnswer:"}
                ]
            else:
                # RAG mode: answer with context
                messages = [
                    {"role": "system", "content": "You are a helpful assistant. Answer the question concisely for example 'Convalescent carrier"},
                    {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}\nAnswer:"}
                ]
            
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=messages,
                max_tokens=50,
                temperature=0
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error generating GPT-3.5 response: {e}")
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
                    {"role": "system", "content": "Answer questions directly as noun or noun phrase. Answer anyway don't say I don't know."},
                    {"role": "user", "content": f"Question: {question}\nAnswer:"}
                ]
            else:
                # RAG mode: answer with context
                messages = [
                    {"role": "system", "content": "You are a helpful assistant. Answer the question concisely for example 'Convalescent carrier"}, #  If there is no good answer in the context, say 'I don't know'
                    {"role": "user", "content": f"Question: {question} \n Context: {context}\nAnswer:"}
                ]
            
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                max_tokens=50,
                temperature=0
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error generating GPT-4o response: {e}")
            return ""
        
    def get_chat_response_with_claude(self, question: str, context: str) -> str:
        """
        Generate a cardiology-specific answer using Claude given a user query and supporting context.

        Args:
            query: The user question
            context: Retrieved context string (from vector/keyword search)

        Returns:
            The AI-generated answer string
        """
        try:
            message = client.messages.create(
                model="claude-3-5-haiku-20241022",  # Or use another Claude model like 'claude-3-sonnet-20240229'
                max_tokens=50,
                temperature=0.1,
                system= "You are a helpful assistant. Answer the question concisely for example 'Convalescent carrier",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Context:\n{context}\n\nQuestion:\n{question}"
                            }
                        ]
                    }
                ]
            )
            # Claude returns a list of content blocks
            return "".join(block.text for block in message.content if block.type == "text").strip()

        except Exception as e:
            logger.error(f"Error generating claude response: {e}")
            return ""

    def normalize_answer(self, s):
        """Lower text and remove punctuation, articles and extra whitespace."""
        def remove_articles(text):
            regex = re.compile(r'\b(a|an|the)\b', re.UNICODE)
            return re.sub(regex, ' ', text)
        
        def white_space_fix(text):
            return ' '.join(text.split())
        
        def remove_punc(text):
            exclude = set(string.punctuation)
            return ''.join(ch for ch in text if ch not in exclude)
        
        def lower(text):
            return text.lower()
        
        return white_space_fix(remove_articles(remove_punc(lower(s))))

    def get_tokens(self, s):
        if not s: 
            return []
        return self.normalize_answer(s).split()

    def compute_exact_match(self, a_gold, a_pred):
        """Compute exact match score."""
        return int(self.normalize_answer(a_gold) == self.normalize_answer(a_pred))

    def compute_f1(self, a_gold, a_pred):
        """Compute F1 score between predicted and gold answers."""
        gold_toks = self.get_tokens(a_gold)
        pred_toks = self.get_tokens(a_pred)
        common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
        num_same = sum(common.values())
        
        if len(gold_toks) == 0 or len(pred_toks) == 0:
            return int(gold_toks == pred_toks)
        
        if num_same == 0:
            return 0
        
        precision = 1.0 * num_same / len(pred_toks)
        recall = 1.0 * num_same / len(gold_toks)
        f1 = (2 * precision * recall) / (precision + recall)
        return f1

    def compute_bleu(self, reference, candidate):
        """Compute BLEU score."""
        try:
            reference_tokens = [nltk.word_tokenize(reference)]
            candidate_tokens = nltk.word_tokenize(candidate)
            return nltk.translate.bleu_score.sentence_bleu(reference_tokens, candidate_tokens)
        except:
            return 0.0

    def compute_meteor(self, reference, candidate):
        """Compute METEOR score."""
        try:
            reference_tokens = [nltk.word_tokenize(reference)]
            candidate_tokens = nltk.word_tokenize(candidate)
            return ms.meteor_score(reference_tokens, candidate_tokens)
        except:
            return 0.0

    def compute_rouge(self, reference, candidate):
        """Compute ROUGE score."""
        try:
            scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
            score = scorer.score(reference, candidate)
            return score['rouge1'].fmeasure
        except:
            return 0.0

    def evaluate_response(self, question: str, reference: str, generated: str, 
                         retrieved_chunks: List[Tuple[str, str, float, Dict]] = None, 
                         context: str = None) -> Dict:
        """
        Evaluate a single response using multiple metrics similar to the original code.
        
        Args:
            question: Input question
            reference: Ground truth answer
            generated: Generated answer
            retrieved_chunks: Retrieved chunks (optional)
            context: Context used (optional)
            
        Returns:
            Dictionary with evaluation metrics
        """
        if not generated or not reference:
            return {
                "exact_match": 0.0,
                "f1": 0.0,
                "bleu": 0.0,
                "meteor": 0.0,
                "rouge": 0.0,
                "bertscore": 0.0,
                "bertscore_precision": 0.0,
                "bertscore_recall": 0.0
            }
        
        # Compute traditional QA metrics
        exact_match = self.compute_exact_match(reference, generated)
        f1_score = self.compute_f1(reference, generated)
        bleu_score = self.compute_bleu(reference, generated)
        meteor_score = self.compute_meteor(reference, generated)
        rouge_score = self.compute_rouge(reference, generated)
        
        # BERTScore
        try:
            P, R, F1 = bert_score([generated], [reference], lang="en", verbose=False)
            bertscore = F1.item()
            bertscore_precision = P.mean().item()
            bertscore_recall = R.mean().item()
        except:
            bertscore = bertscore_precision = bertscore_recall = 0.0
        
        return {
            "exact_match": exact_match,
            "f1": f1_score,
            "bleu": bleu_score,
            "meteor": meteor_score,
            "rouge": rouge_score,
            "bertscore": bertscore,
            "bertscore_precision": bertscore_precision,
            "bertscore_recall": bertscore_recall
        }

    def evaluate_datasets(self, datasets: List[Tuple[str, str, str]], max_samples: int = 100, use_dataset_context: bool = False, dump_dir: str = "./") -> Dict:
        """
        Evaluate RAG system on multiple QA datasets for RAG vs zero-shot modes.
        
        Args:
            datasets: List of (dataset_name, config_name, split) tuples
            max_samples: Maximum number of samples per dataset
            use_dataset_context: If True, use dataset's own context for RAG mode; if False, use RAG-retrieved context
            dump_dir: Directory to save detailed CSV results per dataset
            
        Returns:
            Dictionary with evaluation results per dataset
        """
        logger.info("Starting multi-dataset evaluation...")
        
        search_modes = ['rag', 'zero-shot']
        models = ['llama3.2', 'gpt3.5', 'gpt4o', "claude"]
        
        all_results = {}
        
        for dataset_name, config_name, split in datasets:
            logger.info(f"Evaluating on {dataset_name}...")
            qa_data = self.load_qa_dataset(dataset_name, config_name, split, max_samples)
            
            results = {mode: {model: [] for model in models} for mode in search_modes}
            detailed_results = []
            
            for i, item in enumerate(qa_data):
                question = item["question"]
                reference_answer = item["answer"]
                dataset_context = item["context"]
                title = item["title"]
                
                logger.info(f"Processing question {i+1}/{len(qa_data)}: {question[:50]}...")
                
                for search_mode in search_modes:
                    logger.info(f"Testing with search_mode: {search_mode}")
                    
                    if search_mode == 'zero-shot':
                        retrieved_chunks = []
                        context = None
                    else:
                        if use_dataset_context:
                            context = dataset_context
                            retrieved_chunks = [(title, dataset_context, 1.0, {})] if dataset_context else []
                        else:
                            try:
                                retrieved_chunks = self.retriever.retrieve(question, k=5, alpha=0.7, search_mode='hybrid')
                                context = "\n\n".join([chunk_text for _, chunk_text, _, _ in retrieved_chunks])
                            except Exception as e:
                                logger.error(f"Error retrieving context: {e}")
                                retrieved_chunks = []
                                context = ""
                    
                    responses = {
                        'llama3.2': self.generate_response_ollama(question, context),
                        'gpt3.5': self.generate_response_gpt_35(question, context),
                        'gpt4o': self.generate_response_gpt_4o(question, context),
                        'claude': self.get_chat_response_with_claude(question, context) if context else ""
                    }
                    
                    for model, response in responses.items():
                        metrics = self.evaluate_response(question, reference_answer, response, retrieved_chunks, context)
                        
                        results[search_mode][model].append({
                            "question": question,
                            "reference": reference_answer,
                            "generated": response,
                            "metrics": metrics,
                            "search_mode": search_mode,
                            "title": title
                        })
                        
                        detailed_results.append({
                            "Question_ID": i,
                            "Title": title,
                            "Search_Mode": search_mode,
                            "Model": model,
                            "Question": question,
                            "Reference_Answer": reference_answer,
                            "Generated_Answer": response,
                            "Dataset_Context": dataset_context,
                            "Retrieved_Context": context if context else "",
                            "Exact_Match": metrics["exact_match"],
                            "F1": metrics["f1"],
                            "BLEU": metrics["bleu"],
                            "METEOR": metrics["meteor"],
                            "ROUGE": metrics["rouge"],
                            "BERTScore": metrics["bertscore"],
                            "BERTScore_Precision": metrics["bertscore_precision"],
                            "BERTScore_Recall": metrics["bertscore_recall"]
                        })
                    
                    logger.info(f"Completed {search_mode} mode for question {i+1}")
            
            # Save detailed results to CSV per dataset
            dump_file_path = os.path.join(dump_dir, f"{dataset_name}_evaluations.csv")
            df_detailed = pd.DataFrame(detailed_results)
            df_detailed.to_csv(dump_file_path, index=False)
            logger.info(f"Saved detailed evaluations for {dataset_name} to: {dump_file_path}")
            
            # Aggregate results per dataset
            aggregated_results = {}
            for search_mode in search_modes:
                aggregated_results[search_mode] = {}
                for model in models:
                    metrics_list = [item["metrics"] for item in results[search_mode][model]]
                    
                    if metrics_list:
                        aggregated_results[search_mode][model] = {
                            "avg_exact_match": np.mean([m["exact_match"] for m in metrics_list]),
                            "avg_f1": np.mean([m["f1"] for m in metrics_list]),
                            "avg_bleu": np.mean([m["bleu"] for m in metrics_list]),
                            "avg_meteor": np.mean([m["meteor"] for m in metrics_list]),
                            "avg_rouge": np.mean([m["rouge"] for m in metrics_list]),
                            "avg_bertscore": np.mean([m["bertscore"] for m in metrics_list]),
                            "avg_bertscore_precision": np.mean([m["bertscore_precision"] for m in metrics_list]),
                            "avg_bertscore_recall": np.mean([m["bertscore_recall"] for m in metrics_list]),
                            "num_samples": len(metrics_list)
                        }
                    else:
                        aggregated_results[search_mode][model] = {
                            "avg_exact_match": 0.0,
                            "avg_f1": 0.0,
                            "avg_bleu": 0.0,
                            "avg_meteor": 0.0,
                            "avg_rouge": 0.0,
                            "avg_bertscore": 0.0,
                            "avg_bertscore_precision": 0.0,
                            "avg_bertscore_recall": 0.0,
                            "num_samples": 0
                        }
            
            all_results[dataset_name] = aggregated_results
        
        return all_results

    def print_results(self, results: Dict, save_dir: str = "./"):
        """
        Print and save evaluation results in a formatted way per dataset.

        Args:
            results: Evaluation results dictionary (dataset > mode > model)
            save_dir: Directory to save results table per dataset
        """
        for dataset_name, dataset_results in results.items():
            logger.info("\n" + "=" * 100)
            logger.info(f"{dataset_name.upper()} Dataset Evaluation Results: RAG vs Zero-Shot")
            logger.info("=" * 100)

            table_data = []
            search_modes = ['rag', 'zero-shot']
            models = ['llama3.2', 'gpt3.5', 'gpt4o', "claude"]

            for search_mode in search_modes:
                logger.info(f"\n{search_mode.upper()} MODE:")
                logger.info("-" * 60)

                for model in models:
                    metrics = dataset_results[search_mode][model]
                    logger.info(f"\n{model.upper()}:")
                    logger.info(f"  Number of samples: {metrics['num_samples']}")
                    logger.info(f"  Exact Match: {metrics['avg_exact_match']:.4f}")
                    logger.info(f"  F1 Score: {metrics['avg_f1']:.4f}")
                    logger.info(f"  BLEU Score: {metrics['avg_bleu']:.4f}")
                    logger.info(f"  METEOR Score: {metrics['avg_meteor']:.4f}")
                    logger.info(f"  ROUGE Score: {metrics['avg_rouge']:.4f}")
                    logger.info(f"  BERTScore: {metrics['avg_bertscore']:.4f}")
                    logger.info(f"  BERTScore Precision: {metrics['avg_bertscore_precision']:.4f}")
                    logger.info(f"  BERTScore Recall: {metrics['avg_bertscore_recall']:.4f}")

                    # Add to table for saving
                    row = {
                        "Search_Mode": search_mode,
                        "Model": model,
                        "Num_Samples": metrics["num_samples"],
                        "Exact_Match": metrics["avg_exact_match"],
                        "F1_Score": metrics["avg_f1"],
                        "BLEU_Score": metrics["avg_bleu"],
                        "METEOR_Score": metrics["avg_meteor"],
                        "ROUGE_Score": metrics["avg_rouge"],
                        "BERTScore": metrics["avg_bertscore"],
                        "BERTScore_Precision": metrics["avg_bertscore_precision"],
                        "BERTScore_Recall": metrics["avg_bertscore_recall"],
                    }
                    table_data.append(row)

            # Save results table per dataset
            save_path = os.path.join(save_dir, f"{dataset_name}_evaluation_results.csv")
            df = pd.DataFrame(table_data)
            df.to_csv(save_path, index=False)

            logger.info(f"\nSaved evaluation results summary for {dataset_name} to: {save_path}")
            logger.info("=" * 100)

if __name__ == "__main__":
    # Configuration
    index_path = "./RAG/caregiving_hybrid_index_with_pdfs.pkl"
    gpt_api_key = os.getenv("OPENAI_API_KEY", "")  
    claude_api_key = os.getenv("ANTHROPIC_API_KEY", "") 
    
    try:
        # Initialize evaluator
        evaluator = SQuADRAGEvaluator(
            index_path=index_path,
            gpt_api_key=gpt_api_key,
            claude_api_key=claude_api_key
        )
        
        # Define datasets to evaluate: (name, config, split)
        datasets = [
            # ("squad", None, "validation"),
            # ("pubmed_qa", "pqa_labeled", "train"),
            ("medmcqa", None, "validation")  # From openlifescienceai/medmcqa
        ]
        
        # Run evaluation on datasets
        results = evaluator.evaluate_datasets(datasets=datasets, max_samples=10, use_dataset_context=True)  # Change max_samples or use_dataset_context as needed
        
        # Print and save results
        evaluator.print_results(results)
        
    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        raise