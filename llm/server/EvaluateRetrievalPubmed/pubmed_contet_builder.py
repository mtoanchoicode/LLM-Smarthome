import os
import json
import nltk
import pickle
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize, sent_tokenize
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Dict, Tuple
from datasets import load_dataset
from pathlib import Path
import random

nltk.download("punkt")

def load_pubmedqa_dataset(max_samples: int = 5000) -> Tuple[List[str], List[str], Dict[str, Dict], List[Dict]]:
    """
    Load PubmedQA dataset and create chunks from context sentences.
    
    Args:
        max_samples: Maximum number of samples to process
    
    Returns:
        documents: List of text chunks (context sentences)
        chunk_ids: List of chunk identifiers
        metadata: Dictionary mapping chunk_id to metadata
        qa_pairs: List of question-answer pairs with their associated chunk_ids
    """
    print("Loading PubmedQA dataset...")
    pubmedqa_dataset = load_dataset("pubmed_qa", "pqa_unlabeled", split="train")
    
    # Limit dataset size and shuffle for variety
    dataset_size = min(max_samples, len(pubmedqa_dataset))
    indices = list(range(len(pubmedqa_dataset)))
    random.shuffle(indices)
    selected_indices = indices[:dataset_size]
    
    print(f"Processing {dataset_size} samples from PubmedQA...")
    
    documents = []
    chunk_ids = []
    metadata = {}
    qa_pairs = []
    chunk_idx = 0
    
    for sample_idx, dataset_idx in enumerate(selected_indices):
        item = pubmedqa_dataset[dataset_idx]
        question = item["question"]
        answer = item["long_answer"]
        context_data = item["context"]
        
        # Extract context sentences
        context_sentences = context_data["contexts"]
        
        # Store question-answer pair with associated chunk_ids
        qa_chunk_ids = []
        
        # Process each context sentence as a chunk
        for sent_idx, sentence in enumerate(context_sentences):
            sentence = sentence.strip()
            
            # Skip very short sentences
            if len(sentence) < 20:
                continue
            
            # If sentence is too long, split it further
            if len(sentence) > 500:
                sub_sentences = sent_tokenize(sentence)
                for sub_idx, sub_sent in enumerate(sub_sentences):
                    if len(sub_sent.strip()) > 20:
                        chunk_id = f"pubmed_sample_{sample_idx}_sent_{sent_idx}_sub_{sub_idx}_chunk_{chunk_idx}"
                        documents.append(sub_sent.strip())
                        chunk_ids.append(chunk_id)
                        qa_chunk_ids.append(chunk_id)
                        
                        metadata[chunk_id] = {
                            'sample_index': sample_idx,
                            'dataset_index': dataset_idx,
                            'sentence_index': sent_idx,
                            'sub_sentence_index': sub_idx,
                            'chunk_index': chunk_idx,
                            'question': question,
                            'answer': answer,
                            'source_type': 'pubmedqa'
                        }
                        chunk_idx += 1
            else:
                chunk_id = f"pubmed_sample_{sample_idx}_sent_{sent_idx}_chunk_{chunk_idx}"
                documents.append(sentence)
                chunk_ids.append(chunk_id)
                qa_chunk_ids.append(chunk_id)
                
                metadata[chunk_id] = {
                    'sample_index': sample_idx,
                    'dataset_index': dataset_idx,
                    'sentence_index': sent_idx,
                    'sub_sentence_index': None,
                    'chunk_index': chunk_idx,
                    'question': question,
                    'answer': answer,
                    'source_type': 'pubmedqa'
                }
                chunk_idx += 1
        
        # Store QA pair with associated chunk IDs
        qa_pairs.append({
            'sample_index': sample_idx,
            'dataset_index': dataset_idx,
            'question': question,
            'answer': answer,
            'associated_chunk_ids': qa_chunk_ids
        })
        
        if (sample_idx + 1) % 100 == 0:
            print(f"Processed {sample_idx + 1}/{dataset_size} samples...")
    
    print(f"\nDataset Statistics:")
    print(f"- Total samples processed: {len(qa_pairs)}")
    print(f"- Total chunks created: {len(documents)}")
    print(f"- Average chunks per sample: {len(documents) / len(qa_pairs):.2f}")
    
    return documents, chunk_ids, metadata, qa_pairs

def build_pubmedqa_hybrid_index(max_samples: int = 5000, 
                               index_path: str = "pubmedqa_hybrid_index.pkl", 
                               faiss_index_path: str = "pubmedqa_faiss_index.bin"):
    """
    Build hybrid search index for PubmedQA dataset.
    
    Args:
        max_samples: Maximum number of samples to process
        index_path: Path to save the pickle file with index data
        faiss_index_path: Path to save the FAISS index binary file
    
    Returns:
        index_data: Dictionary containing all index components
    """
    print("Loading PubmedQA dataset and creating chunks...")
    documents, chunk_ids, metadata, qa_pairs = load_pubmedqa_dataset(max_samples)
    
    if not documents:
        raise ValueError("No documents loaded from PubmedQA dataset.")
    
    print(f"Building hybrid search index with {len(documents)} chunks...")
    
    # 1. Build BM25 index
    print("Building BM25 index...")
    tokenized_corpus = [word_tokenize(doc.lower()) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)

    # 2. Build TF-IDF index
    print("Building TF-IDF index...")
    tfidf_vectorizer = TfidfVectorizer(
        tokenizer=word_tokenize,
        lowercase=True,
        stop_words='english',
        max_df=0.95,
        min_df=2
    )
    tfidf_matrix = tfidf_vectorizer.fit_transform(documents)
    
    # 3. Build semantic search index (FAISS)
    print("Building semantic embeddings...")
    embedding_model = SentenceTransformer('BAAI/bge-base-en-v1.5')
    embeddings = embedding_model.encode(documents, show_progress_bar=True, batch_size=32)
    
    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(dimension)
    
    try:
        faiss_index.add(embeddings.astype('float32'))
    except Exception as e:
        print(f"Error adding embeddings to FAISS index: {e}")
        raise
    
    # Save FAISS index separately
    try:
        faiss.write_index(faiss_index, faiss_index_path)
        print(f"FAISS index saved to: {faiss_index_path}")
    except Exception as e:
        print(f"Error saving FAISS index: {e}")
        raise
    
    # Save hybrid index with all metadata
    index_data = {
        "bm25": bm25,
        "tokenized_corpus": tokenized_corpus,
        "tfidf_vectorizer": tfidf_vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "faiss_index_path": faiss_index_path,
        "embeddings": embeddings,
        "embedding_model_name": 'BAAI/bge-base-en-v1.5',
        "documents": documents,
        "chunk_ids": chunk_ids,
        "metadata": metadata,
        "qa_pairs": qa_pairs,
        "dataset_info": {
            "source": "pubmed_qa",
            "split": "train",
            "max_samples": max_samples,
            "total_chunks": len(documents),
            "total_qa_pairs": len(qa_pairs)
        }
    }
    
    try:
        with open(index_path, "wb") as f:
            pickle.dump(index_data, f)
        print(f"Hybrid index saved to: {index_path}")
    except Exception as e:
        print(f"Error saving hybrid index: {e}")
        raise
    
    print(f"Total chunks: {len(documents)}")
    print(f"Embedding dimension: {dimension}")
    print(f"QA pairs processed: {len(qa_pairs)}")
    
    return index_data

if __name__ == "__main__":
    # Configuration
    max_samples = 5000
    output_file = "./pubmedqa_hybrid_index.pkl"
    faiss_index_file = "./pubmedqa_faiss_index.bin"
    
    try:
        # Build hybrid index
        index_data = build_pubmedqa_hybrid_index(
            max_samples=max_samples,
            index_path=output_file, 
            faiss_index_path=faiss_index_file
        )
        
        # Print statistics
        print("\nFinal Dataset Statistics:")
        print(f"- Total QA pairs processed: {len(index_data['qa_pairs'])}")
        print(f"- Total chunks created: {len(index_data['documents'])}")
        print(f"- Average chunks per QA pair: {len(index_data['documents']) / len(index_data['qa_pairs']):.2f}")
        
        # Show sample data
        print("\nSample QA pairs:")
        for i in range(min(3, len(index_data['qa_pairs']))):
            qa = index_data['qa_pairs'][i]
            print(f"\nQA Pair {i+1}:")
            print(f"  Question: {qa['question'][:100]}...")
            print(f"  Answer: {qa['answer'][:100]}...")
            print(f"  Associated chunks: {len(qa['associated_chunk_ids'])}")
            print(f"  Chunk IDs: {qa['associated_chunk_ids'][:3]}...")
        
        print("\nSample chunks:")
        for i in range(min(3, len(index_data['documents']))):
            chunk_id = index_data['chunk_ids'][i]
            chunk_text = index_data['documents'][i]
            metadata_info = index_data['metadata'][chunk_id]
            
            print(f"\nChunk {i+1}:")
            print(f"  ID: {chunk_id}")
            print(f"  Text: {chunk_text[:100]}...")
            print(f"  Sample Index: {metadata_info['sample_index']}")
            print(f"  Question: {metadata_info['question'][:50]}...")
        
    except Exception as e:
        print(f"Error building index: {e}")
        raise