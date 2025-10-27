import os
import json
import nltk
import pickle
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
from sentence_transformers import SentenceTransformer

nltk.download("punkt")

def load_nda_dataset(json_file_path):
    """
    Load NDA dataset and create chunks based on spans
    """
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    documents = []
    chunk_ids = []
    ground_truth = {}  # For storing which chunks are relevant for each hypothesis
    
    # Process each document
    for doc in data['documents']:
        doc_id = doc['id']
        text = doc['text']
        spans = doc['spans']
        
        # Create chunks based on spans
        doc_chunks = []
        for span_idx, (start, end) in enumerate(spans):
            chunk_text = text[start:end].strip()
            if chunk_text:  # Only add non-empty chunks
                chunk_id = f"doc_{doc_id}_span_{span_idx}"
                doc_chunks.append(chunk_text)
                chunk_ids.append(chunk_id)
                documents.append(chunk_text)
        
        # Process annotations to build ground truth
        if doc['annotation_sets']:
            annotations = doc['annotation_sets'][0]['annotations']
            for hypothesis_key, annotation in annotations.items():
                if annotation['choice'] == 'Entailment' and annotation['spans']:
                    if hypothesis_key not in ground_truth:
                        ground_truth[hypothesis_key] = set()
                    
                    # Add relevant chunk IDs for this hypothesis
                    for span_idx in annotation['spans']:
                        if span_idx < len(spans):  # Ensure span index is valid
                            chunk_id = f"doc_{doc_id}_span_{span_idx}"
                            ground_truth[hypothesis_key].add(chunk_id)
    
    return documents, chunk_ids, ground_truth, data['labels']

def build_and_save_hybrid_index(documents, chunk_ids, ground_truth, labels, index_path="nda_hybrid_index.pkl"):
    """
    Build hybrid index (BM25 + FAISS) and save with metadata
    """
    print(f"Building hybrid search index with {len(documents)} chunks...")
    
    # 1. Build BM25 index
    print("Building BM25 index...")
    tokenized_corpus = [word_tokenize(doc.lower()) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    
    # 2. Build semantic search index (FAISS)
    print("Building semantic embeddings...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = embedding_model.encode(documents, show_progress_bar=True)
    
    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
    
    # Normalize embeddings for cosine similarity
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    faiss_index.add(embeddings.astype('float32'))
    
    # Save hybrid index with all metadata
    index_data = {
        "bm25": bm25,
        "tokenized_corpus": tokenized_corpus,
        "faiss_index": faiss_index,
        "embeddings": embeddings,
        "embedding_model_name": 'all-MiniLM-L6-v2',
        "documents": documents,
        "chunk_ids": chunk_ids,
        "ground_truth": ground_truth,
        "labels": labels
    }
    
    with open(index_path, "wb") as f:
        pickle.dump(index_data, f)
    
    print(f"Hybrid index saved to: {index_path}")
    print(f"Total chunks: {len(documents)}")
    print(f"Embedding dimension: {dimension}")
    print(f"Hypotheses with ground truth: {len(ground_truth)}")
    
    return index_data

if __name__ == "__main__":
    # Configuration
    json_file_path = "../eval_data/contract-nli/test.json" 
    output_file = "nda_hybrid_index.pkl"
    
    if not os.path.exists(json_file_path):
        print(f"Error: Dataset file '{json_file_path}' not found!")
        print("Please make sure the NDA dataset JSON file is in the current directory.")
        exit(1)
    
    try:
        # Load dataset and build hybrid index
        docs, chunk_ids, ground_truth, labels = load_nda_dataset(json_file_path)
        build_and_save_hybrid_index(docs, chunk_ids, ground_truth, labels, index_path=output_file)
        
        # Print some statistics
        print("\nDataset Statistics:")
        print(f"- Total documents processed: {len(set(cid.split('_')[1] for cid in chunk_ids))}")
        print(f"- Total chunks created: {len(docs)}")
        print(f"- Hypotheses with annotations: {len(ground_truth)}")
        
        print("\nSample hypotheses:")
        for i, (hyp_key, hyp_data) in enumerate(labels.items()):
            if i < 3:  # Show first 3
                print(f"- {hyp_key}: {hyp_data['hypothesis']}")
                relevant_chunks = len(ground_truth.get(hyp_key, set()))
                print(f"  Relevant chunks: {relevant_chunks}")
        
    except Exception as e:
        print(f"Error processing dataset: {e}")
        raise