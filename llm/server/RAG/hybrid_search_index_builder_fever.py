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

def load_wiki_dataset(wiki_folder_path):
    """
    Load wiki-pages dataset from multiple JSONL files and create chunks if text is too long
    """
    documents = []
    titles = []
    
    for i in range(1, 120):  # wiki-001.jsonl to wiki-119.jsonl
        file_name = f"wiki-{str(i).zfill(3)}.jsonl"
        file_path = os.path.join(wiki_folder_path, file_name)
        
        if not os.path.exists(file_path):
            print(f"Warning: File {file_path} not found, skipping...")
            continue
            
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    doc = json.loads(line.strip())
                    doc_id = doc['id']
                    text = doc['text']
                    
                    # Skip empty texts
                    if not text.strip():
                        continue
                        
                    # Chunk text if too long (e.g., > 1000 words)
                    words = text.split()
                    max_chunk_words = 1000
                    if len(words) > max_chunk_words:
                        for chunk_idx in range(0, len(words), max_chunk_words):
                            chunk_text = ' '.join(words[chunk_idx:chunk_idx + max_chunk_words])
                            documents.append(chunk_text)
                            titles.append(f"{doc_id}_chunk_{chunk_idx//max_chunk_words}")
                    else:
                        documents.append(text)
                        titles.append(doc_id)
                        
                except json.JSONDecodeError:
                    print(f"Warning: Failed to parse line in {file_name}, skipping...")
                    continue
    
    return documents, titles

def build_and_save_hybrid_index(documents, titles, index_path="wiki_hybrid_index.pkl"):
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
    
    # Save hybrid index with metadata
    index_data = {
        "bm25": bm25,
        "tokenized_corpus": tokenized_corpus,
        "faiss_index": faiss_index,
        "embeddings": embeddings,
        "embedding_model_name": 'all-MiniLM-L6-v2',
        "documents": documents,
        "titles": titles
    }
    
    with open(index_path, "wb") as f:
        pickle.dump(index_data, f)
    
    print(f"Hybrid index saved to: {index_path}")
    print(f"Total chunks: {len(documents)}")
    print(f"Embedding dimension: {dimension}")
    
    return index_data

if __name__ == "__main__":
    # Configuration
    wiki_folder_path = "../eval_data/wiki-pages"
    output_file = "wiki_hybrid_index.pkl"
    
    if not os.path.exists(wiki_folder_path):
        print(f"Error: Wiki folder '{wiki_folder_path}' not found!")
        print("Please make sure the wiki-pages folder is in the current directory.")
        exit(1)
    
    try:
        # Load dataset and build hybrid index
        docs, titles = load_wiki_dataset(wiki_folder_path)
        build_and_save_hybrid_index(docs, titles, index_path=output_file)
        
        # Print some statistics
        print("\nDataset Statistics:")
        print(f"- Total articles processed: {len(set(t.split('_chunk_')[0] for t in titles))}")
        print(f"- Total chunks created: {len(docs)}")
        
        print("\nSample document titles:")
        for i, title in enumerate(titles[:3]):
            print(f"- {title}")
        
    except Exception as e:
        print(f"Error processing dataset: {e}")
        raise