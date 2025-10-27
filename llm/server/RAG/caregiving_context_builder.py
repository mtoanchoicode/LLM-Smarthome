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
import fitz  # PyMuPDF for PDF text extraction
from pathlib import Path

nltk.download("punkt")

def extract_text_from_pdf(pdf_path: str) -> Tuple[str, Dict]:
    """
    Extract text and metadata from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
    
    Returns:
        text: Extracted text from the PDF
        metadata: Dictionary with title, url (if available), and source file
    """
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text("text")
        doc.close()
        
        # Create metadata
        filename = os.path.basename(pdf_path)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        title = lines[0] if lines else filename.replace(".pdf", "")
        metadata = {
            "title": title,
            "url": "",
            "source_file": filename
        }
        return text.strip(), metadata
    except Exception as e:
        print(f"Error extracting text from {pdf_path}: {e}")
        return "", {}

def load_caregiving_articles(json_files: List[str], pdf_dir: str) -> Tuple[List[str], List[str], Dict[str, Dict]]:
    """
    Load caregiving articles from JSON files and PDFs, and create chunks.
    
    Args:
        json_files: List of paths to JSON files containing scraped articles
        pdf_dir: Directory containing PDF files
    
    Returns:
        documents: List of text chunks
        chunk_ids: List of chunk identifiers
        metadata: Dictionary mapping chunk_id to article metadata
    """
    documents = []
    chunk_ids = []
    metadata = {}
    article_idx = 0
    json_chunk_counts = {json_file: 0 for json_file in json_files}  # Track chunks per JSON file
    pdf_chunk_count = 0  # Track total chunks from PDFs
    
    # Process JSON files
    for json_file in json_files:
        print(f"Loading articles from: {json_file}")
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                articles = json.load(f)
        except Exception as e:
            print(f"Error reading {json_file}: {e}")
            continue
        
        for article in articles:
            url = article.get('url', '')
            title = article.get('title', '')
            content = article.get('content', '')
            
            if not content or not title:
                continue
            
            # Create chunks from content
            sentences = sent_tokenize(content)
            chunk_size = 4
            for chunk_idx in range(0, len(sentences), chunk_size):
                chunk_sentences = sentences[chunk_idx:chunk_idx + chunk_size]
                chunk_text = ' '.join(chunk_sentences).strip()
                
                if len(chunk_text) > 50:
                    chunk_id = f"json_article_{article_idx}_chunk_{chunk_idx // chunk_size}"
                    documents.append(chunk_text)
                    chunk_ids.append(chunk_id)
                    metadata[chunk_id] = {
                        'title': title,
                        'url': url,
                        'article_index': article_idx,
                        'chunk_index': chunk_idx // chunk_size,
                        'source_file': os.path.basename(json_file),
                        'source_type': 'json'
                    }
                    json_chunk_counts[json_file] += 1  # Increment chunk count for this JSON file
            article_idx += 1
    
    # Process PDFs
    max_files = 200 
    file_count = 0

    if pdf_dir and os.path.exists(pdf_dir):
        print(f"Loading PDFs from: {pdf_dir}")
        for pdf_file in Path(pdf_dir).glob("*.pdf"):
            if file_count >= max_files:
                break

            text, pdf_metadata = extract_text_from_pdf(pdf_file)
            if not text:
                continue

            sentences = sent_tokenize(text)
            chunk_size = 4
            for chunk_idx in range(0, len(sentences), chunk_size):
                chunk_sentences = sentences[chunk_idx:chunk_idx + chunk_size]
                chunk_text = ' '.join(chunk_sentences).strip()

                if len(chunk_text) > 50:
                    chunk_id = f"pdf_article_{article_idx}_chunk_{chunk_idx // chunk_size}"
                    documents.append(chunk_text)
                    chunk_ids.append(chunk_id)
                    metadata[chunk_id] = {
                        'title': pdf_metadata['title'],
                        'url': pdf_metadata['url'],
                        'article_index': article_idx,
                        'chunk_index': chunk_idx // chunk_size,
                        'source_file': pdf_metadata['source_file'],
                        'source_type': 'pdf'
                    }
                    pdf_chunk_count += 1  # Increment PDF chunk count
            article_idx += 1
            file_count += 1
    
    # Print chunk statistics
    print("\nChunk Statistics:")
    for json_file, count in json_chunk_counts.items():
        print(f"- Number of chunks in {os.path.basename(json_file)}: {count}")
    print(f"- Total number of chunks from PDFs: {pdf_chunk_count}")
    
    return documents, chunk_ids, metadata

def build_caregiving_hybrid_index(json_files: List[str], pdf_dir: str, index_path: str = "caregiving_hybrid_index.pkl", faiss_index_path: str = "caregiving_faiss_index.bin"):
    """
    Build hybrid search index for caregiving articles from JSON files and PDFs.
    
    Args:
        json_files: List of paths to JSON files containing articles
        pdf_dir: Directory containing PDF files
        index_path: Path to save the pickle file with index data
        faiss_index_path: Path to save the FAISS index binary file
    
    Returns:
        index_data: Dictionary containing all index components
    """
    print("Loading caregiving articles and PDFs...")
    documents, chunk_ids, metadata = load_caregiving_articles(json_files, pdf_dir)
    
    if not documents:
        raise ValueError("No documents loaded. Check your JSON files and PDF directory.")
    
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
        max_df=0.95,  # Ignore terms in more than 95% of documents
        min_df=2      # Ignore terms in fewer than 2 documents
    )
    tfidf_matrix = tfidf_vectorizer.fit_transform(documents)
    
    # 2. Build semantic search index (FAISS)
    print("Building semantic embeddings...")
    embedding_model = SentenceTransformer('BAAI/bge-base-en-v1.5')
    embeddings = embedding_model.encode(documents, show_progress_bar=True, batch_size=32)  # Reduced batch size for memory efficiency
    
    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    ## Cosine similarity
    # faiss_index = faiss.IndexFlatIP(dimension)
    
    # # Normalize embeddings for cosine similarity
    # embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    # try:
    #     faiss_index.add(embeddings.astype('float32'))
    # except Exception as e:
    #     print(f"Error adding embeddings to FAISS index: {e}")
    #     raise

    ## Euclidean distance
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
    
    # Save hybrid index with all metadata (excluding faiss_index object)
    index_data = {
        "bm25": bm25,
        "tokenized_corpus": tokenized_corpus,
        "tfidf_vectorizer": tfidf_vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "faiss_index_path": faiss_index_path,  # Store path instead of index object
        "embeddings": embeddings,
        "embedding_model_name": 'all-MiniLM-L6-v2',
        "documents": documents,
        "chunk_ids": chunk_ids,
        "metadata": metadata,
        "source_files": json_files + [pdf_dir]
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
    print(f"Articles processed: {len(set(meta['article_index'] for meta in metadata.values()))}")
    
    return index_data

if __name__ == "__main__":
    # Configuration
    json_files = [
        "../data2/caregiver/articles_20250708_224004.json",
        "../data2/agingcare/articles_20250708_225049.json",
        "../data2/cdc/articles_20250708_223002.json"
    ]
    pdf_dir = "../elderly_care_pdfs"
    output_file = "caregiving_hybrid_index_with_pdfs.pkl"
    faiss_index_file = "caregiving_faiss_index.bin"
    
    # Check if files and directory exist
    missing_files = [f for f in json_files if not os.path.exists(f)]
    if missing_files:
        print(f"Error: The following JSON files were not found:")
        for f in missing_files:
            print(f"  - {f}")
        print("Please make sure all JSON files exist before running.")
        exit(1)
    
    if not os.path.exists(pdf_dir):
        print(f"Warning: PDF directory {pdf_dir} not found. Proceeding with JSON files only.")
        pdf_dir = None
    
    try:
        # Build hybrid index
        index_data = build_caregiving_hybrid_index(json_files, pdf_dir, index_path=output_file, faiss_index_path=faiss_index_file)
        
        # Print statistics
        print("\nDataset Statistics:")
        print(f"- Total articles processed: {len(set(meta['article_index'] for meta in index_data['metadata'].values()))}")
        print(f"- Total chunks created: {len(index_data['documents'])}")
        print(f"- Source files: {len(json_files)} JSON files, 1 PDF directory")
        
        # Show sample chunks
        print("\nSample chunks:")
        for i in range(min(3, len(index_data['documents']))):
            chunk_id = index_data['chunk_ids'][i]
            chunk_text = index_data['documents'][i]
            metadata = index_data['metadata'][chunk_id]
            
            print(f"\nChunk {i+1}:")
            print(f"  ID: {chunk_id}")
            print(f"  Title: {metadata['title'][:50]}...")
            print(f"  Text: {chunk_text[:100]}...")
            print(f"  URL: {metadata['url']}")
            print(f"  Source Type: {metadata['source_type']}")
        
    except Exception as e:
        print(f"Error building index: {e}")
        raise