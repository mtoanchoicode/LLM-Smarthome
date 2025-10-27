import os
import json
import nltk
import pickle
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize

nltk.download("punkt")

def load_articles_from_json(folder_path):
    documents = []
    filenames = []

    for file in os.listdir(folder_path):
        if file.endswith(".json"):
            with open(os.path.join(folder_path, file), "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                    # If it's a single article dict, make it a list
                    if isinstance(data, dict):
                        data = [data]
                    for item in data:
                        content = item.get("content", "")
                        if content.strip():
                            documents.append(content)
                            filenames.append(item.get("url", file))
                except Exception as e:
                    print(f"Error loading {file}: {e}")
    return documents, filenames

def build_and_save_bm25_index(documents, filenames, index_path="bm25_index.pkl"):
    tokenized_corpus = [word_tokenize(doc.lower()) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)

    with open(index_path, "wb") as f:
        pickle.dump({
            "bm25": bm25,
            "tokenized_corpus": tokenized_corpus,
            "documents": documents,
            "filenames": filenames
        }, f)

    print(f"BM25 index saved to: {index_path}")

if __name__ == "__main__":
    folder = "../data2/agingcare"  # folder containing the .json files
    output_file = "bm25_index.pkl"

    docs, names = load_articles_from_json(folder)
    build_and_save_bm25_index(docs, names, index_path=output_file)
