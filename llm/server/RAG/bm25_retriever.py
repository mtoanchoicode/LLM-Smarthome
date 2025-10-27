import pickle
from nltk.tokenize import word_tokenize

class BM25Retriever:
    def __init__(self, index_path="./bm25_index.pkl"):
        with open(index_path, "rb") as f:
            data = pickle.load(f)
            self.bm25 = data["bm25"]
            self.documents = data["documents"]
            self.filenames = data["filenames"]

    def get_top_k_docs(self, query, k=5):
        tokenized_query = word_tokenize(query.lower())
        return self.bm25.get_top_n(tokenized_query, self.documents, n=k)

    def get_top_k_filenames(self, query, k=5):
        tokenized_query = word_tokenize(query.lower())
        scores = self.bm25.get_scores(tokenized_query)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(self.filenames[i], self.documents[i]) for i, _ in ranked[:k]]