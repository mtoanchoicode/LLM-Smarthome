# Evaluate Model on RAG-Token & RAG-Sequence
import os
import ollama
from datasets import load_dataset, Dataset
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings  # Corrected import
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from ragas import evaluate
from ragas.metrics import context_precision, context_recall
import nltk
from rouge_score import rouge_scorer
from rapidfuzz import fuzz
# 1. Ensure Ollama is Running
print("Ensuring Ollama is running...")
os.system("ollama serve &")  # Start Ollama in background

# 2. Load & Format HotpotQA Dataset, can be replace by another dataset 
#See more in folder dataset (csQA, wiQA, svamp)
dataset = load_dataset("hotpot_qa", "fullwiki", split="validation[:100]")

def format_dataset(dataset):
    formatted_data = []
    for sample in dataset:
        question = sample["question"]
        answer = sample["answer"]

        # Ensure context is a flat list of strings
        context_sentences = []
        for sentence in sample["context"]["sentences"]:
            if isinstance(sentence, list):
                context_sentences.extend(sentence)
            else:
                context_sentences.append(sentence)
        context = " ".join(context_sentences)  # Merge sentences

        formatted_data.append({"question": question, "answer": answer, "context": context})
    
    return formatted_data

formatted_dataset = format_dataset(dataset)
documents = [Document(page_content=sample["context"], metadata={"question": sample["question"], "answer": sample["answer"]}) for sample in formatted_dataset]
print(" Loaded and formatted dataset.")

# 3. Implement RAG using Ollama
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(documents)

embeddings = OllamaEmbeddings(model="llama3")  # Fixed import
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
retriever = vectorstore.as_retriever()

# 4. Fix Ollama LLM Function (Extract Text Properly)
def ollama_llm(question, context):
    formatted_prompt = f"Question: {question}\n\nContext: {context}"
    response = ollama.chat(model="llama3", messages=[{"role": "user", "content": formatted_prompt}])
    return response["message"]["content"]  # Extract only the text content

def rag_chain(question):
    retrieved_docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return ollama_llm(question, context)  # Fixed: Ensures response is a string

print("RAG pipeline setup complete.")

nltk.download("punkt")

# Function for RAG-Token Overlap
def rag_token_overlap(retrieved_contexts, ground_truth):
    """
    Measures token overlap between retrieved context and ground truth answer.
    """
    context_text = " ".join(retrieved_contexts)  # Merge all retrieved contexts
    ground_tokens = set(nltk.word_tokenize(ground_truth.lower()))
    context_tokens = set(nltk.word_tokenize(context_text.lower()))

    overlap = len(ground_tokens & context_tokens) / max(len(ground_tokens), 1)
    return overlap

# Function for RAG-Sequence Overlap
def rag_sequence_overlap(predicted_answer, ground_truth):
    """
    Measures sequence similarity using ROUGE-L and token-based fuzzy matching.
    """
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_score = scorer.score(ground_truth, predicted_answer)["rougeL"].fmeasure

    fuzz_score = fuzz.token_sort_ratio(predicted_answer, ground_truth) / 100  # Normalize to 0-1
    return (rouge_score + fuzz_score) / 2  # Average both scores

results = []
for sample in formatted_dataset:
    question = sample["question"]
    ground_truth = sample["answer"]

    # Retrieve context
    retrieved_docs = retriever.invoke(question)
    retrieved_contexts = [doc.page_content for doc in retrieved_docs]

    # Generate answer
    predicted_answer = ollama_llm(question, "\n\n".join(retrieved_contexts))

    # Compute metrics
    token_overlap = rag_token_overlap(retrieved_contexts, ground_truth)
    sequence_overlap = rag_sequence_overlap(predicted_answer, ground_truth)

    results.append({
        "question": question,
        "ground_truth": ground_truth,
        "generated_answer": predicted_answer,
        "retrieved_contexts": retrieved_contexts,
        "rag_token_overlap": token_overlap,
        "rag_sequence_overlap": sequence_overlap,
    })

# Convert to dataset format
eval_dataset = Dataset.from_list(results)

# Print Average Scores
avg_token_overlap = sum(r["rag_token_overlap"] for r in results) / len(results)
avg_sequence_overlap = sum(r["rag_sequence_overlap"] for r in results) / len(results)

print(f"RAG Evaluation Results:")
print(f"Average RAG-Token Overlap: {avg_token_overlap:.4f}")
print(f"Average RAG-Sequence Overlap: {avg_sequence_overlap:.4f}")


#If the computer can install ragas.llm.interface can try annother option
# Evaluate Using RAGAS
# eval_samples = []
# for i, sample in enumerate(formatted_dataset):
#     question = sample["question"]
#     ground_truth = sample["answer"]

#     print(f"Evaluating {i+1}/{len(formatted_dataset)}: {question}")

#     # Retrieve context
#     retrieved_docs = retriever.invoke(question)
#     retrieved_contexts = [doc.page_content for doc in retrieved_docs]  # Extract text

#     # Generate an answer using the retrieved context
#     predicted_answer = ollama_llm(question, "\n\n".join(retrieved_contexts))

#     eval_samples.append({
#         "question": question,
#         "ground_truth": ground_truth,
#         "generated_answer": predicted_answer,  # Ensuring it's a string
#         "retrieved_contexts": retrieved_contexts  # Required column for RAGAS
#     })
# # Convert dataset for RAGAS
# ragas_dataset = Dataset.from_list(eval_samples)

# # 6. Run RAGAS Evaluation
# score = evaluate(ragas_dataset, metrics=[context_precision, context_recall])
# print("Evaluation Score:\n", score)