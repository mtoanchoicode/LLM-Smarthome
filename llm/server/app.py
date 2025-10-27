# Good morning. It’s 8:00 AM, and I’m about to have breakfast in the kitchen. Can you help me set up the space for it?
# Ok now what you need to do is set up the table and play music for me do it now
# I just heard a noise outside. Can you check the front door camera and tell me if everything’s okay? I’m a bit worried since it sounded loud.
# I’m back to finishing my breakfast setup in the kitchen. Do you remember what I told you to do?

import os
import json
import requests
import pandas as pd
from flask import Flask, request, Response, stream_with_context, session, jsonify
from flask_cors import CORS
from SmartHomeCommandExtractor import SmartHomeCommandExtractor
from RAG.bm25_retriever import BM25Retriever
from RAG.caregiving_context_retriever import CaregivingHybridRetriever
from services.conversation_manager import RAGConversationManager
from graphRAG.graphRAG_retriever_2 import GraphRAGRetriever
from dotenv import load_dotenv
load_dotenv()

app = Flask(__name__)
CORS(app, origins=["http://localhost:3000"], supports_credentials=True)
app.secret_key = 'your_secret_key'

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"
LOG_FILE = 'conversation_log.txt'
TASK_FILE = './task.csv'

# Load config
with open("smarthome/actions.json") as f:
    actions = json.load(f)
with open("smarthome/synonyms.json") as f:
    synonym_map = json.load(f)
with open("smarthome/room_actions.json") as f:
    room_actions = json.load(f)
with open("smarthome/object_room_map.json") as f:
    object_room_map = json.load(f)

extractor = SmartHomeCommandExtractor(
    actions=actions,
    synonym_map=synonym_map,
    room_actions=room_actions,
    object_room_map=object_room_map,
    threshold=0.3
)

gpt_api_key = os.getenv("OPENAI_API_KEY", "")  
claude_api_key = os.getenv("ANTHROPIC_API_KEY", "")  
retriever = CaregivingHybridRetriever(gpt_api_key=gpt_api_key, 
                                      claude_api_key=claude_api_key,
                                      index_path="./RAG/caregiving_hybrid_index_with_pdfs.pkl",
                                      bin_path="./RAG/caregiving_faiss_index.bin")


with open('./graphRAG/knowledge_graph.json', 'r') as f:
    graph_data = json.load(f)

# Initialize retriever
action_retriever = GraphRAGRetriever(graph_data)

rag_conversation_manager = RAGConversationManager(
    pinecone_api_key=os.getenv("PINECONE_API_KEY"),
    pinecone_environment=os.getenv("PINECONE_ENVIRONMENT", "us-east-1"),
    mongodb_connection_string=os.getenv("MONGODB_CONNECTION_STRING"),
    mongodb_database=os.getenv("MONGODB_DATABASE", "llm-sm"),
    similarity_threshold=0.5,
    max_retrieved_messages=3
)


bm25_retriever = BM25Retriever(index_path="./RAG/bm25_index.pkl")

ROOM_ID_MAP = {
    "living room": 201,
    "kitchen": 1,
    "bedroom": 301,
    "bathroom": 401
}

# === Helper functions ===
def write_to_txt(user_prompt, assistant_response, conversation_id):
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(f"ID: {conversation_id}\n")
        f.write(f"User Prompt: {user_prompt}\n")
        f.write(f"Assistant Response: {assistant_response}\n")
        f.write('-' * 50 + '\n')

def get_context():
    return session.get('context', "")

def update_context(user_prompt, assistant_response):
    context = get_context()
    session['context'] = f"{context}\nUser: {user_prompt}\nAssistant: {assistant_response}"

def parse_user_feedback(user_input, original_actions):
    user_input = user_input.lower()
    result = {}
    global_accept = any(kw in user_input for kw in ["yes", "all is good", "that's fine", "okay", "perfect", "go ahead"])
    negative_phrases = ["i don't want", "except", "but not", "no need", "skip", "remove"]
    for action in original_actions:
        action = action.lower()
        obj = action.split()[-1]
        if any(neg in user_input and obj in user_input for neg in negative_phrases):
            result[action] = "rejected"
        elif f"only want the {obj}" in user_input or f"just the {obj}" in user_input:
            result[action] = "confirmed"
        elif global_accept:
            result[action] = "confirmed"
        else:
            result[action] = "pending"
    return result

def save_tasks_to_csv(results):
    print(f"[Saving {len(results)} smart home tasks to CSV]")
    if not os.path.exists(TASK_FILE) or os.stat(TASK_FILE).st_size == 0:
        df_existing = pd.DataFrame()
        current_id = 1
    else:
        df_existing = pd.read_csv(TASK_FILE)
        if "ID" not in df_existing.columns or df_existing["ID"].dropna().empty:
            current_id = 1
        else:
            current_id = int(df_existing["ID"].max()) + 1

    new_rows = []
    for r in results:
        room_number = ROOM_ID_MAP.get(r["room"], "")
        new_row = {
            "ID": current_id,
            "user_prompt": r["sentence"].strip(),
            "RoomNumber": room_number,
            "Object": r["object"] or "",
            "Action": r["action"].lower(),
            "Status": "not done",
            "Agent_id": ""
        }
        new_rows.append(new_row)
        current_id += 1

    df_new = pd.DataFrame(new_rows)
    if df_existing.empty:
        df_new.to_csv(TASK_FILE, index=False)
    else:
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        df_combined.to_csv(TASK_FILE, index=False)

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.json
    history_enabled = data.get("history_enabled", True)
    session_id = data.get("session_id", "")
    prompt = data.get("prompt", "").strip()
    if not prompt:
        return Response("Missing prompt", status=400)

    context = get_context()
    retriever_context = retriever.get_context_for_question(prompt, max_context_length=2000, search_mode='hybrid', alpha=0.7)
    action_context = action_retriever.query(prompt)
    print(action_context)
    if action_context:
        first = action_context[0]  # take the first QueryResult
        path_str = ", then ".join(first.path[1:]) 
        routine = first.routines[0] if first.routines else ""
        result_str = f"{path_str} in {routine}"
        print(result_str)
        print(f"Action Context:\n{result_str}\n")
    else:
        result_str = ""
        print("No relevant actions found in the knowledge graph.\n")

    if history_enabled:
        recent_history = rag_conversation_manager.get_conversation(session_id)

        # Take the last 4 turns in mongodb and retrieve relevant context from Pinecone with query
        history_context = rag_conversation_manager.format_history_for_llm(
            recent_history, 
            include_relevant=history_enabled, 
            query=prompt
        )
        full_context = "\nChat history:\n" + history_context + "Possible Next action" + action_context # "\nRelevant document (refer if need):\n" + retriever_context
    else:
        full_context = "Possible Next action " + result_str #+ "\nRelevant document (refer if need):\n" + retriever_context

    def stream_response():
        assistant_response = ""

        try:
            response = retriever.generate_response_gpt(prompt, full_context)
            assistant_response += response

            if history_enabled:
                rag_conversation_manager.add_to_conversation(session_id, prompt, response)


            write_to_txt(prompt, assistant_response, session_id)
            update_context(prompt, assistant_response)

            print(f"Context used for response:\n{full_context}\n")

            if any(k in prompt.lower() for k in ["yes", "sure", "please simulate", "go ahead with simulation"]):
                suggested_results = extractor.extract(assistant_response)
                print(f"[Extracted {len(suggested_results)} smart home tasks from response]")
                session['last_suggestions'] = [f"{r['action'].capitalize()} {r['object']}" for r in suggested_results if r['object']]
                suggested_actions = [f"{r['action'].lower()} {r['object']}" for r in suggested_results if r['object']]
                print(f"[Suggested actions: {', '.join(suggested_actions)}]")
                intent_result = parse_user_feedback(prompt, suggested_actions)
                confirmed_actions = [act for act, status in intent_result.items() if status == "confirmed"]
                if confirmed_actions:
                    filtered_results = [
                        r for r in suggested_results
                        if f"{r['action'].lower()} {r['object']}" in confirmed_actions
                    ]
                    if filtered_results:
                        save_tasks_to_csv(filtered_results)
                        print(f"[Saved {len(filtered_results)} smart home tasks]")
                else:
                    print("[No confirmed smart home actions detected.]")

            yield assistant_response

        except Exception as e:
            yield f"[Request error] {str(e)}"

    return Response(stream_with_context(stream_response()), content_type='text/plain')

@app.route("/clear_conversation", methods=["POST"])
def clear_conversation():
    """Clear conversation history for a session from both MongoDB and Pinecone"""
    try:
        data = request.get_json()  # Use get_json() instead of request.json
        session_id = data.get("session_id", "")
        rag_conversation_manager.clear_conversation(session_id)
        
        return jsonify({
            "status": "success",
            "message": f"Conversation cleared for session {session_id}"
        }), 200
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Request error: {str(e)}"
        }), 400

@app.route("/api/chat_2", methods=["POST"])
def chat_2():
    data = request.json
    prompt = data.get("prompt", "").strip()
    if not prompt:
        return Response("Missing prompt", status=400)

    context = get_context()
    bm25_context = "\n".join([doc for _, doc in bm25_retriever.get_top_k_filenames(prompt, k=2)])
    print(f"BM25 Context:\n{bm25_context}\n")
    combined_prompt = f"""
        You are a helpful assistant.
        Use the provided context to answer or act appropriately.

        Previous Dialog:
        {context}

        Relevant Documents:
        {bm25_context}

        User: {prompt}
        Assistant:"""

    def stream_response():
        payload = {
            "model": MODEL_NAME,
            "prompt": combined_prompt,
            "stream": True
        }

        assistant_response = ""

        try:
            with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=120) as r:
                if r.status_code != 200:
                    yield f"Error from Ollama: {r.status_code}"
                    return
                for line in r.iter_lines():
                    if line:
                        try:
                            data = json.loads(line.decode("utf-8"))
                            assistant_response += data.get("response", "")
                        except Exception as e:
                            yield f"[Decode error] {str(e)}"

            conversation_id = str(hash(f"{prompt}{assistant_response}"))
            write_to_txt(prompt, assistant_response, conversation_id)
            update_context(prompt, assistant_response)

            if any(k in prompt.lower() for k in ["yes", "sure", "please simulate", "go ahead with simulation"]):
                suggested_results = extractor.extract(assistant_response)
                print(f"[Extracted {len(suggested_results)} smart home tasks from response]")
                session['last_suggestions'] = [f"{r['action'].capitalize()} {r['object']}" for r in suggested_results if r['object']]
                suggested_actions = [f"{r['action'].lower()} {r['object']}" for r in suggested_results if r['object']]
                print(f"[Suggested actions: {', '.join(suggested_actions)}]")
                intent_result = parse_user_feedback(prompt, suggested_actions)
                confirmed_actions = [act for act, status in intent_result.items() if status == "confirmed"]
                if confirmed_actions:
                    filtered_results = [
                        r for r in suggested_results
                        if f"{r['action'].lower()} {r['object']}" in confirmed_actions
                    ]
                    if filtered_results:
                        save_tasks_to_csv(filtered_results)
                        print(f"[Saved {len(filtered_results)} smart home tasks]")
                else:
                    print("[No confirmed smart home actions detected.]")

            yield assistant_response

        except Exception as e:
            yield f"[Request error] {str(e)}"

    return Response(stream_with_context(stream_response()), content_type='text/plain')

@app.route("/")
def home():
    return "Flask RAG + BM25 + SmartHomeCommandExtractor is running."

if __name__ == "__main__":
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, 'w', encoding='utf-8') as f:
            f.write("Conversation Log:\n" + "=" * 50 + "\n")
    app.run(debug=True)
