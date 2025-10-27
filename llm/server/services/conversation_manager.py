from datetime import datetime
from typing import List, Dict, Optional
import os
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
import numpy as np
from pymongo import MongoClient
import hashlib
import json

class RAGConversationManager:
    def __init__(
        self, 
        pinecone_api_key: str,
        pinecone_environment: str,
        mongodb_connection_string: str,
        mongodb_database: str = "llm-sm",
        mongodb_collection: str = "conversations",
        embedding_model: str = "all-MiniLM-L6-v2",
        max_history_length: int = 20,
        similarity_threshold: float = 0.7,
        max_retrieved_messages: int = 5
    ):
        # Initialize Pinecone
        self.pc = Pinecone(api_key=pinecone_api_key)
        self.index_name = "llm-sm"
        self.embedding_model = SentenceTransformer(embedding_model)
        self.similarity_threshold = similarity_threshold
        self.max_retrieved_messages = max_retrieved_messages
        self.max_history_length = max_history_length
        
        # Initialize MongoDB
        self.mongo_client = MongoClient(mongodb_connection_string)
        self.db = self.mongo_client[mongodb_database]
        self.collection = self.db[mongodb_collection]
        
        # Create MongoDB indexes for better performance
        self.collection.create_index("session_id")
        self.collection.create_index("timestamp")
        
        # Initialize Pinecone index
        self._initialize_pinecone_index()
    
    def _initialize_pinecone_index(self):
        """Initialize or create Pinecone index"""
        try:
            # Check if index exists
            if self.index_name not in [index.name for index in self.pc.list_indexes()]:
                # Create index with 384 dimensions (for all-MiniLM-L6-v2)
                self.pc.create_index(
                    name=self.index_name,
                    dimension=384,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1"
                    )
                )
            
            self.index = self.pc.Index(self.index_name)
        except Exception as e:
            print(f"Error initializing Pinecone: {e}")
            raise
    
    def _generate_message_id(self, session_id: str, message: str, timestamp: str) -> str:
        """Generate unique ID for a message"""
        content = f"{session_id}_{message}_{timestamp}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _embed_text(self, text: str) -> List[float]:
        """Generate embedding for text"""
        embedding = self.embedding_model.encode(text, convert_to_tensor=False)
        return embedding.tolist()
    
    def add_to_conversation(self, session_id: str, user_message: str, bot_response: str):
        """Add conversation turn to both MongoDB and Pinecone"""
        timestamp = datetime.now()
        
        # Prepare conversation data for MongoDB
        conversation_data = {
            "session_id": session_id,
            "user_message": user_message,
            "bot_response": bot_response,
            "timestamp": timestamp
        }
        
        # Save to MongoDB
        result = self.collection.insert_one(conversation_data)
        mongo_id = str(result.inserted_id)
        
        # Prepare data for Pinecone
        # Store both user message and bot response separately for better retrieval
        user_embedding = self._embed_text(user_message)
        bot_embedding = self._embed_text(bot_response)
        
        # Generate unique IDs
        user_msg_id = self._generate_message_id(session_id, user_message, timestamp.isoformat())
        bot_msg_id = self._generate_message_id(session_id, bot_response, timestamp.isoformat())
        
        # Upsert to Pinecone
        vectors_to_upsert = [
            # {
            #     "id": user_msg_id,
            #     "values": user_embedding,
            #     "metadata": {
            #         "session_id": session_id,
            #         "role": "user",
            #         "content": user_message,
            #         "timestamp": timestamp.isoformat(),
            #         "mongo_id": mongo_id
            #     }
            # },
            {
                "id": bot_msg_id,
                "values": bot_embedding,
                "metadata": {
                    "session_id": session_id,
                    "role": "assistant",
                    "content": bot_response,
                    "timestamp": timestamp.isoformat(),
                    "mongo_id": mongo_id
                }
            }
        ]
        
        try:
            self.index.upsert(vectors=vectors_to_upsert)
        except Exception as e:
            print(f"Error upserting to Pinecone: {e}")
    
    def retrieve_relevant_history(self, query: str, session_id: Optional[str] = None) -> List[Dict]:
        """Retrieve relevant conversation history using vector similarity"""
        try:
            # Generate query embedding
            query_embedding = self._embed_text(query)
            
            # Prepare filter for Pinecone query
            filter_dict = {}
            if session_id:
                filter_dict["session_id"] = session_id
            
            # Query Pinecone
            query_response = self.index.query(
                vector=query_embedding,
                top_k=self.max_retrieved_messages * 2,  # Get more to filter
                include_metadata=True,
                filter=filter_dict if filter_dict else None
            )
            
            print("Pinecone query response:")
            print(query_response)
            
            # Process results and filter by similarity threshold
            relevant_messages = []
            for match in query_response.matches:
                if match.score >= self.similarity_threshold:
                    relevant_messages.append({
                        "role": match.metadata["role"],
                        "content": match.metadata["content"],
                        "timestamp": match.metadata["timestamp"],
                        "similarity_score": match.score,
                        "session_id": match.metadata["session_id"]
                    })
            
            # Sort by timestamp and limit results
            relevant_messages.sort(key=lambda x: x["timestamp"])
            return relevant_messages[:self.max_retrieved_messages]
            
        except Exception as e:
            print(f"Error retrieving from Pinecone: {e}")
            return []
    
    def get_conversation(self, session_id: str) -> List[Dict[str, str]]:
        """Get complete conversation history for a session from MongoDB"""
        try:
            conversations = self.collection.find(
                {"session_id": session_id}
            ).sort("timestamp", 1).limit(self.max_history_length)
            
            history = []
            for conv in conversations:
                # Add user message
                history.append({
                    "role": "user",
                    "content": conv["user_message"],
                    "timestamp": conv["timestamp"].isoformat()
                })
                # Add bot response
                history.append({
                    "role": "assistant", 
                    "content": conv["bot_response"],
                    "timestamp": conv["timestamp"].isoformat()
                })
            
            return history
            
        except Exception as e:
            print(f"Error retrieving conversation from MongoDB: {e}")
            return []
    
    def clear_conversation(self, session_id: str):
        """Clear conversation history for a session from both MongoDB and Pinecone"""
        try:
            # Clear from MongoDB
            self.collection.delete_many({"session_id": session_id})
            
            # Clear from Pinecone (delete by metadata filter)
            # Note: Pinecone doesn't support direct delete by metadata in all tiers
            # As a workaround, we'll fetch IDs first then delete
            query_response = self.index.query(
                vector=[0] * 384,  # Dummy vector
                top_k=10000,  # Large number to get all
                include_metadata=True,
                filter={"session_id": session_id}
            )
            
            ids_to_delete = [match.id for match in query_response.matches]
            if ids_to_delete:
                self.index.delete(ids=ids_to_delete)
                
        except Exception as e:
            print(f"Error clearing conversation: {e}")
    
    def format_history_for_llm(self, history: List[Dict[str, str]], include_relevant: bool = True, query: str = None) -> str:
        """Format conversation history for LLM context"""
        if not history and not include_relevant:
            return ""
        
        formatted_context = ""
        
        # Add relevant history from RAG if requested
        if include_relevant and query:
            relevant_messages = self.retrieve_relevant_history(query)
            if relevant_messages:
                formatted_context += "Relevant past conversations refer to the work that already done and continue (For example after closing laptop you can help them open it):\n"
                for msg in relevant_messages:
                    role = "Human" if msg["role"] == "user" else "Assistant"
                    formatted_context += f"{role}: {msg['content']}\n"
                formatted_context += "\n"
        
        # Add recent conversation history
        # if history:
        #     formatted_context += "Recent conversation:\n"
        #     for message in history[-8:]:  # Last 4 turns (8 messages)
        #         role = "Human" if message["role"] == "user" else "Assistant"
        #         formatted_context += f"{role}: {message['content']}\n"
        #     formatted_context += "\n"
        
        return formatted_context
    
    def get_session_statistics(self, session_id: str) -> Dict:
        """Get statistics for a conversation session"""
        try:
            total_messages = self.collection.count_documents({"session_id": session_id})
            
            # Get first and last message timestamps
            first_msg = self.collection.find_one(
                {"session_id": session_id}, 
                sort=[("timestamp", 1)]
            )
            last_msg = self.collection.find_one(
                {"session_id": session_id}, 
                sort=[("timestamp", -1)]
            )
            
            stats = {
                "session_id": session_id,
                "total_conversations": total_messages,
                "first_message_time": first_msg["timestamp"].isoformat() if first_msg else None,
                "last_message_time": last_msg["timestamp"].isoformat() if last_msg else None
            }
            
            return stats
            
        except Exception as e:
            print(f"Error getting session statistics: {e}")
            return {}
    
    def close_connections(self):
        """Close database connections"""
        if hasattr(self, 'mongo_client'):
            self.mongo_client.close()