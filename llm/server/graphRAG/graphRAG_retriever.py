import json
import pickle
import networkx as nx
from typing import Dict, List, Tuple, Any, Optional
import re
from datetime import datetime
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

class GraphRAGRetriever:
    def __init__(self, graph_path: str, data_path: str, openai_api_key: str = None):
        """Initialize the GraphRAG Retriever with saved graph and data."""
        self.openai_client = OpenAI(api_key=openai_api_key or os.getenv("OPENAI_API_KEY"))
        self.graph_path = graph_path
        self.data_path = data_path
        self.graph = None
        self.routine_data = None
        self.tfidf_vectorizer = None
        self.routine_vectors = None
        
        self._load_graph_and_data()
        self._build_tfidf_index()

    def _load_graph_and_data(self) -> None:
        """Load the graph and routine data from saved files."""
        try:
            with open(self.graph_path, 'rb') as f:
                self.graph = pickle.load(f)
            
            with open(self.data_path, 'rb') as f:
                self.routine_data = pickle.load(f)
                
            print(f"Loaded graph with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")
            print(f"Loaded {len(self.routine_data)} routines")
            
        except FileNotFoundError as e:
            print(f"Error loading graph files: {e}")
            self.graph = nx.MultiDiGraph()
            self.routine_data = {}

    def _build_tfidf_index(self) -> None:
        """Build TF-IDF index for routine text similarity search."""
        if not self.routine_data:
            return
            
        routine_texts = [data['text'] for data in self.routine_data.values()]
        routine_names = list(self.routine_data.keys())
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        self.routine_vectors = self.tfidf_vectorizer.fit_transform(routine_texts)
        self.routine_names_list = routine_names
        
        print(f"Built TF-IDF index for {len(routine_names)} routines")

    def extract_query_entities(self, query: str) -> Dict[str, List[str]]:
        """Extract entities from user query using LLM."""
        prompt = f"""
        Extract entities from this user query for smart home routine matching:
        
        Query: "{query}"
        
        Identify:
        - TIME: time expressions, time of day
        - LOCATION: rooms mentioned (kitchen, living room, bedroom, bathroom, etc.)
        - ACTION: activities or verbs (e.g., "cooking", "watching", "reading")
        - OBJECT: objects or appliances mentioned
        
        Return as JSON with keys: TIME, LOCATION, ACTION, OBJECT
        Only include entities that are clearly present in the query.
        If no entities are found for a category, return an empty list for that key.
        """
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "Extract entities from queries. Return only valid JSON with TIME, LOCATION, ACTION, OBJECT keys, using empty lists for empty categories."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=300,
                temperature=0.1
            )
            
            result = json.loads(response.choices[0].message.content.strip())
            expected_keys = ['TIME', 'LOCATION', 'ACTION', 'OBJECT']
            for key in expected_keys:
                if key not in result or result[key] is None:
                    result[key] = []
            return result
            
        except Exception as e:
            print(f"Error in query entity extraction: {e}")
            return self._fallback_query_extraction(query)

    def _fallback_query_extraction(self, query: str) -> Dict[str, List[str]]:
        """Fallback query entity extraction using keyword matching."""
        entities = {'TIME': [], 'LOCATION': [], 'ACTION': [], 'OBJECT': []}
        
        query_lower = query.lower()
        
        time_keywords = ['morning', 'afternoon', 'evening', 'night', 'am', 'pm']
        time_patterns = [r'\d{1,2}:\d{2}', r'\d{1,2}\s*(?:am|pm)']
        
        for keyword in time_keywords:
            if keyword in query_lower:
                entities['TIME'].append(keyword)
        
        for pattern in time_patterns:
            matches = re.findall(pattern, query_lower)
            entities['TIME'].extend(matches)
        
        locations = ['kitchen', 'living room', 'bedroom', 'bathroom', 'dining room']
        for loc in locations:
            if loc in query_lower:
                entities['LOCATION'].append(loc)
        
        actions = ['cooking', 'eating', 'watching', 'reading', 'preparing', 'using', 'taking', 'stretching exercises']
        for action in actions:
            if action in query_lower:
                entities['ACTION'].append(action)
        
        return entities

    def find_matching_routines_by_graph(self, query_entities: Dict[str, List[str]], top_k: int = 3) -> List[Tuple[str, float, Dict]]:
        """Find matching routines using graph traversal and entity matching."""
        routine_scores = {}
        
        for routine_name, routine_info in self.routine_data.items():
            score = 0.0
            matched_entities = {'TIME': [], 'LOCATION': [], 'ACTION': [], 'OBJECT': []}
            
            routine_entities = routine_info['entities']
            
            for entity_type, query_ents in query_entities.items():
                routine_ents = routine_entities.get(entity_type, [])
                
                for q_ent in query_ents:
                    for r_ent in routine_ents:
                        if q_ent.lower() == r_ent.lower():
                            score += 2.0
                            matched_entities[entity_type].append(r_ent)
                        elif q_ent.lower() in r_ent.lower() or r_ent.lower() in q_ent.lower():
                            score += 1.0
                            matched_entities[entity_type].append(r_ent)
            
            if score > 0:
                routine_scores[routine_name] = (score, matched_entities)
        
        sorted_routines = sorted(routine_scores.items(), key=lambda x: x[1][0], reverse=True)
        return [(name, score, entities) for name, (score, entities) in sorted_routines[:top_k]]

    def find_matching_routines_by_tfidf(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Find matching routines using TF-IDF similarity."""
        if not self.tfidf_vectorizer or self.routine_vectors is None:
            return []
        
        try:
            query_vector = self.tfidf_vectorizer.transform([query])
            similarities = cosine_similarity(query_vector, self.routine_vectors).flatten()
            
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            return [(self.routine_names_list[i], similarities[i]) for i in top_indices if similarities[i] > 0.1]
            
        except Exception as e:
            print(f"Error in TF-IDF matching: {e}")
            return []

    def get_routine_subgraph(self, routine_name: str, query_entities: Optional[Dict[str, List[str]]] = None) -> Dict[str, Any]:
        """Extract subgraph for a specific routine and expand to include subsequent actions."""
        if routine_name not in self.routine_data:
            return {}
        
        routine_nodes = [n for n, data in self.graph.nodes(data=True) 
                        if data.get('routine') == routine_name]
        
        subgraph = self.graph.subgraph(routine_nodes)
        
        relationships = []
        for u, v, data in subgraph.edges(data=True):
            relationships.append({
                'source': u,
                'target': v,
                'relationship': data.get('relationship', ''),
                'routine': data.get('routine', '')
            })
        
        subsequent_actions = []
        
        if query_entities and query_entities.get('ACTION') and query_entities.get('TIME'):
            query_time_str = query_entities['TIME'][0] if query_entities['TIME'] else None
            query_action = query_entities['ACTION'][0].lower() if query_entities['ACTION'] else None
            
            if query_time_str and query_action:
                try:
                    query_time = datetime.strptime(query_time_str, '%I:%M %p').time()
                except ValueError:
                    query_time = None
                
                # Find action nodes matching the query action
                action_nodes = [n for n in routine_nodes 
                               if self.graph.nodes[n].get('type') == 'action' 
                               and (query_action in n.lower() or n.lower().startswith(query_action[:-3]))]  # Handle 'watching' vs 'watch'
                
                print(f"Matched action nodes for '{query_action}': {action_nodes}")  # Debugging
                
                if query_time:
                    for action_node in action_nodes:
                        for u, v, data in self.graph.out_edges(action_node, data=True):
                            if data.get('relationship') == 'AT_TIME':
                                try:
                                    node_time = datetime.strptime(v, '%I:%M %p').time()
                                    if node_time >= query_time:
                                        for u2, v2, data2 in self.graph.out_edges(v, data=True):
                                            if self.graph.nodes[v2].get('type') == 'action':
                                                subsequent_actions.append({
                                                    'source': u2,
                                                    'target': v2,
                                                    'relationship': data2.get('relationship', ''),
                                                    'routine': data2.get('routine', '')
                                                })
                                except ValueError:
                                    # Handle relative times (e.g., "30 minutes")
                                    if v in ['30 minutes', '20 minutes']:  # Adjust as needed
                                        subsequent_actions.append({
                                            'source': action_node,
                                            'target': v,
                                            'relationship': data.get('relationship', ''),
                                            'routine': data.get('routine', '')
                                        })
                
                # Include AFTER relationships
                for action_node in action_nodes:
                    for u, v, data in self.graph.out_edges(action_node, data=True):
                        if data.get('relationship') == 'AFTER' and self.graph.nodes[v].get('type') == 'action':
                            subsequent_actions.append({
                                'source': u,
                                'target': v,
                                'relationship': 'AFTER',
                                'routine': data.get('routine', '')
                            })
        
        print(f"Subsequent actions found: {subsequent_actions}")  # Debugging
        return {
            'routine_name': routine_name,
            'nodes': [{'id': n, 'type': self.graph.nodes[n].get('type', ''), 'routine': routine_name} 
                     for n in routine_nodes],
            'relationships': relationships,
            'subsequent_actions': subsequent_actions,
            'original_text': self.routine_data[routine_name]['text']
        }

    def retrieve_context_for_query(self, query: str, max_routines: int = 2) -> str:
        """Main retrieval function that returns formatted context for the query."""
        print(f"Retrieving context for query: {query}")
        
        query_entities = self.extract_query_entities(query)
        print(f"Query entities: {query_entities}")
        
        graph_matches = self.find_matching_routines_by_graph(query_entities, top_k=max_routines)
        tfidf_matches = self.find_matching_routines_by_tfidf(query, top_k=max_routines)
        
        all_matches = {}
        
        for routine_name, score, matched_entities in graph_matches:
            all_matches[routine_name] = {
                'graph_score': score,
                'tfidf_score': 0.0,
                'matched_entities': matched_entities,
                'priority': 'graph'
            }
        
        for routine_name, score in tfidf_matches:
            if routine_name in all_matches:
                all_matches[routine_name]['tfidf_score'] = score
            else:
                all_matches[routine_name] = {
                    'graph_score': 0.0,
                    'tfidf_score': score,
                    'matched_entities': {},
                    'priority': 'tfidf'
                }
        
        for routine_name in all_matches:
            match = all_matches[routine_name]
            match['combined_score'] = match['graph_score'] * 0.7 + match['tfidf_score'] * 0.3
        
        sorted_matches = sorted(all_matches.items(), key=lambda x: x[1]['combined_score'], reverse=True)
        selected_routines = sorted_matches[:max_routines]
        
        if not selected_routines:
            return "No matching routines found for the given query."
        
        context_parts = []
        context_parts.append(f"User Query: {query}")
        context_parts.append("Matching User Routines:")
        
        for routine_name, match_info in selected_routines:
            subgraph = self.get_routine_subgraph(routine_name, query_entities)
            
            context_parts.append(f"\n--- {routine_name} ---")
            context_parts.append(f"Routine Description: {subgraph['original_text']}")
            
            if match_info['matched_entities']:
                matched_str = []
                for ent_type, entities in match_info['matched_entities'].items():
                    if entities:
                        matched_str.append(f"{ent_type}: {', '.join(entities)}")
                if matched_str:
                    context_parts.append(f"Matched Elements: {'; '.join(matched_str)}")
            
            relationships = subgraph.get('relationships', [])
            if relationships:
                rel_strings = []
                for rel in relationships[:5]:
                    rel_strings.append(f"{rel['source']} {rel['relationship']} {rel['target']}")
                context_parts.append(f"Key Relationships: {'; '.join(rel_strings)}")
            
            subsequent_actions = subgraph.get('subsequent_actions', [])
            if subsequent_actions:
                action_strings = []
                for action in subsequent_actions[:5]:
                    action_strings.append(f"{action['source']} {action['relationship']} {action['target']}")
                context_parts.append(f"Subsequent Actions: {'; '.join(action_strings)}")
        
        return "\n".join(context_parts)

    def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics."""
        return {
            'num_routines': len(self.routine_data) if self.routine_data else 0,
            'graph_nodes': self.graph.number_of_nodes() if self.graph else 0,
            'graph_edges': self.graph.number_of_edges() if self.graph else 0,
            'tfidf_ready': self.tfidf_vectorizer is not None
        }


# Example usage and testing
if __name__ == "__main__":
    # Initialize retriever
    retriever = GraphRAGRetriever(
        graph_path="./routine_graph.pkl",
        data_path="./routine_data.pkl"
    )
    
    # Test queries
    test_queries = [
        # MORNING QUERIES
        "I'm watching TV in the living room at 7:15 AM",
        
        # # NOON/LUNCH QUERIES
        "It's noon and I want to prepare a sandwich",
        
        # # AFTERNOON QUERIES
        "I want to read my book in the living room this afternoon",
        "It's 2:00 PM and I need to work on my crossword puzzle",
        "It's time for my afternoon walk around the house",
        
        # # EVENING/DINNER QUERIES
        "I'm cooking dinner at 5:30 PM in the kitchen",
        "I want to prepare pasta for my Friday night dinner",
        
        # # BEDTIME QUERIES
        "I need to prepare my clothes for tomorrow morning",

        # # HEALTH & WELLNESS QUERIES
        "It's Monday morning and I want to exercise",
        "I need to take my medications at 8:30 AM",
        
        # # SOCIAL & COMMUNICATION QUERIES
        "It's Tuesday and I want to call my family",
        
        # # MAINTENANCE & CLEANING QUERIES
        # "It's time for my weekly house cleaning",
        # "I want to tend to my indoor plants and herbs",
        # "I need to organize my files and documents",
        # "It's Saturday and I want to test my smoke detectors",
        # "I need to clean my coffee maker and appliances",
        
        # # COOKING & BAKING QUERIES
        # "I want to bake cookies using my mother's recipe",
        # "It's Sunday and I need to do batch cooking",
        # "I'm preparing vegetables for the week",
        # "I want to make my health smoothie",
        # "It's time to organize my spice rack",
        
        # # SEASONAL & WEATHER QUERIES
        # "It's the first warm spring day and I want to open windows",
        # "It's raining and I want to do indoor activities",
        # "It's December 1st and I want to decorate for holidays",
        # "I need to change my wardrobe for the season",
        # "The weather is bad and I want to stay cozy inside",
        
        # # ENTERTAINMENT & LEISURE QUERIES
        # "It's Thursday afternoon and I want to watch a movie",
        # "I want to listen to my vinyl records and look at photos",
        # "It's Monday and I want to do watercolor painting",
        # "I need to work on my knitting project",
        # "I want to play classical music while I relax",
        
        # # TIME-SPECIFIC QUERIES
        # "It's 7:15 AM and I'm in the kitchen",
        # "It's 1:30 PM and I'm ready for lunch",
        # "It's 3:00 PM and I want to take a break",
        # "It's 6:00 PM and I'm starting dinner",
        # "It's 8:30 PM and I'm winding down",
        
        # # ACTIVITY-SPECIFIC QUERIES
        # "I'm feeling lonely and want to connect with someone",
        # "I want to do something creative today",
        # "I need help organizing my daily schedule",
        # "I'm having trouble sleeping and need to relax",
        # "I want to prepare healthy meals for the week",
        
        # # LOCATION-SPECIFIC QUERIES
        # "I'm in the bathroom and need to take my medication",
        # "I'm in the living room and want to watch TV",
        # "I'm in the bedroom and want to do stretches",
        # "I'm in the kitchen and want to cook",
        # "I'm in the dining room and want to eat",
        
        # # MOOD/FEELING QUERIES
        # "I'm feeling tired and want to rest",
        # "I'm energetic and want to be productive",
        # "I'm nostalgic and want to look at old photos",
        # "I'm creative and want to do arts and crafts",
        # "I'm social and want to talk to someone",
        
        # # EMERGENCY/HEALTH QUERIES
        # "I'm not feeling well and need to check my medications",
        # "I want to review my emergency contact information",
        # "I need to use my medical alert device",
        # "I want to do gentle exercises for my breathing",
        # "I need to prepare for a doctor's appointment"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        
        context = retriever.retrieve_context_for_query(query)
        print(context)
    
    # Print stats
    print(f"\n{'='*60}")
    print("Retriever Statistics:")
    print(retriever.get_stats())