import argparse
import os
import json
import random
import re
import heapq
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GatedGraphConv
from eval import evaluate_ToG_retriever

@dataclass
class QueryResult:
    path: List[str]
    score: float
    routines: List[str]
    explanation: str
    context: Optional[str] = None

class GGNNSequencePredictor(nn.Module):
    """Improved Gated Graph Neural Network for next action prediction"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Input projection with layer norm
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        
        # GGNN layers with dropout
        self.ggnn = GatedGraphConv(hidden_dim, num_layers)
        self.gnn_dropout = nn.Dropout(0.2)
        
        # Output layers with deeper network
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc4 = nn.Linear(hidden_dim // 2, output_dim)
        self.dropout = nn.Dropout(0.3)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim // 2)
        
    def forward(self, x, edge_index, edge_weight=None):
        # Project and normalize
        x = self.input_proj(x)
        x = self.input_norm(x)
        x = F.relu(x)
        
        # Apply GGNN with dropout
        x_gnn = self.ggnn(x, edge_index)
        x_gnn = self.gnn_dropout(x_gnn)
        
        # Residual connection
        x = x + x_gnn
        
        # Prediction head with additional layer
        x = self.fc1(x)
        x = self.norm1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = self.norm2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc3(x)
        x = self.norm3(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc4(x)
        
        return x

class SequencePredictor:
    """Predicts future action sequences using trained GNN"""
    
    def __init__(self, model_path='models/gnn_model.pt', 
                 mappings_path='models/action_index.json',
                 routine_weights_path=None):
        
        # Load model
        checkpoint = torch.load(model_path, map_location='cpu')
        self.model = GGNNSequencePredictor(
            checkpoint['input_dim'],
            checkpoint['hidden_dim'],
            checkpoint['output_dim'],
            checkpoint['num_layers']
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Load mappings
        with open(mappings_path, 'r') as f:
            mappings = json.load(f)
        
        self.action_to_id = mappings['action_to_id']
        self.id_to_action = {int(k): v for k, v in mappings['id_to_action'].items()}
        self.location_to_id = mappings['location_to_id']
        self.sensor_to_id = mappings['sensor_to_id']
        
        # Load routine weights if provided
        self.routine_weights = {}
        if routine_weights_path:
            try:
                with open(routine_weights_path, 'r') as f:
                    self.routine_weights = json.load(f)
            except:
                print(f"Warning: Could not load routine weights from {routine_weights_path}")
        
        print(f"Model loaded: {len(self.action_to_id)} actions")
    
    def extract_action_from_query(self, query, routine_context=None):
        """
        Extract action from natural language query
        Simple rule-based extraction (can be enhanced with LLM)
        """
        query_lower = query["query_text"].lower()
        
        # Common patterns
        patterns = [
            r"just (?:did|finished|completed) (.+)",
            r"(?:doing|performing) (.+)",
            r"currently (.+)",
            r"after (.+)",
        ]
        
        extracted_action = None
        
        for pattern in patterns:
            match = re.search(pattern, query_lower)
            if match:
                extracted_action = match.group(1).strip()
                break
        
        if not extracted_action:
            # Try to find any known action in the query
            for action in self.action_to_id.keys():
                if action.lower() in query_lower:
                    extracted_action = action
                    break
        
        # Extract routine context
        if routine_context is None:
            routine_keywords = ['morning', 'evening', 'afternoon', 'night', 'weekday', 'weekend']
            for keyword in routine_keywords:
                if keyword in query_lower:
                    routine_context = keyword
                    break
        
        # Other context (location, sensors, timestamp)
        other_context = {}
        if 'location' in query:
            other_context['location'] = query['location']
        # if 'sensors' in query:
        #     other_context['sensors'] = query['sensors']
        if 'timestamp' in query:
            other_context['timestamp'] = query['timestamp']
        
        return extracted_action, routine_context, other_context
    
    def encode_time_features(self, timestamp_str):
        """Encode timestamp as sin/cos features (MUST match training)"""
        try:
            dt = datetime.fromisoformat(timestamp_str)
            hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
            
            # Cyclical encoding for hour
            hour_sin = np.sin(2 * np.pi * hour / 24)
            hour_cos = np.cos(2 * np.pi * hour / 24)
            
            # Day of week encoding
            day_of_week = dt.weekday()  # 0=Monday, 6=Sunday
            day_sin = np.sin(2 * np.pi * day_of_week / 7)
            day_cos = np.cos(2 * np.pi * day_of_week / 7)
            
            return [hour_sin, hour_cos, day_sin, day_cos]
        except:
            return [0.0, 0.0, 0.0, 0.0]
    
    def compute_time_delta(self, timestamp1, timestamp2):
        """Compute time difference in minutes"""
        try:
            dt1 = datetime.fromisoformat(timestamp1)
            dt2 = datetime.fromisoformat(timestamp2)
            delta = (dt2 - dt1).total_seconds() / 60.0
            return delta
        except:
            return 0.0
    
    def create_node_features(self, action, other_context, prev_timestamp=None):
        """
        Create a feature vector for prediction that MATCHES training format
        """
        # Action one-hot
        action_vec = [0.0] * len(self.action_to_id)
        if action in self.action_to_id:
            action_vec[self.action_to_id[action]] = 1.0
        else:
            print(f"Warning: Unknown action '{action}', using zero vector")
        
        # Time features (hour + day of week) - MUST match training
        timestamp = other_context.get("timestamp")
        time_features = self.encode_time_features(timestamp)
        
        # Location one-hot
        location_vec = [0.0] * len(self.location_to_id)
        if 'location' in other_context:
            location = other_context['location']
            if location in self.location_to_id:
                location_vec[self.location_to_id[location]] = 1.0
        
        # Time delta from previous action (normalized)
        if prev_timestamp and timestamp:
            time_delta = self.compute_time_delta(prev_timestamp, timestamp)
            time_delta_norm = np.log1p(time_delta) / np.log1p(360.0)
        else:
            time_delta_norm = 0.0
        
        # Concatenate: action + time(4) + location + time_delta(1)
        features = action_vec + time_features + location_vec # + [time_delta_norm]
        
        # # Sensors multi-hot encoding
        # sensor_vec = [0.0] * len(self.sensor_to_id)
        # if other_context and 'sensors' in other_context:
        #     sensors = other_context['sensors']
        #     if isinstance(sensors, list):
        #         for sensor in sensors:
        #             if sensor in self.sensor_to_id:
        #                 sensor_vec[self.sensor_to_id[sensor]] = 1.0
        
        # Duration (default normalized)
        # duration_normalized = 0.5
        
        # Verify dimension matches
        expected_dim = len(self.action_to_id) + 4 + len(self.location_to_id)
        if len(features) != expected_dim:
            raise ValueError(f"Feature dimension mismatch! Got {len(features)}, expected {expected_dim}")
        
        return features
    
    def predict_next_action(self, current_action, other_context, top_k=5):
        """
        Predict top-k next actions given current action
        Returns list of (action_name, probability) tuples
        """
        if current_action not in self.action_to_id:
            print(f"Warning: Unknown action '{current_action}'")
            return []
        
        # Create feature vector for current action
        features = self.create_node_features(current_action, other_context)
        x = torch.tensor([features], dtype=torch.float)
        
        # Create dummy edge (self-loop for single node prediction)
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        
        # Get predictions
        with torch.no_grad():
            logits = self.model(x, edge_index)
            probs = F.softmax(logits[0], dim=0)
        
        # Get top-k predictions
        top_probs, top_indices = torch.topk(probs, min(top_k, len(probs)))
        
        results = []
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
            action_name = self.id_to_action[idx]
            results.append((action_name, prob))
        
        return results
    
    def get_routine_weight(self, action_from, action_to, routine_context):
        """Get routine-based transition weight"""
        if not self.routine_weights or not routine_context:
            return 0.5
        
        edge_key = f"{action_from}→{action_to}"
        if edge_key not in self.routine_weights['edges']:
            return 0.5
        edge = self.routine_weights['edges'][edge_key]
        has_routine_weight = routine_context in edge['weight_by_routine']
        routine_weight = edge['weight_by_routine'].get(routine_context, 0)
        global_weight = edge['weight_global']

        return routine_weight if has_routine_weight else global_weight
    
    def beam_search_predict(self, start_action, other_context, depth=3, beam_width=5, 
                           top_k=3, use_hybrid=True, routine_context=None,
                           alpha=0.7):

        if start_action not in self.action_to_id:
            print(f"Error: Unknown starting action '{start_action}'")
            return []
        
        # Initialize beam with starting action
        # Each beam item: (sequence, cumulative_score)
        beam = [([start_action], 0.0)]
        
        for step in range(depth):
            candidates = []
            
            for sequence, score in beam:
                current_action = sequence[-1]
                
                # Get GNN predictions
                next_actions = self.predict_next_action(current_action, other_context, top_k=beam_width)
                print("next_actions:", next_actions)
                for next_action, gnn_prob in next_actions:
                    # Avoid immediate repetition
                    if next_action == current_action:
                        continue
                    
                    # Calculate edge score
                    if use_hybrid and routine_context:
                        routine_weight = self.get_routine_weight(
                            current_action, next_action, routine_context
                        )
                        edge_score = alpha * gnn_prob + (1 - alpha) * routine_weight
                    else:
                        edge_score = gnn_prob
                    
                    # Add to candidates
                    new_sequence = sequence + [next_action]
                    new_score = score + np.log(edge_score + 1e-10)  # log probability
                    
                    candidates.append((new_sequence, new_score))
            
            # Keep top beam_width candidates
            beam = heapq.nlargest(beam_width, candidates, key=lambda x: x[1])
            
            if not beam:
                break
        
        # Return top-k sequences
        top_sequences = heapq.nlargest(top_k, beam, key=lambda x: x[1])
        
        # Convert log scores back to probabilities (normalized)
        max_score = max(s for _, s in top_sequences) if top_sequences else 0
        results = []
        for seq, score in top_sequences:
            # Normalize score
            normalized_score = np.exp(score - max_score)
            results.append((seq, normalized_score))
        
        return results
    
    def predict_sequences(self, query, depth=3, top_k=3, use_hybrid=True, 
                         routine_context=None, beam_width=5, alpha=0.7):
        # Extract action and routine
        start_action, extracted_routine, other_context = self.extract_action_from_query(
            query, routine_context
        )
        
        # Run beam search (Use the action and routine from query if available)
        sequences = self.beam_search_predict(
            start_action=query["start_action"],
            other_context=other_context,
            depth=depth,
            beam_width=beam_width,
            top_k=top_k,
            use_hybrid=use_hybrid,
            routine_context=query["routine_context"],
            alpha=alpha
        )
        
        return sequences, routine_context


def main():
    parser = argparse.ArgumentParser(description='Predict action sequences')
    parser.add_argument('--depth', type=int, default=3, 
                       help='Length of predicted sequence')
    parser.add_argument('--top_k', type=int, default=5, 
                       help='Number of sequences to return')
    parser.add_argument('--beam_width', type=int, default=5, 
                       help='Beam search width')
    parser.add_argument('--use_hybrid', action='store_true', 
                       help='Use hybrid GNN + routine scoring')
    parser.add_argument('--routine', type=str, default=None, 
                       help='Routine context (e.g., morning, evening)')
    parser.add_argument('--alpha', type=float, default=0.7, 
                       help='Weight for GNN score in hybrid mode')
    parser.add_argument('--model_path', type=str, default='gnn_model/gnn_model.pt',
                       help='Path to trained model')
    parser.add_argument('--mappings_path', type=str, default='gnn_model/action_index.json',
                       help='Path to action mappings')
    parser.add_argument('--routine_weights', type=str, default=None,
                       help='Path to routine weights JSON')
    
    args = parser.parse_args()
    
    # query ={
    #     'query_text': "Just dress in night weekend",
    #     'timestamp': "2011-11-04T21:43:01.022982",
    #     'location': "Bedroom",
    #     'sensors': ["closet", "dresser"]
    # }



    # Initialize predictor
    print("Loading model...")
    predictor = SequencePredictor(
        model_path=args.model_path,
        mappings_path=args.mappings_path,
        routine_weights_path="./knowledge_graph.json"
    )
    
    with open('../datasetEvaluateGraph/evaluation_dataset.json', 'r') as f:
        eval_data = json.load(f)

    for query in eval_data:
        print(f"\nQuery: '{query['query_text']}'")
        sequences, routine_context = predictor.predict_sequences(
            query=query,
            depth=args.depth,
            top_k=5,
            use_hybrid=False,
            routine_context=args.routine,
            beam_width=5,
            alpha=args.alpha
        )
        predictions = []
        if not sequences:
            print("No sequences could be generated.")
        else:
            for i, (seq, score) in enumerate(sequences, 1):
                predictions.append(QueryResult(
                    path=seq,
                    score=score,
                    routines=[routine_context] if routine_context else [],
                    explanation="Predicted by GNN",
                    context=routine_context
                ))
        query["predictions"] = predictions
    results = evaluate_ToG_retriever(eval_data, top_k=5, max_depth=3)
    print("\nEvaluation Results:")
    for metric, stats in results.items():
        print(f"{metric}: Mean = {stats['mean']:.4f}, Std = {stats['std']:.4f}")

if __name__ == '__main__':
    main()