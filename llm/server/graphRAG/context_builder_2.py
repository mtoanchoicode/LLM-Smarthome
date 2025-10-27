import json
import networkx as nx
from datetime import datetime, timedelta
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional
import pickle
import matplotlib.pyplot as plt

import json
import pickle
import networkx as nx
from collections import defaultdict, Counter
from datetime import datetime
from typing import Dict, List, Set, Tuple, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import re

class ActivityGraphBuilder:
    def __init__(self, embedding_model: str = 'all-MiniLM-L6-v2'):
        self.graph = nx.DiGraph()
        self.routine_sequences = defaultdict(list)  # routine_id -> list of activities
        self.activity_contexts = defaultdict(dict)  # activity -> context info
        self.time_patterns = defaultdict(list)  # activity -> list of timestamps
        self.location_mapping = defaultdict(set)  # location -> set of activities
        self.activity_embeddings = {}  # activity -> embedding vector
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Routine type mappings for cross-routine reasoning
        self.routine_types = {
            'morning': ['morning_routine', 'weekday_morning', 'weekend_morning'],
            'noon': ['noon_routine', 'lunch_routine'],
            'afternoon': ['afternoon_routine', 'work_routine'],
            'evening': ['evening_routine', 'dinner_routine'],
            'night': ['night_routine', 'bedtime_routine']
        }
        
    def load_sensor_data(self, json_file_path: str):
        """Load sensor data from JSON file"""
        with open(json_file_path, 'r') as f:
            return json.load(f)
    
    def extract_time_context(self, timestamp: str) -> Dict[str, str]:
        """Extract time context from timestamp"""
        dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        hour = dt.hour
        
        if 5 <= hour < 12:
            time_period = "morning"
        elif 12 <= hour < 17:
            time_period = "afternoon"
        elif 17 <= hour < 22:
            time_period = "evening"
        else:
            time_period = "night"
            
        return {
            'hour': hour,
            'time_period': time_period,
            'day_of_week': dt.strftime('%A').lower(),
            'is_weekend': dt.weekday() >= 5
        }
    
    def normalize_activity_name(self, activity: str) -> str:
        """Normalize activity names for consistent node identification"""
        # Convert to lowercase and remove extra whitespace
        normalized = re.sub(r'\s+', ' ', activity.lower().strip())
        
        # Handle common variations
        replacements = {
            'making coffee': 'coffee preparation',
            'brewing coffee': 'coffee preparation',
            'prepare coffee': 'coffee preparation',
            'cook breakfast': 'breakfast preparation',
            'making breakfast': 'breakfast preparation',
            'prepare breakfast': 'breakfast preparation',
            'watch tv': 'watching tv',
            'watching television': 'watching tv',
            'take shower': 'showering',
            'taking shower': 'showering',
            'brush teeth': 'brushing teeth',
            'brushing tooth': 'brushing teeth'
        }
        
        return replacements.get(normalized, normalized)
    
    def generate_activity_embedding(self, activity: str) -> np.ndarray:
        """Generate embedding for an activity"""
        if activity not in self.activity_embeddings:
            # Create a more descriptive text for embedding
            embedding_text = f"activity: {activity}"
            self.activity_embeddings[activity] = self.embedding_model.encode(embedding_text)
        return self.activity_embeddings[activity]
    
    def build_routine_sequences(self, sensor_data: List[Dict]):
        """Build sequences of activities for each routine, supporting parallel paths"""
        # Group by sequence_id and sort by timestamp
        sequences = defaultdict(list)
        
        for entry in sensor_data:
            # Skip sensors data as requested
            entry_copy = {k: v for k, v in entry.items() if k != 'sensors'}
            sequences[entry_copy['sequence_id']].append(entry_copy)
        
        # Sort each sequence by timestamp and detect parallel routines
        for seq_id in sequences:
            sequences[seq_id].sort(key=lambda x: x['timestamp'])
            
            # Detect parallel activities (activities happening within short time windows)
            parallel_groups = self._detect_parallel_activities(sequences[seq_id])
            self.routine_sequences[seq_id] = {
                'sequence': sequences[seq_id],
                'parallel_groups': parallel_groups
            }
    
    def _detect_parallel_activities(self, sequence: List[Dict], time_threshold: int = 5) -> List[List[int]]:
        """Detect activities that happen in parallel (within time_threshold minutes)"""
        parallel_groups = []
        
        for i in range(len(sequence)):
            current_time = datetime.fromisoformat(sequence[i]['timestamp'].replace('Z', '+00:00'))
            group = [i]
            
            # Look for activities within time threshold
            for j in range(i + 1, len(sequence)):
                next_time = datetime.fromisoformat(sequence[j]['timestamp'].replace('Z', '+00:00'))
                time_diff = (next_time - current_time).total_seconds() / 60
                
                if time_diff <= time_threshold:
                    group.append(j)
                else:
                    break
            
            if len(group) > 1:
                parallel_groups.append(group)
        
        return parallel_groups
    
    def add_activity_node(self, activity: str, context: Dict):
        """Add activity node to graph with context, supporting cross-routine reasoning"""
        normalized_activity = self.normalize_activity_name(activity)
        
        # Generate embedding for the activity
        embedding = self.generate_activity_embedding(normalized_activity)
        print("Graph nodes", self.graph.nodes)
        if not self.graph.has_node(normalized_activity):
            context['embedding'] = embedding
            context['original_names'] = {activity}
            self.graph.add_node(normalized_activity, **context)
        else:
            # Update context with new information (cross-routine reasoning)
            node_data = self.graph.nodes[normalized_activity]
            print(node_data)
            node_data['original_names'].add(activity)
            
            for key, value in context.items():
                if key == 'embedding':
                    continue  # Keep original embedding
                elif key in node_data:
                    if isinstance(node_data[key], set):
                        if isinstance(value, set):
                            node_data[key].update(value)
                        else:
                            node_data[key].add(value)
                    elif isinstance(node_data[key], list):
                        if isinstance(value, list):
                            node_data[key].extend(value)
                        elif value not in node_data[key]:
                            node_data[key].append(value)
                    elif key == 'frequency':
                        node_data[key] += value
                    else:
                        if isinstance(value, (set, list)):
                            node_data[key] = value
                        else:
                            node_data[key] = {node_data[key], value} if node_data[key] != value else node_data[key]
                else:
                    node_data[key] = value
    
    def add_activity_edge(self, from_activity: str, to_activity: str, edge_context: Dict):
        """Add edge between activities with context and probability weights"""
        from_normalized = self.normalize_activity_name(from_activity)
        to_normalized = self.normalize_activity_name(to_activity)
        
        edge_key = (from_normalized, to_normalized)
        
        if self.graph.has_edge(from_normalized, to_normalized):
            # Update edge weight and context
            edge_data = self.graph.edges[from_normalized, to_normalized]
            edge_data['weight'] = edge_data.get('weight', 0) + 1
            edge_data['frequency'] = edge_data['weight']
            
            # Update context
            for key, value in edge_context.items():
                if key in edge_data:
                    if isinstance(edge_data[key], set):
                        if isinstance(value, set):
                            edge_data[key].update(value)
                        else:
                            edge_data[key].add(value)
                    elif isinstance(edge_data[key], list):
                        if isinstance(value, list):
                            edge_data[key].extend(value)
                        elif value not in edge_data[key]:
                            edge_data[key].append(value)
                else:
                    edge_data[key] = value
        else:
            edge_context['weight'] = 1
            edge_context['frequency'] = 1
            edge_context['probability'] = 0.0  # Will be calculated later
            self.graph.add_edge(from_normalized, to_normalized, **edge_context)
    
    def add_routine_context_edges(self, routine_type: str, activities: List[str]):
        """Add edges from routine context to activities for cross-routine reasoning"""
        routine_node = f"routine_{routine_type}"
        
        # Add routine node if it doesn't exist
        if not self.graph.has_node(routine_node):
            self.graph.add_node(routine_node, 
                              node_type='routine',
                              routine_type=routine_type,
                              embedding=self.generate_activity_embedding(routine_type))
        
        # Add edges from routine to all its activities
        for activity in activities:
            normalized_activity = self.normalize_activity_name(activity)
            if self.graph.has_node(normalized_activity):
                edge_context = {
                    'edge_type': 'routine_contains',
                    'weight': 1,
                    'frequency': 1
                }
                self.graph.add_edge(routine_node, normalized_activity, **edge_context)
    
    def build_knowledge_graph(self, sensor_data: List[Dict]):
        """Build the complete knowledge graph from sensor data"""
        self.build_routine_sequences(sensor_data)
        # Process each routine sequence
        for routine_id, routine_data in self.routine_sequences.items():
            sequence = routine_data['sequence']
            parallel_groups = routine_data['parallel_groups']
            routine_type = self._extract_routine_type(routine_id)
            
            # Collect all activities for routine context
            routine_activities = [entry['action'] for entry in sequence]
            
            for i, entry in enumerate(sequence):
                activity = entry['action']
                timestamp = entry['timestamp']
                location = entry['location']
                duration = entry.get('duration', '')
                
                # Extract time context
                time_context = self.extract_time_context(timestamp)
                
                # Build node context
                node_context = {
                    'locations': {location},
                    'time_periods': {time_context['time_period']},
                    'hours': {time_context['hour']},
                    'routines': {routine_type},
                    'durations': {duration} if duration else set(),
                    'frequency': 1,
                    'is_weekend': time_context['is_weekend'],
                    'day_of_week': {time_context['day_of_week']}
                }
                print(node_context, activity)
                
                # Add activity node
                self.add_activity_node(activity, node_context)
                
                # Store time patterns
                self.time_patterns[activity].append(timestamp)
                self.location_mapping[location].add(activity)
                
                # Add sequential edges
                if i < len(sequence) - 1:
                    next_activity = sequence[i + 1]['action']
                    next_timestamp = sequence[i + 1]['timestamp']
                    
                    # Calculate time gap
                    curr_time = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                    next_time = datetime.fromisoformat(next_timestamp.replace('Z', '+00:00'))
                    time_gap = (next_time - curr_time).total_seconds() / 60  # minutes
                    
                    edge_context = {
                        'edge_type': 'sequential',
                        'routine_types': {routine_type},
                        'time_gaps': {time_gap},
                        'time_periods': {time_context['time_period']},
                        'sequence_positions': {i}
                    }
                    
                    self.add_activity_edge(activity, next_activity, edge_context)
                
                # Add parallel edges for activities in parallel groups
                for group in parallel_groups:
                    if i in group:
                        for j in group:
                            if i != j:
                                parallel_activity = sequence[j]['action']
                                edge_context = {
                                    'edge_type': 'parallel',
                                    'routine_types': {routine_type},
                                    'time_periods': {time_context['time_period']},
                                    'parallel_group': group
                                }
                                self.add_activity_edge(activity, parallel_activity, edge_context)
            
            # Add routine context edges
            self.add_routine_context_edges(routine_type, routine_activities)
    
    def _extract_routine_type(self, sequence_id: str) -> str:
        """Extract routine type from sequence ID with better pattern matching"""
        sequence_lower = sequence_id.lower()
        
        # Check for specific patterns
        if any(pattern in sequence_lower for pattern in ['morning', 'am']):
            if 'weekend' in sequence_lower or 'saturday' in sequence_lower or 'sunday' in sequence_lower:
                return 'weekend_morning'
            else:
                return 'weekday_morning'
        elif any(pattern in sequence_lower for pattern in ['noon', 'lunch', 'midday']):
            return 'noon_routine'
        elif any(pattern in sequence_lower for pattern in ['afternoon', 'pm']):
            if 'work' in sequence_lower:
                return 'work_routine'
            else:
                return 'afternoon_routine'
        elif any(pattern in sequence_lower for pattern in ['evening', 'dinner']):
            return 'evening_routine'
        elif any(pattern in sequence_lower for pattern in ['night', 'bedtime', 'sleep']):
            return 'night_routine'
        elif 'work' in sequence_lower:
            return 'work_routine'
        else:
            return 'general_routine'
    
    def calculate_activity_probabilities(self):
        """Calculate transition probabilities for each activity with priority weighting"""
        for node in self.graph.nodes():
            successors = list(self.graph.successors(node))
            if successors:
                # Calculate base probabilities from frequency
                total_weight = sum(self.graph.edges[node, succ]['weight'] 
                                 for succ in successors)
                
                # Calculate probabilities and add priority scoring
                for succ in successors:
                    edge_data = self.graph.edges[node, succ]
                    base_probability = edge_data['weight'] / total_weight
                    
                    # Add priority based on edge type and context
                    priority_bonus = 0.0
                    if edge_data.get('edge_type') == 'sequential':
                        priority_bonus = 0.1  # Sequential activities get higher priority
                    elif edge_data.get('edge_type') == 'routine_contains':
                        priority_bonus = 0.05  # Routine context gets medium priority
                    
                    # Adjust for time context consistency
                    if hasattr(edge_data, 'time_periods'):
                        priority_bonus += 0.05
                    
                    edge_data['probability'] = min(1.0, base_probability + priority_bonus)
                    edge_data['priority_score'] = base_probability + priority_bonus
    
    def add_temporal_patterns(self):
        """Add temporal pattern analysis to nodes"""
        for activity, timestamps in self.time_patterns.items():
            normalized_activity = self.normalize_activity_name(activity)
            if normalized_activity in self.graph.nodes:
                # Convert timestamps to hours
                hours = []
                weekdays = []
                
                for ts in timestamps:
                    dt = datetime.fromisoformat(ts.replace('Z', '+00:00'))
                    hours.append(dt.hour)
                    weekdays.append(dt.weekday())
                
                # Calculate patterns
                hour_counts = Counter(hours)
                weekday_counts = Counter(weekdays)
                
                common_hours = [hour for hour, count in hour_counts.most_common(3)]
                common_weekdays = [day for day, count in weekday_counts.most_common(3)]
                
                # Update node data
                node_data = self.graph.nodes[normalized_activity]
                node_data['common_hours'] = common_hours
                node_data['hour_distribution'] = dict(hour_counts)
                node_data['common_weekdays'] = common_weekdays
                node_data['weekday_distribution'] = dict(weekday_counts)
                
                # Calculate time-based patterns
                node_data['most_likely_hour'] = hour_counts.most_common(1)[0][0] if hour_counts else None
                node_data['most_likely_weekday'] = weekday_counts.most_common(1)[0][0] if weekday_counts else None
    
    def add_cross_routine_connections(self):
        """Add connections between same activities across different routines"""
        # Group activities by normalized name across routines
        activity_routines = defaultdict(set)
        
        for node in self.graph.nodes():
            node_data = self.graph.nodes[node]
            if node_data.get('node_type') != 'routine':
                routines = node_data.get('routines', set())
                for routine in routines:
                    activity_routines[node].add(routine)
        
        # Add cross-routine edges for activities that appear in multiple routines
        for activity, routines in activity_routines.items():
            if len(routines) > 1:
                # Add edges between routine nodes and the shared activity
                for routine in routines:
                    routine_node = f"routine_{routine}"
                    if self.graph.has_node(routine_node):
                        edge_context = {
                            'edge_type': 'cross_routine',
                            'weight': len(routines),  # Higher weight for more common activities
                            'shared_routines': routines
                        }
                        self.graph.add_edge(routine_node, activity, **edge_context)
    
    def calculate_next_step_predictions(self):
        """Calculate next-step prediction weights for enhanced ranking"""
        for node in self.graph.nodes():
            if self.graph.nodes[node].get('node_type') == 'routine':
                continue
                
            successors = list(self.graph.successors(node))
            if successors:
                # Calculate prediction scores based on multiple factors
                prediction_scores = {}
                
                for succ in successors:
                    edge_data = self.graph.edges[node, succ]
                    
                    # Base score from probability
                    base_score = edge_data.get('probability', 0.0)
                    
                    # Temporal consistency bonus
                    temporal_bonus = 0.0
                    if edge_data.get('edge_type') == 'sequential':
                        # Activities that consistently follow in time get bonus
                        time_gaps = list(edge_data.get('time_gaps', []))
                        if time_gaps:
                            avg_gap = np.mean(time_gaps)
                            if avg_gap < 30:  # Activities within 30 minutes get bonus
                                temporal_bonus = 0.15
                    
                    # Routine context bonus
                    routine_bonus = 0.0
                    if len(edge_data.get('routine_types', set())) > 1:
                        routine_bonus = 0.1  # Cross-routine activities get bonus
                    
                    prediction_scores[succ] = base_score + temporal_bonus + routine_bonus
                
                # Normalize prediction scores
                max_score = max(prediction_scores.values()) if prediction_scores else 1.0
                for succ, score in prediction_scores.items():
                    self.graph.edges[node, succ]['prediction_score'] = score / max_score
    
    def save_graph(self, filepath: str):
        """Save the built knowledge graph with embeddings"""
        graph_data = {
            'graph': self.graph,
            'routine_sequences': dict(self.routine_sequences),
            'time_patterns': dict(self.time_patterns),
            'location_mapping': dict(self.location_mapping),
            'activity_embeddings': self.activity_embeddings
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(graph_data, f)
        
        print(f"Knowledge graph saved to {filepath}")
        print(f"Graph contains {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")
        
        # Print statistics
        routine_nodes = [n for n in self.graph.nodes() if self.graph.nodes[n].get('node_type') == 'routine']
        activity_nodes = [n for n in self.graph.nodes() if self.graph.nodes[n].get('node_type') != 'routine']
        
        print(f"Activity nodes: {len(activity_nodes)}")
        print(f"Routine nodes: {len(routine_nodes)}")
        
        # Print edge type distribution
        edge_types = defaultdict(int)
        for _, _, edge_data in self.graph.edges(data=True):
            edge_type = edge_data.get('edge_type', 'unknown')
            edge_types[edge_type] += 1
        
        print("Edge type distribution:")
        for edge_type, count in edge_types.items():
            print(f"  {edge_type}: {count}")
    
    def build_from_json(self, json_file_path: str, output_path: str = "activity_knowledge_graph.pkl"):
        """Complete pipeline to build enhanced knowledge graph from JSON data"""
        print("Loading sensor data...")
        sensor_data = self.load_sensor_data(json_file_path)
        
        print("Building knowledge graph...")
        self.build_knowledge_graph(sensor_data)
        
        print("Adding cross-routine connections...")
        self.add_cross_routine_connections()
        
        print("Calculating probabilities...")
        self.calculate_activity_probabilities()
        
        print("Adding temporal patterns...")
        self.add_temporal_patterns()
        
        print("Calculating next-step predictions...")
        self.calculate_next_step_predictions()
        
        print("Saving graph...")
        self.save_graph(output_path)
        
        return self.graph
    
    def get_graph_summary(self) -> Dict:
        """Get a summary of the built graph"""
        return {
            'total_nodes': self.graph.number_of_nodes(),
            'total_edges': self.graph.number_of_edges(),
            'routine_types': list(set(
                self.graph.nodes[n].get('routine_type', 'unknown') 
                for n in self.graph.nodes() 
                if self.graph.nodes[n].get('node_type') == 'routine'
            )),
            'activity_count': len([
                n for n in self.graph.nodes() 
                if self.graph.nodes[n].get('node_type') != 'routine'
            ]),
            'avg_connections_per_activity': self.graph.number_of_edges() / max(1, self.graph.number_of_nodes())
        }

    # def visualize_graph(self, layout='spring', node_size=500, font_size=8):
    #     """Visualize the directed graph using matplotlib"""
    #     plt.figure(figsize=(12, 8))
        
    #     # Choose layout
    #     if layout == 'spring':
    #         pos = nx.spring_layout(self.graph)
    #     elif layout == 'circular':
    #         pos = nx.circular_layout(self.graph)
    #     elif layout == 'kam`**`shell`':
    #         pos = nx.shell_layout(self.graph)
    #     else:
    #         pos = nx.spring_layout(self.graph)
        
    #     # Draw nodes
    #     nx.draw_networkx_nodes(self.graph, pos, node_size=node_size, node_color='lightblue')
        
    #     # Draw edges
    #     nx.draw_networkx_edges(self.graph, pos, edge_color='gray', arrows=True)
        
    #     # Draw edge labels (showing weights)
    #     edge_labels = {(u, v): f"{d['weight']}" for u, v, d in self.graph.edges(data=True)}
    #     nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels, font_size=font_size)
        
    #     # Draw node envlabels
    #     nx.draw_networkx_labels(self.graph, pos, font_size=font_size)
        
    #     plt.title("Activity Knowledge Graph")
    #     plt.axis('off')
    #     plt.show()

# Example usage
if __name__ == "__main__":
    # Create sample data file (you would replace this with your actual JSON file)
    # sample_data = [
    #     {
    #         "timestamp": "2024-07-23T07:15:00Z",
    #         "location": "kitchen",
    #         "action": "prepare_breakfast",
    #         "duration": "25_minutes",
    #         "sensors": ["coffee_maker", "toaster", "eggs", "milk"],
    #         "sequence_id": "morning_routine_001"
    #     },
    #     {
    #         "timestamp": "2024-07-23T07:20:00Z",
    #         "location": "kitchen",
    #         "action": "use_coffee_maker",
    #         "duration": "5_minutes",
    #         "sensors": ["coffee_maker"],
    #         "sequence_id": "morning_routine_001"
    #     },
    #     {
    #         "timestamp": "2024-07-23T07:25:00Z",
    #         "location": "kitchen",
    #         "action": "use_toaster",
    #         "duration": "3_minutes",
    #         "sensors": ["toaster"],
    #         "sequence_id": "morning_routine_001"
    #     },
    #     {
    #         "timestamp": "2024-07-23T07:35:00Z",
    #         "location": "living_room",
    #         "action": "watching_tv",
    #         "duration": "30_minutes",
    #         "sensors": ["tv", "remote"],
    #         "sequence_id": "morning_routine_001"
    #     }
    # ]

    sample_data = [
        # -------- Morning Routine 001 (Weekday Standard) --------
        {
            "timestamp": "2024-07-23T07:00:00Z",
            "location": "bedroom",
            "action": "wake_up",
            "duration": "5_minutes",
            "sensors": ["alarm_clock"],
            "sequence_id": "morning_routine_001"
        },
        {
            "timestamp": "2024-07-23T07:05:00Z",
            "location": "bathroom",
            "action": "brush_teeth",
            "duration": "4_minutes",
            "sensors": ["toothbrush", "sink"],
            "sequence_id": "morning_routine_001"
        },
        # {
        #     "timestamp": "2024-07-23T07:10:00Z",
        #     "location": "bathroom",
        #     "action": "showering",
        #     "duration": "10_minutes",
        #     "sensors": ["showerhead"],
        #     "sequence_id": "morning_routine_001"
        # },
        # {
        #     "timestamp": "2024-07-23T07:15:00Z",
        #     "location": "kitchen",
        #     "action": "make_coffee",
        #     "duration": "6_minutes",
        #     "sensors": ["coffee_machine"],
        #     "sequence_id": "morning_routine_001"
        # },
        # {
        #     "timestamp": "2024-07-23T07:35:00Z",
        #     "location": "kitchen",
        #     "action": "breakfast",
        #     "duration": "15_minutes",
        #     "sensors": ["fridge", "microwave"],
        #     "sequence_id": "morning_routine_001"
        # },
        # {
        #     "timestamp": "2024-07-23T07:55:00Z",
        #     "location": "living_room",
        #     "action": "read_news",
        #     "duration": "10_minutes",
        #     "sensors": ["phone"],
        #     "sequence_id": "morning_routine_001"
        # },
        # {
        #     "timestamp": "2024-07-23T08:10:00Z",
        #     "location": "garage",
        #     "action": "commute",
        #     "duration": "30_minutes",
        #     "sensors": ["car"],
        #     "sequence_id": "morning_routine_001"
        # },

        # # -------- Morning Routine 002 (Weekend Relaxed) --------
        # {
        #     "timestamp": "2024-07-27T09:00:00Z",
        #     "location": "bedroom",
        #     "action": "wake_up",
        #     "duration": "10_minutes",
        #     "sensors": ["natural_light"],
        #     "sequence_id": "morning_routine_002"
        # },
        # {
        #     "timestamp": "2024-07-27T09:15:00Z",
        #     "location": "kitchen",
        #     "action": "make_tea",
        #     "duration": "5_minutes",
        #     "sensors": ["kettle"],
        #     "sequence_id": "morning_routine_002"
        # },
        # {
        #     "timestamp": "2024-07-27T09:25:00Z",
        #     "location": "kitchen",
        #     "action": "brunch",
        #     "duration": "25_minutes",
        #     "sensors": ["fridge", "oven"],
        #     "sequence_id": "morning_routine_002"
        # },
        # {
        #     "timestamp": "2024-07-27T09:55:00Z",
        #     "location": "living_room",
        #     "action": "watch_tv",
        #     "duration": "40_minutes",
        #     "sensors": ["tv"],
        #     "sequence_id": "morning_routine_002"
        # },
        # {
        #     "timestamp": "2024-07-27T10:40:00Z",
        #     "location": "garden",
        #     "action": "gardening",
        #     "duration": "30_minutes",
        #     "sensors": ["watering_can"],
        #     "sequence_id": "morning_routine_002"
        # },

        # # -------- Morning Routine 003 (Workout Morning) --------
        # {
        #     "timestamp": "2024-07-25T06:00:00Z",
        #     "location": "bedroom",
        #     "action": "wake_up",
        #     "duration": "5_minutes",
        #     "sensors": ["alarm_clock"],
        #     "sequence_id": "morning_routine_003"
        # },
        # {
        #     "timestamp": "2024-07-25T06:10:00Z",
        #     "location": "gym",
        #     "action": "workout",
        #     "duration": "45_minutes",
        #     "sensors": ["treadmill", "dumbbells"],
        #     "sequence_id": "morning_routine_003"
        # },
        # {
        #     "timestamp": "2024-07-25T07:00:00Z",
        #     "location": "bathroom",
        #     "action": "shower",
        #     "duration": "15_minutes",
        #     "sensors": ["showerhead"],
        #     "sequence_id": "morning_routine_003"
        # },
        # {
        #     "timestamp": "2024-07-25T07:20:00Z",
        #     "location": "kitchen",
        #     "action": "protein_shake",
        #     "duration": "10_minutes",
        #     "sensors": ["blender"],
        #     "sequence_id": "morning_routine_003"
        # },
        # {
        #     "timestamp": "2024-07-25T07:35:00Z",
        #     "location": "office",
        #     "action": "check_emails",
        #     "duration": "20_minutes",
        #     "sensors": ["laptop"],
        #     "sequence_id": "morning_routine_003"
        # },

        # # -------- Noon Routine 001 (Workday Lunch Break) --------
        # {
        #     "timestamp": "2024-07-23T12:00:00Z",
        #     "location": "cafeteria",
        #     "action": "lunch",
        #     "duration": "30_minutes",
        #     "sensors": ["tray"],
        #     "sequence_id": "noon_routine_001"
        # },
        # {
        #     "timestamp": "2024-07-23T12:40:00Z",
        #     "location": "park",
        #     "action": "walk",
        #     "duration": "15_minutes",
        #     "sensors": ["smartwatch"],
        #     "sequence_id": "noon_routine_001"
        # },
        # {
        #     "timestamp": "2024-07-23T13:00:00Z",
        #     "location": "office",
        #     "action": "meeting",
        #     "duration": "60_minutes",
        #     "sensors": ["calendar"],
        #     "sequence_id": "noon_routine_001"
        # },

        # # -------- Noon Routine 002 (Weekend Noon) --------
        # {
        #     "timestamp": "2024-07-27T12:30:00Z",
        #     "location": "kitchen",
        #     "action": "cook_lunch",
        #     "duration": "40_minutes",
        #     "sensors": ["stove"],
        #     "sequence_id": "noon_routine_002"
        # },
        # {
        #     "timestamp": "2024-07-27T13:15:00Z",
        #     "location": "dining_room",
        #     "action": "lunch_with_family",
        #     "duration": "60_minutes",
        #     "sensors": ["table"],
        #     "sequence_id": "noon_routine_002"
        # },
        # {
        #     "timestamp": "2024-07-27T14:30:00Z",
        #     "location": "living_room",
        #     "action": "nap",
        #     "duration": "45_minutes",
        #     "sensors": ["sofa"],
        #     "sequence_id": "noon_routine_002"
        # },

        # # -------- Evening Routine 001 (Relax Mode) --------
        # {
        #     "timestamp": "2024-07-23T19:00:00Z",
        #     "location": "kitchen",
        #     "action": "dinner",
        #     "duration": "30_minutes",
        #     "sensors": ["fridge"],
        #     "sequence_id": "evening_routine_001"
        # },
        # {
        #     "timestamp": "2024-07-23T19:45:00Z",
        #     "location": "living_room",
        #     "action": "watch_movie",
        #     "duration": "120_minutes",
        #     "sensors": ["tv"],
        #     "sequence_id": "evening_routine_001"
        # },
        # {
        #     "timestamp": "2024-07-23T22:00:00Z",
        #     "location": "bedroom",
        #     "action": "sleep",
        #     "duration": "8_hours",
        #     "sensors": ["bed"],
        #     "sequence_id": "evening_routine_001"
        # },

        # # -------- Evening Routine 002 (Productive Mode) --------
        # {
        #     "timestamp": "2024-07-24T19:00:00Z",
        #     "location": "kitchen",
        #     "action": "dinner",
        #     "duration": "25_minutes",
        #     "sensors": ["microwave"],
        #     "sequence_id": "evening_routine_002"
        # },
        # {
        #     "timestamp": "2024-07-24T19:40:00Z",
        #     "location": "office",
        #     "action": "side_project",
        #     "duration": "90_minutes",
        #     "sensors": ["laptop"],
        #     "sequence_id": "evening_routine_002"
        # },
        # {
        #     "timestamp": "2024-07-24T21:20:00Z",
        #     "location": "office",
        #     "action": "online_course",
        #     "duration": "60_minutes",
        #     "sensors": ["pc"],
        #     "sequence_id": "evening_routine_002"
        # },
        # {
        #     "timestamp": "2024-07-24T22:40:00Z",
        #     "location": "bedroom",
        #     "action": "sleep",
        #     "duration": "7_hours",
        #     "sensors": ["bed"],
        #     "sequence_id": "evening_routine_002"
        # },
    ]


    # Save sample data
    with open('sample_sensor_data.json', 'w') as f:
        json.dump(sample_data, f)
    
    # Build the knowledge graph
    builder = ActivityGraphBuilder()
    graph = builder.build_from_json('sample_sensor_data.json')
    builder.get_graph_summary()
    # builder.visualize_graph(layout='spring')