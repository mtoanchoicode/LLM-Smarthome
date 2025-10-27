import pickle
import networkx as nx
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict
import json

class ActivityGraphRetriever:
    def __init__(self, graph_file_path: str):
        """Initialize retriever with pre-built knowledge graph"""
        self.load_graph(graph_file_path)
        
    def load_graph(self, graph_file_path: str):
        """Load the knowledge graph from file"""
        try:
            with open(graph_file_path, 'rb') as f:
                graph_data = pickle.load(f)
                self.graph = graph_data['graph']
                self.routine_sequences = graph_data['routine_sequences']
                self.time_patterns = graph_data['time_patterns']
                self.location_mapping = graph_data['location_mapping']
            print(f"Successfully loaded graph with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")
        except FileNotFoundError:
            print(f"Graph file {graph_file_path} not found. Please build the graph first.")
            self.graph = nx.DiGraph()
            self.routine_sequences = {}
            self.time_patterns = {}
            self.location_mapping = {}
    
    def find_activity_node(self, query: str, location: Optional[str] = None, 
                          time_context: Optional[Dict] = None) -> Optional[str]:
        """Find the most relevant activity node based on query"""
        query_lower = query.lower()
        
        # Direct matches first
        # print(self.graph.nodes())
        for node in self.graph.nodes():
            if node.lower() in query_lower or query_lower in node.lower():
                # Check location constraint if provided
                if location:
                    node_data = self.graph.nodes[node]
                    if location not in node_data.get('locations', set()):
                        continue
                
                # Check time constraint if provided
                if time_context and 'time_period' in time_context:
                    node_data = self.graph.nodes[node]
                    if time_context['time_period'] not in node_data.get('time_periods', set()):
                        continue
                
                return node
        
        # Sensor-based matching
        sensors_in_query = self._extract_sensors_from_query(query)
        if sensors_in_query:
            for node in self.graph.nodes():
                node_data = self.graph.nodes[node]
                node_sensors = node_data.get('sensors', set())
                if any(sensor in node_sensors for sensor in sensors_in_query):
                    return node
        
        # Location-based matching
        if location and location in self.location_mapping:
            possible_activities = self.location_mapping[location]
            for activity in possible_activities:
                if any(word in activity.lower() for word in query_lower.split()):
                    return activity
        
        return None
    
    def _extract_sensors_from_query(self, query: str) -> List[str]:
        """Extract sensor names from query"""
        common_sensors = [
            'coffee_maker', 'toaster', 'tv', 'laptop', 'microwave', 
            'rice_cooker', 'dishwasher', 'washing_machine', 'vacuum',
            'desk_lamp', 'ceiling_light', 'air_conditioner'
        ]
        
        found_sensors = []
        query_lower = query.lower()
        for sensor in common_sensors:
            if sensor.replace('_', ' ') in query_lower or sensor in query_lower:
                found_sensors.append(sensor)
        
        return found_sensors
    
    def extract_time_context(self, query: str, current_time: Optional[str] = None) -> Dict:
        """Extract time context from query or current time"""
        time_context = {}
        
        if current_time:
            dt = datetime.fromisoformat(current_time.replace('Z', '+00:00'))
        else:
            dt = datetime.now()
        
        hour = dt.hour
        
        # Check for explicit time mentions in query
        query_lower = query.lower()
        if 'morning' in query_lower:
            time_context['time_period'] = 'morning'
        elif 'afternoon' in query_lower:
            time_context['time_period'] = 'afternoon'
        elif 'evening' in query_lower:
            time_context['time_period'] = 'evening'
        elif 'night' in query_lower:
            time_context['time_period'] = 'night'
        else:
            # Infer from current time
            if 5 <= hour < 12:
                time_context['time_period'] = 'morning'
            elif 12 <= hour < 17:
                time_context['time_period'] = 'afternoon'
            elif 17 <= hour < 22:
                time_context['time_period'] = 'evening'
            else:
                time_context['time_period'] = 'night'
        
        time_context['hour'] = hour
        return time_context
    
    def get_next_activities(self, start_activity: str, depth: int = 1, 
                           time_context: Optional[Dict] = None,
                           routine_filter: Optional[str] = None) -> List[Dict]:
        """Get next activities with specified depth traversal"""
        if start_activity not in self.graph.nodes:
            return []
        
        result_paths = []
        visited = set()
        
        def dfs_traverse(current_node: str, path: List[str], current_depth: int):
            if current_depth >= depth:
                return
            
            successors = list(self.graph.successors(current_node))
            
            # Filter successors based on context
            filtered_successors = self._filter_successors(
                current_node, successors, time_context, routine_filter
            )
            
            for next_node in filtered_successors:
                new_path = path + [next_node]
                edge_data = self.graph.edges[current_node, next_node]
                
                path_info = {
                    'path': new_path,
                    'activity': next_node,
                    'depth': current_depth + 1,
                    'probability': edge_data.get('probability', 0),
                    'frequency': edge_data.get('frequency', 0),
                    'routine_types': list(edge_data.get('routine_types', set())),
                    'time_gap': list(edge_data.get('time_gaps', set())),
                    'activity_details': self._get_activity_details(next_node)
                }
                
                result_paths.append(path_info)
                
                # Continue traversal if not at max depth
                if current_depth + 1 < depth:
                    dfs_traverse(next_node, new_path, current_depth + 1)
        
        # Start DFS traversal
        dfs_traverse(start_activity, [start_activity], 0)
        
        # Sort by probability and frequency
        result_paths.sort(key=lambda x: (x['probability'], x['frequency']), reverse=True)
        
        return result_paths
    
    def _filter_successors(self, current_node: str, successors: List[str],
                          time_context: Optional[Dict], routine_filter: Optional[str]) -> List[str]:
        """Filter successor nodes based on context"""
        filtered = []
        
        for successor in successors:
            edge_data = self.graph.edges[current_node, successor]
            successor_data = self.graph.nodes[successor]
            
            # Time period filtering
            if time_context and 'time_period' in time_context:
                edge_time_periods = edge_data.get('time_periods', set())
                node_time_periods = successor_data.get('time_periods', set())
                
                if (time_context['time_period'] not in edge_time_periods and 
                    time_context['time_period'] not in node_time_periods):
                    continue
            
            # Routine type filtering
            if routine_filter:
                edge_routines = edge_data.get('routine_types', set())
                node_routines = successor_data.get('routines', set())
                
                if (routine_filter not in edge_routines and 
                    routine_filter not in node_routines):
                    continue
            
            filtered.append(successor)
        
        return filtered
    
    def _get_activity_details(self, activity: str) -> Dict:
        """Get detailed information about an activity"""
        if activity not in self.graph.nodes:
            return {}
        
        node_data = self.graph.nodes[activity]
        return {
            'locations': list(node_data.get('locations', set())),
            'sensors': list(node_data.get('sensors', set())),
            'common_hours': node_data.get('common_hours', []),
            'routines': list(node_data.get('routines', set())),
            'durations': list(node_data.get('durations', set()))
        }
    
    def get_routine_context(self, start_activity: str, depth: int = 2,
                           current_time: Optional[str] = None,
                           location: Optional[str] = None) -> Dict:
        """Get comprehensive routine context for smart home assistance"""
        
        # Extract time context
        time_context = current_time if current_time else {}
        print(f"Time context for routine: {time_context}")
        # Determine routine type based on time and context
        routine_type = self._infer_routine_type(time_context, location)
        print(f"Inferred routine type: {routine_type}")
        # Get next activities
        next_activities = self.get_next_activities(
            start_activity, depth, time_context, routine_type
        )
        
        # Group by routine types
        routine_suggestions = defaultdict(list)
        for activity_info in next_activities:
            for routine in activity_info['routine_types']:
                routine_suggestions[routine].append(activity_info)
        
        # Generate context summary
        context = {
            'current_activity': start_activity,
            'current_context': {
                'time_period': time_context.get('time_period', 'unknown'),
                'hour': time_context.get('hour', 0),
                'location': location,
                'inferred_routine': routine_type
            },
            'next_activities': next_activities[:10],  # Top 10 most likely
            'routine_based_suggestions': dict(routine_suggestions),
            'activity_details': self._get_activity_details(start_activity)
        }
        
        return context
    
    def _infer_routine_type(self, time_context: Dict, location: Optional[str]) -> str:
        """Infer the most likely routine type"""
        time_period = time_context.get('time_period', '')
        hour = time_context.get('hour', 12)
        
        if time_period == 'morning' or 6 <= hour <= 10:
            return 'morning_routine'
        elif time_period == 'evening' or 17 <= hour <= 21:
            return 'evening_routine'
        elif time_period == 'night' or hour >= 22 or hour <= 5:
            return 'night_routine'
        elif location in ['office', 'study', 'desk'] or 'work' in location if location else False:
            return 'work_routine'
        else:
            return 'general_routine'
    
    def query_activity_sequence(self, query: str, depth: int = 2,
                               current_time: Optional[str] = None) -> Dict:
        """Main query interface for the GraphRAG system"""
        
        # Extract location from query
        location = self._extract_location_from_query(query)
        print(f"Extracted location: {location}")
        
        # Extract time context
        time_context = self.extract_time_context(query, current_time)
        print(f"Extracted time context: {time_context}")
        # Find starting activity node
        start_activity = self.find_activity_node(query, location, time_context)
        
        if not start_activity:
            return {
                'error': 'Could not identify starting activity from query',
                'query': query,
                'suggestions': list(self.graph.nodes())[:10]
            }
        
        # Get routine context
        context = self.get_routine_context(start_activity, depth, time_context, location)
        
        # Add query information
        context['original_query'] = query
        context['matched_activity'] = start_activity
        
        return context
    
    def _extract_location_from_query(self, query: str) -> Optional[str]:
        """Extract location information from query"""
        common_locations = ['kitchen', 'bedroom', 'living_room', 'bathroom', 
                           'office', 'study', 'garage', 'dining_room']
        
        query_lower = query.lower()
        for location in common_locations:
            if location.replace('_', ' ') in query_lower or location in query_lower:
                return location
        
        return None
    
    def print_context_summary(self, context: Dict):
        """Print a formatted summary of the retrieved context"""
        print(f"\n=== Activity Context Retrieval ===")
        print(f"Query: {context.get('original_query', 'N/A')}")
        print(f"Matched Activity: {context.get('matched_activity', 'N/A')}")
        print(f"Current Context: {context['current_context']}")
        
        print(f"\n=== Next Most Likely Activities (Top 5) ===")
        for i, activity in enumerate(context['next_activities'][:5], 1):
            print(f"{i}. {activity['activity']} (Depth: {activity['depth']}, "
                  f"Probability: {activity['probability']:.3f})")
            print(f"   Path: {' -> '.join(activity['path'])}")
        
        print(f"\n=== Routine-Based Suggestions ===")
        for routine_type, activities in context['routine_based_suggestions'].items():
            print(f"{routine_type}: {len(activities)} suggestions")
            for activity in activities[:3]:  # Top 3 per routine
                print(f"  - {activity['activity']} ({activity['probability']:.3f})")

# Example usage
if __name__ == "__main__":
    # Initialize retriever (make sure the graph file exists)
    retriever = ActivityGraphRetriever("activity_knowledge_graph.pkl")
    
    # Example queries
    queries = [
        # "I use my favorite coffee maker at 8AM",
        "I eat_dinner at night in my dining room",
        # "Working on laptop in the evening",
        # "Watching TV after dinner"
    ]
    
    for query in queries:
        print(f"\n{'='*50}")
        context = retriever.query_activity_sequence(query, depth=2)
        if 'error' not in context:
            retriever.print_context_summary(context)
        else:
            print(f"Error: {context['error']}")
            print(f"Available activities: {context['suggestions']}")