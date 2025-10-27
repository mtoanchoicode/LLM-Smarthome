import json
import re
import pickle
import networkx as nx
from datetime import datetime
from typing import Dict, List, Tuple, Any
import spacy
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

class GraphRAGBuilder:
    def __init__(self, openai_api_key: str = None):
        """Initialize the GraphRAG Builder with NLP model and OpenAI client."""
        self.openai_client = OpenAI(api_key=openai_api_key or os.getenv("OPENAI_API_KEY"))
        
        # Try to load spacy model, fallback if not available
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Warning: spaCy en_core_web_sm model not found. Using basic entity extraction.")
            self.nlp = None
        
        self.graph = nx.MultiDiGraph()
        self.routine_data = {}
        
        # Define entity types we're interested in
        self.entity_types = {
            'PERSON': 'person',
            'TIME': 'time', 
            'LOCATION': 'location',
            'OBJECT': 'object',
            'ACTION': 'action',
            'ROUTINE': 'routine'
        }
        
        # Define common locations and objects for smart home
        self.locations = {
            'kitchen', 'living room', 'bedroom', 'bathroom', 'dining room', 
            'office', 'garage', 'balcony', 'hallway'
        }
        
        self.objects = {
            'coffee maker', 'toaster', 'tv', 'television', 'chair', 'sofa', 
            'bed', 'shower', 'bathtub', 'stove', 'oven', 'microwave', 
            'refrigerator', 'dishwasher', 'washing machine', 'dryer',
            'reading glasses', 'medication', 'pills', 'newspaper', 'book'
        }

    def extract_entities_with_llm(self, text: str, routine_name: str) -> Dict[str, List[str]]:
        """Extract entities using LLM with specific prompting."""
        prompt = f"""
        Extract entities from this routine description. Focus on:
        - Person names (PERSON)
        - Time expressions (TIME): like "7:15 AM", "30 minutes", "morning"
        - Locations (LOCATION): rooms or places in house
        - Objects (OBJECT): appliances, furniture, items used
        - Actions (ACTION): specific activities or verbs (e.g., "prepare breakfast", "watch morning news", "take medication")
        - Routine activities (ROUTINE): named routines like "{routine_name}"

        Text: {text}
        Routine: {routine_name}

        For actions, capture specific phrases like "prepare breakfast" or "watch morning news" rather than generic verbs like "prepare" or "watch".
        Return as JSON with keys: PERSON, TIME, LOCATION, OBJECT, ACTION, ROUTINE
        """
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are an expert at extracting structured entities from text. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=400,
                temperature=0.1
            )
            
            result = json.loads(response.choices[0].message.content.strip())
            return result
            
        except Exception as e:
            print(f"Error in LLM entity extraction: {e}")
            return self._fallback_entity_extraction(text, routine_name)

    def _fallback_entity_extraction(self, text: str, routine_name: str) -> Dict[str, List[str]]:
        """Fallback entity extraction using regex and keyword matching."""
        entities = {
            'PERSON': [],
            'TIME': [],
            'LOCATION': [],
            'OBJECT': [],
            'ACTION': [],
            'ROUTINE': []
        }
        
        # Time patterns
        time_patterns = [
            r'\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)',
            r'\d{1,2}\s*(?:minutes|hours|mins)',
            r'(?:morning|afternoon|evening|night)',
        ]
        
        for pattern in time_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            entities['TIME'].extend(matches)
        
        # Extract person names
        person_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
        potential_persons = re.findall(person_pattern, text)
        entities['PERSON'] = [p for p in potential_persons if len(p.split()) <= 2]
        
        # Extract locations and objects
        text_lower = text.lower()
        for loc in self.locations:
            if loc in text_lower:
                entities['LOCATION'].append(loc)
        
        for obj in self.objects:
            if obj in text_lower:
                entities['OBJECT'].append(obj)
        
        # Extract specific actions
        specific_actions = [
            'prepare breakfast', 'watch morning news', 'take medication', 
            'watch evening news', 'wash dishes', 'knit scarf', 'clean kitchen',
            'read mail', 'take vitamins', 'clean house', 'dust surfaces', 'mop floor'
        ]
        for action in specific_actions:
            if action in text_lower:
                entities['ACTION'].append(action)
        
        # Add routine name
        entities['ROUTINE'].append(routine_name)
        
        return entities

    def extract_relationships_with_llm(self, text: str, entities: Dict[str, List[str]]) -> List[Tuple[str, str, str]]:
        """Extract relationships between entities using LLM."""
        entities_str = json.dumps(entities, indent=2)
        
        prompt = f"""
        Given these entities extracted from a routine description:
        {entities_str}

        Original text: {text}

        Extract relationships in the format (entity1, relationship, entity2). Focus on:
        - person PERFORMS_ROUTINE routine
        - routine AT_TIME time
        - routine IN_LOCATION location
        - routine USES_OBJECT object
        - routine INVOLVES_ACTION action
        - person MOVES_TO location
        - action USES_OBJECT object
        - action AFTER action (e.g., "After breakfast, she watches news" implies "prepare breakfast AFTER watch morning news")
        - routine FOLLOWED_BY routine (if sequence is clear)

        Identify sequential actions explicitly mentioned (e.g., "after", "then", "following") or implied by the order in the text. For example:
        - Text: "After breakfast, she watches news" → ["prepare breakfast", "AFTER", "watch morning news"]
        - Text: "She prepares breakfast, then watches news" → ["prepare breakfast", "AFTER", "watch morning news"]
        Return as a JSON list of [entity1, relationship, entity2] triplets.
        """
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "Extract relationships as JSON list of triplets. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=600,
                temperature=0.1
            )
            
            relationships = json.loads(response.choices[0].message.content.strip())
            print(f"Extracted relationships for routine: {entities['ROUTINE'][0]}: {relationships}")  # Debugging
            return [(r[0], r[1], r[2]) for r in relationships if len(r) == 3]
            
        except Exception as e:
            print(f"Error in LLM relationship extraction: {e}")
            return self._fallback_relationship_extraction(text, entities)

    def _fallback_relationship_extraction(self, text: str, entities: Dict[str, List[str]]) -> List[Tuple[str, str, str]]:
        """Fallback relationship extraction using rule-based approach."""
        relationships = []
        
        # Basic relationships
        persons = entities.get('PERSON', [])
        routines = entities.get('ROUTINE', [])
        times = entities.get('TIME', [])
        locations = entities.get('LOCATION', [])
        objects = entities.get('OBJECT', [])
        actions = entities.get('ACTION', [])
        
        # Person performs routine
        for person in persons:
            for routine in routines:
                relationships.append((person, 'PERFORMS_ROUTINE', routine))
        
        # Routine at time
        for routine in routines:
            for time in times:
                relationships.append((routine, 'AT_TIME', time))
        
        # Routine in location
        for routine in routines:
            for location in locations:
                relationships.append((routine, 'IN_LOCATION', location))
        
        # Routine uses object
        for routine in routines:
            for obj in objects:
                relationships.append((routine, 'USES_OBJECT', obj))
        
        # Routine involves action
        for routine in routines:
            for action in actions:
                relationships.append((routine, 'INVOLVES_ACTION', action))
        
        # Action uses object
        for action in actions:
            for obj in objects:
                relationships.append((action, 'USES_OBJECT', obj))
        
        # Extract sequential actions
        text_lower = text.lower()
        sentences = re.split(r'[.!?]', text)
        action_pairs = []
        
        # Track actions and their order
        action_sequence = []
        for sentence in sentences:
            sentence_actions = [action for action in actions if action in sentence.lower()]
            if sentence_actions:
                action_sequence.extend(sentence_actions)
        
        # Create AFTER relationships based on action order
        for i in range(len(action_sequence) - 1):
            action_pairs.append((action_sequence[i], 'AFTER', action_sequence[i + 1]))
        
        # Check for explicit sequential keywords
        for i, sentence in enumerate(sentences):
            if any(keyword in sentence.lower() for keyword in ['after', 'then', 'following']):
                curr_actions = [action for action in actions if action in sentence.lower()]
                for j, prev_sentence in enumerate(sentences[:i]):
                    prev_actions = [action for action in actions if action in prev_sentence.lower()]
                    for prev_action in prev_actions:
                        for curr_action in curr_actions:
                            if prev_action != curr_action:
                                action_pairs.append((prev_action, 'AFTER', curr_action))
        
        relationships.extend(action_pairs)
        print(f"Fallback relationships for routine: {routines[0] if routines else 'unknown'}: {relationships}")  # Debugging
        return relationships

    def build_graph_from_routine_file(self, file_path: str) -> None:
        """Build graph from routine file containing multiple routine paragraphs."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split content by routine headers
            routine_sections = re.split(r'\n(?=[A-Z][a-z\s]+\d*:)', content.strip())
            
            for section in routine_sections:
                if not section.strip():
                    continue
                    
                lines = section.strip().split('\n')
                routine_name = lines[0].rstrip(':').strip()
                routine_text = ' '.join(lines[1:]).strip()
                
                if routine_text:
                    self._process_routine(routine_name, routine_text)
                    
        except FileNotFoundError:
            print(f"Error: File {file_path} not found")
        except Exception as e:
            print(f"Error processing routine file: {e}")

    def build_graph_from_routine_dict(self, routines: Dict[str, str]) -> None:
        """Build graph from dictionary of routine name -> routine text."""
        for routine_name, routine_text in routines.items():
            self._process_routine(routine_name, routine_text)

    def _process_routine(self, routine_name: str, routine_text: str) -> None:
        """Process a single routine and add to graph."""
        print(f"Processing routine: {routine_name}")
        
        # Extract entities
        entities = self.extract_entities_with_llm(routine_text, routine_name)
        
        # Extract relationships
        relationships = self.extract_relationships_with_llm(routine_text, entities)
        
        # Add entities as nodes
        for entity_type, entity_list in entities.items():
            for entity in entity_list:
                self.graph.add_node(
                    entity, 
                    type=entity_type.lower(),
                    routine=routine_name,
                    original_text=routine_text
                )
        
        # Add relationships as edges
        for subj, rel, obj in relationships:
            self.graph.add_edge(
                subj, obj, 
                relationship=rel,
                routine=routine_name
            )
        
        # Store routine data
        self.routine_data[routine_name] = {
            'text': routine_text,
            'entities': entities,
            'relationships': relationships
        }
        
        print(f"Added {len(entities)} entity types and {len(relationships)} relationships for {routine_name}")

    def save_graph(self, graph_path: str, data_path: str) -> None:
        """Save the built graph and routine data."""
        try:
            # Save NetworkX graph
            with open(graph_path, 'wb') as f:
                pickle.dump(self.graph, f)
            
            # Save routine data
            with open(data_path, 'wb') as f:
                pickle.dump(self.routine_data, f)
                
            print(f"Graph saved to {graph_path}")
            print(f"Routine data saved to {data_path}")
            print(f"Total nodes: {self.graph.number_of_nodes()}")
            print(f"Total edges: {self.graph.number_of_edges()}")
            
        except Exception as e:
            print(f"Error saving graph: {e}")

    def get_graph_stats(self) -> Dict[str, Any]:
        """Get statistics about the built graph."""
        return {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'num_routines': len(self.routine_data),
            'routine_names': list(self.routine_data.keys())
        }


# Example usage
if __name__ == "__main__":
    # Initialize builder
    builder = GraphRAGBuilder()
    
    # Example routine data
    routines = {
        # MORNING ROUTINES
        "Morning Routine 1": """Margaret begins her day at 7:15 AM in the kitchen, taking her time to prepare a simple but nourishing breakfast. She methodically uses her familiar coffee maker and toaster, preparing eggs with milk - a routine that brings her comfort and stability. After breakfast, she settles into her favorite living room chair at 7:45 AM to watch the morning news for 30 minutes, keeping her reading glasses nearby and maintaining her connection to the outside world. She concludes her morning routine with 20 minutes of personal care in the bathroom at 8:15 AM, including taking her daily medication - an important part of maintaining her health and independence.""",
        
        "Morning Routine 2": """Margaret starts her alternate morning at 6:45 AM with gentle stretching exercises in her bedroom, using her yoga mat and listening to calming music on her bedside radio. She then moves to the kitchen at 7:10 AM to prepare her favorite oatmeal with fresh berries and honey, using her special ceramic bowl that belonged to her mother. After breakfast, she waters her houseplants throughout the living room and kitchen using her blue watering can, checking each leaf carefully and speaking softly to them. She ends her morning at 8:00 AM by organizing her daily medications in her pill dispenser while sitting at the kitchen table, reviewing her handwritten daily schedule.""",
        
        "Morning Routine 3": """On Sundays, Margaret enjoys a leisurely morning routine starting at 8:00 AM in the kitchen, where she brews a full pot of coffee using her French press and prepares homemade pancakes on her electric griddle. She takes her breakfast to the dining room table, setting it with her best china and cloth napkins, creating a special weekend atmosphere. After eating, she spends 45 minutes in the living room reading the Sunday paper cover to cover, using her magnifying glass for the smaller print and keeping a notepad nearby for interesting articles. She concludes by calling her sister at 9:30 AM from the living room phone, discussing the week's events while organizing her weekly pill dispenser.""",

        # NOON ROUTINES
        "Noon Routine 1": """At 12:00 PM, Margaret prepares her midday meal in the kitchen, carefully heating homemade soup in her favorite saucepan and slicing fresh bread with her electric knife. She sets a single place setting at the kitchen table with her everyday dishes, cloth placemat, and a glass of cold water with lemon. After lunch, she cleans her dishes immediately, drying them with her dish towel and putting everything back in its designated place in the cabinets. She finishes by wiping down all the kitchen counters with her special cleaning cloth and checking that all appliances are turned off before moving to the living room.""",
        
        "Noon Routine 2": """Margaret begins her alternate lunch routine at 11:45 AM by preparing a simple sandwich in the kitchen, carefully spreading butter on whole grain bread and adding sliced tomatoes from her windowsill herb garden. She takes her meal to the dining room, where she eats while listening to classical music on her old radio, occasionally humming along to familiar melodies. After finishing, she takes a 15-minute rest in her bedroom, lying down on her bed with her legs elevated and practicing deep breathing exercises. She concludes by returning to the kitchen to prepare a thermos of tea for the afternoon, using her electric kettle and her grandmother's china tea set.""",
        
        "Noon Routine 3": """On busy days, Margaret opts for a quick lunch routine starting at 12:15 PM, heating a frozen meal in the microwave while standing in the kitchen and reading mail that arrived that morning. She eats standing at the kitchen counter, using her favorite mug for water and keeping paper towels nearby for easy cleanup. After eating, she takes her daily vitamins with a full glass of orange juice, checking each pill against her medication list that hangs on the refrigerator. She ends by doing light kitchen tidying - loading the dishwasher, wiping surfaces, and putting away any items left on the counters from the morning.""",

        # AFTERNOON ROUTINES
        "Afternoon Routine 1": """At 1:30 PM, Margaret enjoys a light lunch in the kitchen, often heating up leftovers in the microwave and eating them from her favorite blue plates while standing by the window to watch the birds in her backyard. She then spends time in the living room reading her favorite mystery novels with her reading glasses, sitting in her comfortable recliner chair with a soft blanket across her legs and a cup of chamomile tea on the side table. Around 3:00 PM, she takes a short walk around the house for light exercise, checking on her indoor plants, opening windows for fresh air, and doing gentle arm stretches while looking out at her garden.""",
        
        "Afternoon Routine 2": """Margaret starts her creative afternoon at 2:00 PM in the living room, working on her crossword puzzle books while sitting at the small oak table near the window, using her favorite mechanical pencil and keeping an eraser nearby. She takes a break at 2:45 PM to prepare a snack in the kitchen - usually crackers with cheese and a small glass of apple juice - which she brings back to the living room on her wooden tray. After her snack, she spends an hour organizing her photo albums, carefully placing new pictures in protective sleeves and writing captions with dates and names in her neat handwriting. She concludes by listening to her favorite talk radio show while doing gentle hand and wrist exercises to keep her joints flexible.""",
        
        "Afternoon Routine 3": """On Wednesday afternoons, Margaret follows her social routine starting at 1:45 PM by calling her neighbor Mrs. Johnson from the kitchen phone, discussing weekly happenings while preparing a fresh fruit salad with apples, bananas, and grapes from her refrigerator. After the call, she moves to the living room to write letters to her grandchildren using her special stationary and fountain pen, sitting at her writing desk with good lighting from the nearby lamp. At 3:30 PM, she takes her correspondence to the mailbox, putting on her light cardigan and walking shoes, then continues with a gentle 10-minute walk around the block to get fresh air and wave to neighbors. She returns home to prepare for any afternoon visitors by tidying the living room and putting fresh water in her favorite vase with flowers from her garden.""",

        # NIGHT ROUTINES
        "Night Routine 1": """At 6:00 PM, Margaret begins her evening meal preparation in the kitchen, cooking a simple dinner of baked chicken and steamed vegetables using her reliable oven and stovetop steamer, seasoning everything with herbs from her windowsill garden. She sets the dining room table with her everyday dishes, a cloth napkin, and a glass of water, creating a peaceful dinner atmosphere with soft lighting from the overhead fixture. After eating, she loads her few dishes into the dishwasher, wipes down the dining table with her microfiber cloth, and puts away any cooking utensils in their designated kitchen drawers. She concludes her dinner routine by preparing her evening tea in the kitchen, using her electric kettle and selecting a calming herbal blend to help her wind down for the night.""",
        
        "Night Routine 2": """Margaret's alternate evening routine starts at 5:45 PM with heating a comforting bowl of homemade soup in the kitchen microwave, which she stored in individual portions in her freezer earlier in the week. She enjoys her dinner in the living room while watching her favorite evening news program, using a TV tray table and keeping tissues nearby for any emotional stories. After dinner, she takes her dishes directly to the kitchen sink, washing them by hand with warm soapy water and her soft sponge, then drying them immediately with her clean dish towel. She spends the rest of her evening in the living room, working on her knitting project - a scarf for her nephew - while listening to gentle classical music on her CD player.""",
        
        "Night Routine 3": """On Friday nights, Margaret treats herself to a special dinner routine beginning at 6:30 PM in the kitchen, where she prepares her favorite comfort meal of pasta with marinara sauce, using her large pot and wooden spoon while humming to music from her small radio. She dines in the dining room with her good dishes, lighting a small candle for ambiance and taking her time to savor each bite while reflecting on the week's positive moments. After dinner, she hand washes her special dishes with extra care, drying them with her softest towel and storing them safely in the china cabinet. She ends her Friday routine by calling her daughter from the living room phone, sharing stories about her week while organizing her weekend plans written in her daily planner.""",

        # BEFORE SLEEP ROUTINES
        "Before Sleep Routine 1": """Starting at 9:00 PM, Margaret begins her bedtime preparation in the bathroom, carefully washing her face with gentle cleanser and applying her nightly moisturizer while looking in the mirror and practicing gratitude for the day. She brushes her teeth with her electric toothbrush, flosses carefully, and takes her evening medications with a small glass of water, checking each pill against her bedside medication list. Moving to the bedroom, she changes into her comfortable cotton nightgown, sets her alarm clock for 7:00 AM, and places her reading glasses on the bedside table within easy reach. She concludes by reading two chapters of her current book while sitting propped up in bed, using her adjustable reading lamp before turning it off and settling down for peaceful sleep.""",
        
        "Before Sleep Routine 2": """Margaret's alternative bedtime routine begins at 8:45 PM with a relaxing warm shower in the bathroom, using her favorite lavender-scented soap and taking her time to let the warm water soothe her muscles. After drying off with her soft towel, she applies body lotion and puts on her cozy pajamas, then spends 10 minutes doing gentle stretches in her bedroom while listening to calming nature sounds on her small speaker. She prepares her bed by fluffing her pillows, straightening her sheets, and placing her heating pad at the foot of the bed for her feet. Before lying down, she writes three things she's grateful for in her gratitude journal, keeping it and her pen on the nightstand, then practices deep breathing exercises until she feels completely relaxed.""",
        
        "Before Sleep Routine 3": """On Sundays, Margaret follows a longer bedtime routine starting at 8:30 PM with a soothing bath in her bathroom, adding Epsom salts to the warm water and soaking for 15 minutes while listening to peaceful instrumental music on her waterproof radio. After her bath, she applies her special night cream and braids her hair loosely to keep it tidy while sleeping, taking time to massage her hands with her favorite hand cream. In the bedroom, she prepares her clothes for Monday morning, laying them out carefully on her bedroom chair and checking that her shoes are clean and ready. She ends her Sunday routine by reviewing her weekly calendar, making any necessary notes about upcoming appointments, then reading from her collection of inspirational quotes before turning off her bedside lamp.""",

        # WORKING ROUTINES (home activities, hobbies, maintenance)
        "Working Routine 1": """At 10:00 AM, Margaret begins her weekly house cleaning routine in the living room, using her lightweight vacuum cleaner to carefully clean around her furniture and under the coffee table, taking breaks as needed. She dusts all surfaces with her microfiber cloths and furniture polish, paying special attention to her picture frames and decorative items, moving them gently and replacing them exactly where they belong. Moving to the kitchen, she wipes down all appliances with her all-purpose cleaner, organizes her spice rack alphabetically, and checks her refrigerator for expired items, making notes on her grocery list pad. She concludes by mopping the kitchen floor with her string mop and bucket, working slowly and carefully to avoid slipping, then admiring her clean home while enjoying a well-deserved cup of tea.""",
        
        "Working Routine 2": """Margaret's gardening routine starts at 3:00 PM when she gathers her gardening supplies from the closet - her small watering can, pruning shears, and gardening gloves - before heading to tend her indoor plants throughout the house. She begins in the living room, carefully watering her African violets and ficus tree, checking the soil moisture with her finger and rotating the plants for even light exposure. Moving to the kitchen, she trims her herb garden on the windowsill, harvesting fresh basil and parsley for cooking while talking softly to the plants and checking for any signs of pests. She finishes by cleaning her gardening tools in the kitchen sink, storing them properly, and making notes in her gardening journal about which plants need attention next week.""",
        
        "Working Routine 3": """Every Tuesday at 11:00 AM, Margaret conducts her weekly organizational routine, starting in her bedroom where she sorts through her mail and files important documents in her filing cabinet, using her magnifying glass to read fine print carefully. She then moves to the living room to organize her books, magazines, and photo albums, dusting each item and arranging them neatly on her shelves and coffee table. In the kitchen, she reviews and updates her meal planning calendar, checking her pantry inventory and creating a detailed grocery list organized by store sections. She completes her routine by calling her pharmacy from the kitchen phone to refill prescriptions as needed and scheduling any upcoming medical appointments, writing all important dates in her large-print calendar.""",

        # COOKING ROUTINES
        "Cooking Routine 1": """At 4:30 PM, Margaret begins her dinner preparation routine by carefully reviewing her handwritten recipe card and laying out all ingredients on the kitchen counter in small bowls, just like she learned from her mother years ago. She preheats her reliable oven to the correct temperature, washes her hands thoroughly, and ties on her favorite apron with the floral pattern that always makes her smile. Working methodically, she chops vegetables with her sharp knife on her wooden cutting board, sautés them in her cast iron skillet with a small amount of olive oil, then seasons everything carefully with salt, pepper, and herbs from her windowsill garden. She monitor's the cooking process closely, stirring gently and tasting for seasoning, while simultaneously preparing a simple side salad with lettuce, tomatoes, and her homemade vinaigrette dressing stored in a mason jar.""",
        
        "Cooking Routine 2": """Margaret's baking routine starts at 2:00 PM on Saturdays when she retrieves her well-worn recipe box from the kitchen cabinet and selects a favorite family recipe, often choosing her mother's chocolate chip cookies or banana bread. She preheats her oven and gathers all baking ingredients, measuring each one precisely with her set of metal measuring cups and spoons, sifting flour through her fine mesh strainer for the perfect texture. Working at her kitchen table, she mixes ingredients in her large ceramic mixing bowl using a wooden spoon, taking breaks to rest her hands and adding ingredients gradually while humming her favorite old songs. After shaping the dough and placing it on her well-seasoned baking sheets, she sets her kitchen timer and uses the baking time to clean up her workspace, washing bowls and utensils while the wonderful aroma fills the entire house.""",
        
        "Cooking Routine 3": """On Sunday afternoons at 1:00 PM, Margaret prepares her weekly batch cooking routine, starting by putting on her comfortable cooking shoes and organizing her kitchen workspace with cutting boards, sharp knives, and storage containers lined up neatly on the counter. She begins by washing and chopping vegetables for the week - carrots, celery, onions, and peppers - storing each type in separate glass containers in the refrigerator for easy access during busy weekdays. Next, she prepares large batches of soup and stew in her slow cooker and large stockpot, browning meat carefully in her heavy skillet before adding vegetables, broth, and seasonings, stirring everything with her long wooden spoon. While the meals simmer, she portion individual servings into freezer-safe containers, labeling each with contents and date using her permanent marker, creating a week's worth of convenient, homemade meals that just need reheating.""",

        # WELLNESS & HEALTH ROUTINES
        "Wellness Routine 1": """Every Monday at 9:00 AM, Margaret follows her exercise routine starting in the bedroom with gentle chair-based stretches, using her sturdy wooden chair and following along with her favorite senior fitness DVD on the small television. She performs arm circles, shoulder rolls, and neck stretches while sitting comfortably, holding each position for 10 seconds and breathing deeply through her nose. Moving to the living room, she does standing balance exercises holding onto her walker, lifting one foot at a time and practicing heel-to-toe walking along the length of her coffee table. She concludes by lying on her yoga mat for 10 minutes of relaxation, covering herself with a light blanket and practicing meditation while listening to peaceful nature sounds on her CD player.""",
        
        "Wellness Routine 2": """Margaret's medication management routine begins every morning at 8:30 AM in the bathroom, where she carefully opens her seven-day pill organizer and takes her morning medications with a full glass of water, checking each pill against her medication list taped to the medicine cabinet. She records the time and any side effects in her health journal kept on the bathroom counter, using her favorite pen and taking time to note how she feels overall. Moving to the kitchen, she prepares her daily health smoothie in her small blender, combining yogurt, berries, and a banana with her prescribed protein powder, drinking it slowly while reviewing her blood pressure readings from the previous day. She finishes by calling her doctor's office if needed, using the kitchen phone and her address book to schedule appointments or ask questions about her medications.""",
        
        "Wellness Routine 3": """On Thursday afternoons at 2:30 PM, Margaret practices her respiratory therapy routine in the living room, sitting in her comfortable recliner with her nebulizer machine set up on the side table and her prescribed medication ready in the small cup. She follows her breathing exercises for 15 minutes, inhaling slowly and deeply while reading her favorite inspirational book to stay relaxed during the treatment. After completing the nebulizer session, she practices additional breathing techniques learned from her physical therapist, using a small balloon to strengthen her lung capacity while counting breaths aloud. She ends by cleaning and storing her medical equipment properly in the bathroom cabinet, recording her session in her health log, and preparing her evening medications in advance.""",

        # SOCIAL & COMMUNICATION ROUTINES
        "Social Routine 1": """Every Tuesday at 10:30 AM, Margaret begins her weekly social connection routine by settling into her living room chair with her address book, phone, and a notepad to track conversations. She starts by calling her eldest daughter, discussing family news and upcoming events while looking through recent photographs and sharing stories about her week. After the family call, she contacts her neighbor Mrs. Patterson to check on her health and coordinate any mutual assistance they might need, often planning shared grocery trips or medication pickups. She concludes by writing a thoughtful letter to her grandson at college, using her special stationery and fountain pen while sitting at her writing desk, sharing family updates and words of encouragement before preparing the envelope for mailing.""",
        
        "Social Routine 2": """Margaret's community involvement routine starts at 1:00 PM every Friday when she prepares for her weekly volunteer phone calls to other seniors in her community program, gathering her contact list and conversation notes at the kitchen table. She spends an hour calling three different elderly neighbors, listening carefully to their concerns and offering emotional support while taking notes about anyone who might need additional help. After the calls, she contacts the community center coordinator from her living room phone to report any urgent needs and schedule volunteer visits if necessary. She finishes by updating her volunteer log book with details about each conversation and preparing care packages of homemade cookies or soup for neighbors who seemed lonely or unwell.""",
        
        "Social Routine 3": """On Sunday evenings at 6:00 PM, Margaret enjoys her technology social routine, settling into her living room with her tablet computer and reading glasses to video call her family members who live far away. She carefully navigates her video calling app, adjusting the screen brightness and volume to comfortable levels before connecting with grandchildren to hear about their school activities and see their latest artwork. During the calls, she shows them her plants and pets, reads them short stories from her favorite children's books, and shares photos of family memories from her photo albums. She ends by writing notes about each conversation in her family journal, including funny quotes from the grandchildren and reminders about upcoming birthdays or special events.""",

        # SEASONAL & WEATHER ROUTINES
        "Seasonal Routine 1": """On the first warm spring day above 70 degrees, Margaret follows her seasonal transition routine starting at 10:00 AM by opening all the windows in the house, beginning with the living room and moving systematically through each room to let fresh air circulate. She retrieves her spring wardrobe from the bedroom closet, carefully inspecting each garment for needed repairs and laying out lighter clothing while storing heavy winter items in protective bags. In the kitchen, she cleans out her refrigerator and pantry, disposing of expired winter comfort foods and making a grocery list for fresh spring vegetables and fruits. She concludes by rearranging her living room furniture to take advantage of increased daylight, moving her reading chair closer to the window and refreshing her indoor plants with plant food.""",
        
        "Seasonal Routine 2": """Margaret's rainy day routine begins when she wakes up to the sound of rain at 7:30 AM, starting in the bedroom by choosing her coziest sweater and comfortable indoor shoes before heading to the kitchen to brew extra-strong coffee in her French press. She settles in the living room with her coffee, crossword puzzle books, and soft throw blanket, positioning herself near the window to watch the rain while working on word puzzles and listening to the peaceful sound on the roof. During heavy rainfall, she checks all her houseplants for proper drainage, moving any near windows to prevent water damage and adjusting curtains to protect furniture from moisture. She spends the afternoon in cozy indoor activities like organizing photo albums, writing in her journal, and preparing warm comfort foods like soup or tea, finding joy in the peaceful, contemplative atmosphere that rainy weather brings.""",
        
        "Seasonal Routine 3": """Every December 1st at 9:00 AM, Margaret begins her holiday preparation routine by carefully retrieving her holiday decorations from the hall closet, checking each ornament and decoration for damage while reminiscing about their origins and family stories. She starts decorating in the living room, placing her small artificial tree on the side table and hanging her collection of handmade ornaments, many created by grandchildren over the years, while playing classic holiday music on her CD player. Moving to the kitchen, she reviews her collection of family holiday recipes, making shopping lists for special ingredients needed for cookies and traditional dishes she plans to prepare for visiting family. She concludes by addressing holiday cards at her dining room table, writing personal messages in each one and organizing them by mailing dates to ensure they arrive on time.""",

        # MAINTENANCE & SAFETY ROUTINES
        "Maintenance Routine 1": """On the first Saturday of each month at 11:00 AM, Margaret conducts her home safety routine, starting in the bedroom by testing her medical alert device and checking that her emergency contact list is current and easily accessible on her nightstand. She moves through the house testing all smoke detectors, using a sturdy step stool with assistance handles and keeping fresh batteries nearby in case any need replacement. In the kitchen, she checks the expiration dates on her fire extinguisher and first aid kit supplies, replacing any outdated medications or bandages and ensuring emergency flashlights have working batteries. She completes her safety check by reviewing her emergency evacuation plan, confirming that all important documents are stored safely and that she has current contact information for family members, doctors, and emergency services easily available.""",
        
        "Maintenance Routine 2": """Margaret's weekly appliance maintenance routine begins every Wednesday at 3:00 PM in the kitchen, where she thoroughly cleans her coffee maker with a vinegar solution, running a complete brewing cycle followed by two water rinses to keep it functioning properly. She moves to other appliances systematically, wiping down her microwave inside and outside, cleaning the toaster crumb tray, and checking that all appliance cords are in good condition without fraying or damage. In the bathroom, she cleans her electric toothbrush charging station, checks that her shower grab bars are secure by gently testing their stability, and replaces any burnt-out light bulbs with energy-efficient alternatives. She finishes by updating her maintenance log book with completed tasks and noting any issues that might need professional attention.""",
        
        "Maintenance Routine 3": """Every three months on a Tuesday morning at 10:00 AM, Margaret performs her deep maintenance routine starting with a thorough inspection of her mobility aids, checking her walker for loose screws, ensuring the rubber tips are not worn down, and testing that all height adjustments remain secure. She examines her bathroom safety equipment, including shower seat stability, grab bar mounting, and non-slip mat condition, making notes about any items that need replacement or repair. Throughout the house, she checks for potential hazards like loose rugs, adequate lighting in all areas, and ensures that frequently used items remain within easy reach without requiring dangerous stretching or climbing. She concludes by scheduling any necessary maintenance appointments with handymen or medical equipment suppliers, keeping detailed records of service dates and warranty information in her home maintenance binder.""",

        # ENTERTAINMENT & LEISURE ROUTINES
        "Entertainment Routine 1": """Margaret's movie afternoon routine begins every Thursday at 2:00 PM when she selects a classic film from her DVD collection, choosing favorites from the 1940s and 1950s that bring back happy memories of her younger days. She prepares her living room viewing setup by adjusting her recliner to the perfect angle, gathering her soft blanket and small pillow, and setting up her side table with a glass of iced tea and a small bowl of her favorite butter cookies. During the movie, she often pauses to share memories with her cat about the actors or songs, sometimes singing along softly to familiar musical numbers. After the film, she writes brief reviews and memories in her entertainment journal, rating each movie and noting which ones she'd like to share with visiting family members.""",
        
        "Entertainment Routine 2": """Every Saturday evening at 7:00 PM, Margaret enjoys her music and memory routine by settling into her living room with her collection of vinyl records and her well-maintained turntable, carefully selecting albums from her youth that hold special significance. She listens to each song attentively while looking through photo albums from the corresponding time periods, often finding pictures from dances, parties, or special events where she heard these same melodies. Between songs, she calls old friends when inspired by particular memories, sharing stories about concerts they attended together or dances where they met their future husbands. She concludes by writing in her memory journal about the emotions and recollections each album triggered, sometimes including pressed flowers or ticket stubs that she discovers between the pages.""",
        
        "Entertainment Routine 3": """Margaret's creative arts routine takes place every Monday at 1:30 PM in her dining room, where she spreads out her watercolor supplies on the table covered with a protective cloth and fills small containers with clean water from the kitchen. She begins by practicing basic brush strokes and color mixing techniques, often painting simple subjects like flowers from her garden or birds she observes at her window feeder. Working slowly and patiently, she creates small paintings while listening to classical music, taking breaks to stretch her hands and step back to evaluate her progress from different angles. After completing each piece, she signs and dates it before adding it to her art portfolio, often preparing special paintings as gifts for upcoming birthdays or holidays for family members."""
    }
    
    # Build graph
    builder.build_graph_from_routine_dict(routines)
    
    # Save graph
    builder.save_graph("./routine_graph.pkl", "./routine_data.pkl")
    
    # Print stats
    stats = builder.get_graph_stats()
    print("Graph Statistics:", stats)