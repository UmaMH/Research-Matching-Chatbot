import os
import uuid
import time
from typing import Annotated, List, Dict, Any, Literal
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

import chromadb
from chromadb.utils import embedding_functions
from tavily import TavilyClient

# ==========================================
# 1. INITIALIZE CLIENTS & MOCK DATA (ChromaDB)
# ==========================================
# Using the free Gemini model
#llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
# Replace the ChatGoogleGenerativeAI line with:
from langchain_groq import ChatGroq
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
tavily = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))

# Initialize ChromaDB in-memory for the hackathon
chroma_client = chromadb.Client()
default_ef = embedding_functions.DefaultEmbeddingFunction()
collection = chroma_client.get_or_create_collection(
    name="faculty_profiles", 
    embedding_function=default_ef
)

# Mocking 10 diverse faculty profiles as requested by hackathon_student_brief.pdf
mock_faculty = [
    {"name": "Dr. Rao", "dept": "CSE", "research": "Natural Language Processing (NLP), Large Language Models, Sentiment Analysis", "projects": 4},
    {"name": "Dr. Smith", "dept": "AI", "research": "Computer Vision (CV), Object Detection, Medical Imaging", "projects": 2},
    {"name": "Dr. Sharma", "dept": "CSE", "research": "Internet of Things (IoT), Smart Agriculture, Edge Computing", "projects": 1},
    {"name": "Dr. Patel", "dept": "IT", "research": "Cybersecurity, Blockchain, Zero Trust Architectures", "projects": 3},
    {"name": "Dr. Jones", "dept": "AI", "research": "Data Mining, Predictive Analytics, Healthcare Informatics", "projects": 2},
    {"name": "Dr. Ali", "dept": "CSE", "research": "Natural Language Processing (NLP), Machine Translation, Speech Recognition", "projects": 2},
    {"name": "Dr. Wang", "dept": "AI", "research": "Computer Vision (CV), Generative Adversarial Networks (GANs), Deepfakes", "projects": 5},
    {"name": "Dr. Taylor", "dept": "IT", "research": "Cybersecurity, Intrusion Detection, Network Protocols", "projects": 1},
    {"name": "Dr. Davis", "dept": "CSE", "research": "Internet of Things (IoT), Wireless Sensor Networks, Smart Cities", "projects": 3},
    {"name": "Dr. Evans", "dept": "AI", "research": "Data Mining, Recommender Systems, Graph Neural Networks", "projects": 0}
]

# Load profiles into ChromaDB if empty
if collection.count() == 0:
    for i, f in enumerate(mock_faculty):
        text_content = f"Name: {f['name']}. Department: {f['dept']}. Research Areas: {f['research']}. Current Projects: {f['projects']}."
        collection.add(
            documents=[text_content],
            metadatas=[{"name": f["name"].lower(), "projects": f["projects"]}],
            ids=[f"fac_{i}"]
        )

# ==========================================
# 2. DEFINE LANGGRAPH STATE
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    user_mode: str              # 'student' or 'professor'
    retrieved_context: str      # Holds RAG or Web search data
    pending_action: str         # Holds action requiring Human-in-the-loop confirmation
    finalized: bool             # Flag indicating a choice has been finalized

# ==========================================
# 3. DEFINE NODES / JOBS
# ==========================================

def router_node(state: AgentState):
    """Analyzes intent and routes queries appropriately."""
    last_message = state["messages"][-1].content
    
    prompt = f"""
    Analyze this user query: "{last_message}"
    Categorize it into exactly one of these intents:
    - 'rag_search' (If looking for faculty matching a topic or asking who works on something)
    - 'detail_lookup' (If looking for specific info/projects of a named professor, e.g., "Dr. X")
    - 'web_search' (If asking about external trends, what's trending, or new developments)
    - 'collaboration' (If asking how faculty could team up or combine topics)
    - 'general' (Chitchat or mode switching)
    
    Respond with ONLY the category string.
    """
    # Force a delay to prevent hitting the 5 RPM free tier cap
    time.sleep(3) 
    response = llm.invoke([HumanMessage(content=prompt)])
    intent = response.content.strip().lower()
    return {"retrieved_context": intent}


def rag_retrieval_node(state: AgentState):
    """Queries ChromaDB for matching faculty and surfaces match scores."""
    last_message = state["messages"][-1].content
    
    # Query vector database
    results = collection.query(query_texts=[last_message], n_results=3)
    
    context_str = "Matching Faculty Profiles found via Vector Search:\n"
    if results['documents']:
        for doc, dist, meta in zip(results['documents'][0], results['distances'][0], results['metadatas'][0]):
            # Convert distance to a simulated similarity score
            score = round((1 - dist) * 100, 1) if dist <= 1 else 10.0
            context_str += f"- {doc} (Match Score: {score}%)\n"
            
    return {"retrieved_context": context_str}


def detail_lookup_node(state: AgentState):
    """Performs exact text/metadata lookup for a specific faculty member."""
    last_message = state["messages"][-1].content
    
    # Simple extraction of name via LLM to handle typos or variations
    prompt = f"Extract only the professor's name mentioned in this query, or 'None': '{last_message}'"
    name_res = llm.invoke([HumanMessage(content=prompt)]).content.strip().lower()
    
    context_str = ""
    if "none" not in name_res:
        # Check against metadata
        results = collection.get(where={"name": name_res})
        if results['documents']:
            context_str = f"Detailed Profile Lookup:\n{results['documents'][0]}"
            
    if not context_str:
        context_str = f"Could not find a specific local profile matching '{name_res}'."
        
    return {"retrieved_context": context_str}


def web_search_node(state: AgentState):
    """Uses Tavily to pull external live research data for trend analysis."""
    last_message = state["messages"][-1].content
    
    try:
        search_res = tavily.search(query=last_message, max_results=2)
        context_str = "Live Research Trends from Web Search:\n"
        for res in search_res.get('results', []):
            context_str += f"- {res['title']}: {res['snippet']}\n"
    except Exception as e:
        context_str = "Web search tool unavailable. Falling back to internal knowledge."

    return {"retrieved_context": context_str}


def collaboration_node(state: AgentState):
    """Identifies overlapping research elements for potential partnerships."""
    # Pull all profiles to allow the LLM to cross-match fields globally
    all_docs = collection.get()['documents']
    context_str = "All Available Faculty Profiles for Cross-Matching:\n" + "\n".join(all_docs)
    return {"retrieved_context": context_str}


def responder_node(state: AgentState):
    """Synthesizes context/tools and builds the final text response."""
    messages = state["messages"]
    context = state["retrieved_context"]
    mode = state["user_mode"]
    
    system_prompt = f"""
    You are a Research Matching Chatbot operating in {mode.upper()} mode.
    Synthesize the provided search data/context honestly. 
    If the user is a student, use accessible language. If a professor, provide deep analytical context.
    
    If the user is attempting to make a final selection, guide, or logging decision, append the exact token '[CONFIRMATION_REQUIRED]' to your message so the system halts for approval.
    
    Data/Context:
    {context}
    """
    # Force a delay to prevent hitting the 5 RPM free tier cap
    time.sleep(3) 
    response = llm.invoke([SystemMessage(content=system_prompt)] + messages)
    
    # Check if confirmation is triggered
    if "[CONFIRMATION_REQUIRED]" in response.content:
        clean_content = response.content.replace("[CONFIRMATION_REQUIRED]", "").strip()
        return {
            "messages": [AIMessage(content=clean_content)],
            "pending_action": "Log selection/guide assignment"
        }
        
    return {"messages": [AIMessage(content=response.content)], "pending_action": ""}


def human_approval_node(state: AgentState):
    """Placeholder node. State transition handles waiting for input."""
    return {}

# ==========================================
# 4. BUILD THE CONDITIONAL GRAPH
# ==========================================

def route_intent_edge(state: AgentState) -> Literal["rag_retrieval", "detail_lookup", "web_search", "collaboration", "responder"]:
    # The router node temporarily wrote the targeted intent into the retrieved_context field
    intent = state["retrieved_context"]
    
    if intent == "rag_search":
        return "rag_retrieval"
    elif intent == "web_search":
        return "web_search"
    elif intent in ["detail_lookup", "collaboration"]:
        return intent
        
    return "responder"


def check_approval_edge(state: AgentState) -> Literal["human_approval", "__end__"]:
    if state.get("pending_action"):
        return "human_approval"
    return "__end__"


workflow = StateGraph(AgentState)

# Add Nodes
workflow.add_node("router", router_node)
workflow.add_node("rag_retrieval", rag_retrieval_node)
workflow.add_node("detail_lookup", detail_lookup_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("collaboration", collaboration_node)
workflow.add_node("responder", responder_node)
workflow.add_node("human_approval", human_approval_node)

# Set up Edges
workflow.add_edge(START, "router")
workflow.add_conditional_edges("router", route_intent_edge)

# Map tool paths back into the final response step
workflow.add_edge("rag_retrieval", "responder")
workflow.add_edge("detail_lookup", "responder")
workflow.add_edge("web_search", "responder")
workflow.add_edge("collaboration", "responder")

# Check if human verification is needed before exiting
workflow.add_conditional_edges("responder", check_approval_edge)
workflow.add_edge("human_approval", END)

app = workflow.compile()

# ==========================================
# 5. RUN TERMINAL CHATBOT LOOP
# ==========================================
if __name__ == "__main__":
    print("=== College Research Matching Agent ===")
    print("Available Modes: student, professor")
    
    # Initialize basic state defaults
    current_state = {
        "messages": [],
        "user_mode": "student",
        "retrieved_context": "",
        "pending_action": "",
        "finalized": False
    }
    
    print(f"\n[System] Currently running in STUDENT mode. Type '/mode professor' to switch.")
    print("Type 'exit' to quit.\n")
    
    while True:
        # Human-In-The-Loop Loop Check
        if current_state.get("pending_action"):
            user_input = input(f"\n⚠️ [CONFIRMATION] Do you want to finalize this action? ({current_state['pending_action']}) [yes/no]: ").strip().lower()
            if user_input in ['yes', 'y']:
                print("✅ Decision confirmed and logged successfully!")
                current_state["pending_action"] = ""
                current_state["messages"].append(AIMessage(content="Action confirmed and saved."))
                continue
            else:
                print("❌ Action canceled.")
                current_state["pending_action"] = ""
                current_state["messages"].append(AIMessage(content="Action canceled by user."))
                continue

        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "exit":
            break
            
        # Slash Command to swap workflows smoothly
        if user_input.startswith("/mode"):
            new_mode = user_input.split(" ")[-1].lower()
            if new_mode in ["student", "professor"]:
                current_state["user_mode"] = new_mode
                print(f"[System] Switched to {new_mode.upper()} mode.")
            else:
                print("[System] Invalid mode choice. Use 'student' or 'professor'.")
            continue

        # Package payload and execute runtime iteration
        current_state["messages"].append(HumanMessage(content=user_input))
        output = app.invoke(current_state)
        
        # Update the memory state sequence across frames
        current_state["messages"] = output["messages"]
        current_state["pending_action"] = output["pending_action"]
        
        # Output latest agent message
        print(f"\nAgent: {current_state['messages'][-1].content}\n")