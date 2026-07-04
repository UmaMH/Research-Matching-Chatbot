# College Research Orchestrator

An intelligent, state-driven multi-agent chatbot built with LangGraph and Groq. The system dynamically routes user queries between local database lookups, deep faculty profile evaluations, cross-disciplinary collaboration logic, and global web searches depending on user intent. It also features an adaptive dual-persona layer that styles the text output specifically for either "student" or "professor" interfaces.

## System Architecture

The application uses a stateful Directed Acyclic Graph (DAG) pattern via LangGraph to handle conversational context and routing:

1. **State Tracking (`AgentState`)**: Manages conversational message logs, target intents, user mode metrics, and pending actions across node execution barriers.
2. **Intent Routing (`router_node`)**: Uses a lightweight Llama-3 model to classify queries into dedicated system routes (`rag_search`, `detail_lookup`, `web_search`, or `collaboration`).
3. **Execution Nodes**:
   * `rag_retrieval`: Fetches academic and department tracking data from local indices.
   * `detail_lookup`: Accesses explicit, isolated professional faculty records.
   * `collaboration_node`: Programmatically evaluates research intersections between disciplines.
   * `web_search`: Tracks broad global industry trends or external datasets.
4. **Response Synthesis (`responder_node`)**: Adapts final vocabulary, complexity, and presentation depending on whether the system is set to **Student Mode** or **Professor Mode**.

---

## Technical Stack

* **Orchestration Framework**: LangGraph, LangChain Core
* **Inference Engine**: Groq Client (`llama-3.3-70b-versatile`)
* **Language Runtime**: Python 3.13+

---

## Installation & Setup

1. Clone the project files to your directory.
2. Install the required core dependencies:
   ```bash
   pip install langchain-core langchain-groq langgraph



# On Windows Command Prompt (cmd)
set GROQ_API_KEY=your_groq_api_key_here

# On PowerShell
$env:GROQ_API_KEY="your_groq_api_key_here"

Usage:
python Project1.py