# A2A Protocol Demo with LangChain and OpenAI

This demo showcases Google's **Agent-to-Agent (A2A) Protocol** for enabling communication between AI agents built with **LangChain** and **OpenAI**.

## What is A2A?

The [Agent2Agent (A2A) Protocol](https://a2a-protocol.org/) is an open standard developed by Google that enables AI agents to:

- **Discover** each other's capabilities via Agent Cards
- **Communicate** using JSON-RPC 2.0 over HTTP(S)
- **Collaborate** on tasks while maintaining opacity (no need to share internal logic)

## Architecture

```
┌─────────────────┐     A2A Protocol      ┌─────────────────┐
│  Orchestrator   │◄────────────────────► │  Research Agent │
│    (Client)     │                       │  (LangChain +   │
│                 │                       │   OpenAI)       │
└────────┬────────┘                       └─────────────────┘
         │
         │  A2A Protocol      ┌─────────────────┐
         ├───────────────────►│  Summary Agent  │
         │                    │  (LangChain +   │
         │                    │   OpenAI)       │
         │                    └─────────────────┘
         │
         │  A2A Protocol      ┌─────────────────┐
         └───────────────────►│  Writer Agent   │
                              │  (LangChain +   │
                              │   OpenAI)       │
                              └─────────────────┘
```

## Agents

1. **Research Agent** (port 9001) - Researches topics and provides detailed information
2. **Summary Agent** (port 9002) - Creates concise summaries with key takeaways
3. **Writer Agent** (port 9003) - Transforms content into polished articles

Each agent:
- Exposes an **Agent Card** at `/.well-known/agent.json`
- Implements the A2A protocol for message handling
- Uses LangChain with OpenAI's GPT-4o-mini model

## Setup

### 1. Install Dependencies

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 2. Configure OpenAI API Key

```bash
# Copy example env file
cp .env.example .env

# Edit .env and add your OpenAI API key
OPENAI_API_KEY=your-key-here
```

## Running the Demo

### Option 1: Run All Agents Together

```bash
# This starts all three agents in one terminal
python run_all_agents.py
```

Then in another terminal:
```bash
python orchestrator.py
```

### Option 2: Run Agents Individually

In separate terminals:

```bash
# Terminal 1: Research Agent
python agents/research_agent.py

# Terminal 2: Summary Agent
python agents/summary_agent.py

# Terminal 3: Writer Agent
python agents/writer_agent.py

# Terminal 4: Orchestrator
python orchestrator.py
```

## Demo Features

### 1. Research Pipeline
A multi-agent workflow where:
1. Research Agent researches a topic
2. Summary Agent summarizes the research
3. Writer Agent creates a polished blog post

### 2. Interactive Chat
Chat directly with any agent in an interactive session.

### 3. Agent Discovery
View Agent Cards and capabilities of all discovered agents.

## A2A Protocol Details

### Agent Card
Each agent publishes an Agent Card describing its capabilities:

```json
{
  "name": "Research Agent",
  "description": "An AI research assistant...",
  "url": "http://localhost:9001/",
  "version": "1.0.0",
  "skills": [{
    "id": "research_topic",
    "name": "Research Topics",
    "description": "Researches any topic..."
  }],
  "authentication": {"schemes": ["public"]}
}
```

### Message Flow
1. Client discovers agent via Agent Card (`GET /.well-known/agent.json`)
2. Client sends message (`POST /` with JSON-RPC)
3. Agent processes and responds

### JSON-RPC Methods
- `message/send` - Send a message, get complete response
- `message/stream` - Stream response in real-time (SSE)
- `tasks/get` - Get task status

## Project Structure

```
a2a demo/
├── agents/
│   ├── __init__.py
│   ├── research_agent.py   # Research Agent server
│   ├── summary_agent.py    # Summary Agent server
│   └── writer_agent.py     # Writer Agent server
├── a2a_client.py           # A2A client helper utilities
├── orchestrator.py         # Main demo orchestrator
├── run_all_agents.py       # Helper to run all agents
├── requirements.txt
├── .env.example
└── README.md
```

## Resources

- [A2A Protocol Documentation](https://a2a-protocol.org/latest/)
- [A2A GitHub Repository](https://github.com/a2aproject/A2A)
- [A2A Python SDK](https://github.com/a2aproject/a2a-python)
- [Google A2A Announcement](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/)
- [LangChain Documentation](https://python.langchain.com/)
