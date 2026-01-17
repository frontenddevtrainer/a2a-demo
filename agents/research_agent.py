"""
Research Agent - An A2A-compliant agent built with LangChain and OpenAI.

This agent researches topics and provides detailed information using OpenAI's GPT model.
"""

import os
import asyncio
from typing import Any
from typing_extensions import override

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from a2a.types import (
    AgentCard,
    AgentSkill,
    AgentCapabilities,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.utils import new_agent_text_message

import uvicorn


class ResearchAgentLogic:
    """
    Core research agent logic using LangChain and OpenAI.
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.7,
            api_key=os.environ.get("OPENAI_API_KEY"),
        )

        self.system_prompt = """You are an expert research assistant. Your task is to:
1. Research and analyze the given topic thoroughly
2. Provide accurate, well-structured information
3. Include key facts, recent developments, and important context
4. Be concise but comprehensive

Always structure your response with:
- Overview
- Key Points
- Recent Developments (if applicable)
- Conclusion"""

    async def research(self, topic: str) -> str:
        """
        Research a topic and return detailed information.
        """
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=f"Please research and provide detailed information about: {topic}")
        ]

        response = await self.llm.ainvoke(messages)
        return response.content


class ResearchAgentExecutor(AgentExecutor):
    """
    A2A Agent Executor that bridges the A2A protocol with LangChain research logic.
    """

    def __init__(self):
        self.agent = ResearchAgentLogic()

    @override
    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """
        Execute the research agent for incoming messages.
        """
        # Extract the user's message text
        user_message = context.get_user_input()

        if not user_message:
            await event_queue.enqueue_event(
                new_agent_text_message("Please provide a topic to research.")
            )
            return

        # Perform research
        try:
            result = await self.agent.research(user_message)
            await event_queue.enqueue_event(new_agent_text_message(result))
        except Exception as e:
            await event_queue.enqueue_event(
                new_agent_text_message(f"Error during research: {str(e)}")
            )

    @override
    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Handle cancellation requests."""
        event_queue.enqueue_event(
            new_agent_text_message("Research task cancelled.")
        )


# Define the agent's skill
research_skill = AgentSkill(
    id="research_topic",
    name="Research Topics",
    description="Researches any topic and provides comprehensive, well-structured information including key facts, recent developments, and analysis.",
    tags=["research", "analysis", "information", "knowledge"],
    examples=[
        "Research quantum computing",
        "Tell me about artificial intelligence trends",
        "What are the latest developments in renewable energy?",
    ],
)

# Create the Agent Card
research_agent_card = AgentCard(
    name="Research Agent",
    description="An AI research assistant powered by LangChain and OpenAI that provides detailed, well-structured research on any topic.",
    url="http://localhost:9001/",
    version="1.0.0",
    defaultInputModes=["text"],
    defaultOutputModes=["text"],
    capabilities=AgentCapabilities(
        streaming=True,
        pushNotifications=False,
    ),
    skills=[research_skill],
)


def create_research_server():
    """
    Create and return the A2A server application for the Research Agent.
    """
    request_handler = DefaultRequestHandler(
        agent_executor=ResearchAgentExecutor(),
        task_store=InMemoryTaskStore(),
    )

    app_builder = A2AStarletteApplication(
        agent_card=research_agent_card,
        http_handler=request_handler,
    )

    return app_builder.build()


def run_research_agent(host: str = "0.0.0.0", port: int = 9001):
    """
    Run the Research Agent A2A server.
    """
    print(f"Starting Research Agent on http://{host}:{port}")
    print(f"Agent Card available at: http://{host}:{port}/.well-known/agent.json")

    app = create_research_server()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set")
        print("Please set it in your .env file or export it")
        exit(1)

    run_research_agent()
