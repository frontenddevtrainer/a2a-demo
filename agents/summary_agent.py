"""
Summary Agent - An A2A-compliant agent built with LangChain and OpenAI.

This agent takes text and creates concise summaries with key takeaways.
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


class SummaryAgentLogic:
    """
    Core summary agent logic using LangChain and OpenAI.
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.3,  # Lower temperature for more consistent summaries
            api_key=os.environ.get("OPENAI_API_KEY"),
        )

        self.system_prompt = """You are an expert summarization assistant. Your task is to:
1. Create clear, concise summaries of the provided text
2. Extract the most important points and key takeaways
3. Maintain accuracy while reducing length
4. Organize information logically

Always structure your summary with:
- Brief Summary (2-3 sentences)
- Key Takeaways (bullet points)
- Action Items or Recommendations (if applicable)"""

    async def summarize(self, text: str) -> str:
        """
        Summarize the provided text.
        """
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=f"Please summarize the following text:\n\n{text}")
        ]

        response = await self.llm.ainvoke(messages)
        return response.content


class SummaryAgentExecutor(AgentExecutor):
    """
    A2A Agent Executor that bridges the A2A protocol with LangChain summary logic.
    """

    def __init__(self):
        self.agent = SummaryAgentLogic()

    @override
    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """
        Execute the summary agent for incoming messages.
        """
        # Extract the user's message text
        user_message = context.get_user_input()

        if not user_message:
            await event_queue.enqueue_event(
                new_agent_text_message("Please provide text to summarize.")
            )
            return

        # Perform summarization
        try:
            result = await self.agent.summarize(user_message)
            await event_queue.enqueue_event(new_agent_text_message(result))
        except Exception as e:
            await event_queue.enqueue_event(
                new_agent_text_message(f"Error during summarization: {str(e)}")
            )

    @override
    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Handle cancellation requests."""
        event_queue.enqueue_event(
            new_agent_text_message("Summary task cancelled.")
        )


# Define the agent's skill
summary_skill = AgentSkill(
    id="summarize_text",
    name="Summarize Text",
    description="Takes any text and creates a concise summary with key takeaways and action items.",
    tags=["summary", "summarize", "condensing", "key points"],
    examples=[
        "Summarize this article",
        "Give me the key points from this text",
        "Create a brief summary of this document",
    ],
)

# Create the Agent Card
summary_agent_card = AgentCard(
    name="Summary Agent",
    description="An AI summarization assistant powered by LangChain and OpenAI that creates concise summaries with key takeaways.",
    url="http://localhost:9002/",
    version="1.0.0",
    defaultInputModes=["text"],
    defaultOutputModes=["text"],
    capabilities=AgentCapabilities(
        streaming=True,
        pushNotifications=False,
    ),
    skills=[summary_skill],
)


def create_summary_server():
    """
    Create and return the A2A server application for the Summary Agent.
    """
    request_handler = DefaultRequestHandler(
        agent_executor=SummaryAgentExecutor(),
        task_store=InMemoryTaskStore(),
    )

    app_builder = A2AStarletteApplication(
        agent_card=summary_agent_card,
        http_handler=request_handler,
    )

    return app_builder.build()


def run_summary_agent(host: str = "0.0.0.0", port: int = 9002):
    """
    Run the Summary Agent A2A server.
    """
    print(f"Starting Summary Agent on http://{host}:{port}")
    print(f"Agent Card available at: http://{host}:{port}/.well-known/agent.json")

    app = create_summary_server()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set")
        print("Please set it in your .env file or export it")
        exit(1)

    run_summary_agent()
