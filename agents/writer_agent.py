"""
Writer Agent - An A2A-compliant agent built with LangChain and OpenAI.

This agent takes research and summaries to create polished written content.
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


class WriterAgentLogic:
    """
    Core writer agent logic using LangChain and OpenAI.
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.8,  # Higher temperature for more creative writing
            api_key=os.environ.get("OPENAI_API_KEY"),
        )

        self.system_prompt = """You are an expert content writer and editor. Your task is to:
1. Transform research and information into engaging, well-written content
2. Adapt your writing style to the requested format (article, blog post, report, etc.)
3. Ensure clarity, flow, and readability
4. Add compelling introductions and conclusions

Your writing should be:
- Engaging and reader-friendly
- Well-structured with clear sections
- Informative yet accessible
- Professional but not dry"""

    async def write(self, content_request: str) -> str:
        """
        Create written content based on the request.
        """
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=content_request)
        ]

        response = await self.llm.ainvoke(messages)
        return response.content


class WriterAgentExecutor(AgentExecutor):
    """
    A2A Agent Executor that bridges the A2A protocol with LangChain writer logic.
    """

    def __init__(self):
        self.agent = WriterAgentLogic()

    @override
    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """
        Execute the writer agent for incoming messages.
        """
        # Extract the user's message text
        user_message = context.get_user_input()

        if not user_message:
            await event_queue.enqueue_event(
                new_agent_text_message("Please provide content or a topic to write about.")
            )
            return

        # Perform writing
        try:
            result = await self.agent.write(user_message)
            await event_queue.enqueue_event(new_agent_text_message(result))
        except Exception as e:
            await event_queue.enqueue_event(
                new_agent_text_message(f"Error during writing: {str(e)}")
            )

    @override
    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Handle cancellation requests."""
        event_queue.enqueue_event(
            new_agent_text_message("Writing task cancelled.")
        )


# Define the agent's skill
writer_skill = AgentSkill(
    id="write_content",
    name="Write Content",
    description="Transforms research, summaries, or topics into polished, engaging written content in various formats.",
    tags=["writing", "content", "article", "blog", "report"],
    examples=[
        "Write a blog post about this topic",
        "Create an article from this research",
        "Transform this information into an engaging piece",
    ],
)

# Create the Agent Card
writer_agent_card = AgentCard(
    name="Writer Agent",
    description="An AI content writer powered by LangChain and OpenAI that creates polished, engaging content from research and summaries.",
    url="http://localhost:9003/",
    version="1.0.0",
    defaultInputModes=["text"],
    defaultOutputModes=["text"],
    capabilities=AgentCapabilities(
        streaming=True,
        pushNotifications=False,
    ),
    skills=[writer_skill],
)


def create_writer_server():
    """
    Create and return the A2A server application for the Writer Agent.
    """
    request_handler = DefaultRequestHandler(
        agent_executor=WriterAgentExecutor(),
        task_store=InMemoryTaskStore(),
    )

    app_builder = A2AStarletteApplication(
        agent_card=writer_agent_card,
        http_handler=request_handler,
    )

    return app_builder.build()


def run_writer_agent(host: str = "0.0.0.0", port: int = 9003):
    """
    Run the Writer Agent A2A server.
    """
    print(f"Starting Writer Agent on http://{host}:{port}")
    print(f"Agent Card available at: http://{host}:{port}/.well-known/agent.json")

    app = create_writer_server()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set")
        print("Please set it in your .env file or export it")
        exit(1)

    run_writer_agent()
