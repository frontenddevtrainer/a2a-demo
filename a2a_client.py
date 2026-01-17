"""
A2A Client - Helper module for communicating with A2A-compliant agents.

This module provides utilities for discovering agents and sending messages
using the A2A protocol.
"""

import httpx
from uuid import uuid4
from typing import Any, AsyncGenerator
from dataclasses import dataclass

from a2a.client import A2AClient
from a2a.types import (
    MessageSendParams,
    SendMessageRequest,
    SendStreamingMessageRequest,
    AgentCard,
)


@dataclass
class AgentConnection:
    """Represents a connection to an A2A agent."""
    name: str
    url: str
    client: A2AClient
    agent_card: AgentCard


class A2AClientHelper:
    """
    Helper class for managing connections to multiple A2A agents.
    """

    def __init__(self):
        self.agents: dict[str, AgentConnection] = {}
        self._http_client: httpx.AsyncClient | None = None

    async def __aenter__(self):
        self._http_client = httpx.AsyncClient(timeout=120.0)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._http_client:
            await self._http_client.aclose()

    async def discover_agent(self, url: str, name: str | None = None) -> AgentConnection:
        """
        Discover an A2A agent by fetching its Agent Card.

        Args:
            url: Base URL of the agent (e.g., "http://localhost:9001")
            name: Optional name to reference this agent (defaults to agent's name from card)

        Returns:
            AgentConnection with the discovered agent details
        """
        if not self._http_client:
            raise RuntimeError("Client not initialized. Use 'async with' context manager.")

        # Get the agent card for metadata
        agent_card_url = f"{url.rstrip('/')}/.well-known/agent.json"
        response = await self._http_client.get(agent_card_url)
        agent_card_data = response.json()
        agent_card = AgentCard(**agent_card_data)

        # Create client with URL
        client = A2AClient(httpx_client=self._http_client, url=url)

        # Use provided name or agent's name from card
        agent_name = name or agent_card.name

        connection = AgentConnection(
            name=agent_name,
            url=url,
            client=client,
            agent_card=agent_card,
        )

        self.agents[agent_name] = connection
        return connection

    async def send_message(
        self,
        agent_name: str,
        message: str,
        context_id: str | None = None,
    ) -> str:
        """
        Send a message to an agent and get the response.

        Args:
            agent_name: Name of the agent to send to
            message: The message text to send
            context_id: Optional context ID for multi-turn conversations

        Returns:
            The agent's response text
        """
        if agent_name not in self.agents:
            raise ValueError(f"Agent '{agent_name}' not found. Discover it first.")

        connection = self.agents[agent_name]

        # Build message payload
        payload = {
            "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": message}],
                "messageId": uuid4().hex,
            },
        }

        if context_id:
            payload["contextId"] = context_id

        request = SendMessageRequest(id=uuid4().hex, params=MessageSendParams(**payload))
        response = await connection.client.send_message(request)

        # Extract response text
        result = response.model_dump(mode="json", exclude_none=True)

        # Handle different response structures
        if "result" in result:
            result_data = result["result"]

            # Check for task response
            if "status" in result_data and "message" in result_data["status"]:
                message_data = result_data["status"]["message"]
                if "parts" in message_data:
                    for part in message_data["parts"]:
                        if part.get("kind") == "text":
                            return part.get("text", "")

            # Check for direct message response
            if "parts" in result_data:
                for part in result_data["parts"]:
                    if part.get("kind") == "text":
                        return part.get("text", "")

        return str(result)

    async def send_message_streaming(
        self,
        agent_name: str,
        message: str,
        context_id: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """
        Send a message to an agent and stream the response.

        Args:
            agent_name: Name of the agent to send to
            message: The message text to send
            context_id: Optional context ID for multi-turn conversations

        Yields:
            Response text chunks as they arrive
        """
        if agent_name not in self.agents:
            raise ValueError(f"Agent '{agent_name}' not found. Discover it first.")

        connection = self.agents[agent_name]

        # Build message payload
        payload = {
            "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": message}],
                "messageId": uuid4().hex,
            },
        }

        if context_id:
            payload["contextId"] = context_id

        request = SendStreamingMessageRequest(id=uuid4().hex, params=MessageSendParams(**payload))
        stream = connection.client.send_message_streaming(request)

        async for chunk in stream:
            chunk_data = chunk.model_dump(mode="json", exclude_none=True)

            # Extract text from chunk
            if "result" in chunk_data:
                result = chunk_data["result"]
                if "parts" in result:
                    for part in result["parts"]:
                        if part.get("kind") == "text":
                            yield part.get("text", "")

    def get_agent_info(self, agent_name: str) -> dict[str, Any]:
        """
        Get information about a discovered agent.

        Args:
            agent_name: Name of the agent

        Returns:
            Dictionary with agent information
        """
        if agent_name not in self.agents:
            raise ValueError(f"Agent '{agent_name}' not found.")

        connection = self.agents[agent_name]
        card = connection.agent_card

        return {
            "name": card.name,
            "description": card.description,
            "url": connection.url,
            "version": card.version,
            "skills": [
                {
                    "id": skill.id,
                    "name": skill.name,
                    "description": skill.description,
                    "examples": skill.examples,
                }
                for skill in (card.skills or [])
            ],
        }

    def list_agents(self) -> list[str]:
        """
        List all discovered agents.

        Returns:
            List of agent names
        """
        return list(self.agents.keys())


async def quick_send(url: str, message: str) -> str:
    """
    Quick utility to send a single message to an agent.

    Args:
        url: Base URL of the agent
        message: Message to send

    Returns:
        Agent's response
    """
    async with A2AClientHelper() as client:
        await client.discover_agent(url, "agent")
        return await client.send_message("agent", message)
