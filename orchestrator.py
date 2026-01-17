"""
A2A Agent Orchestrator Demo

This script demonstrates multi-agent collaboration using the A2A protocol.
It orchestrates three LangChain-powered agents:
1. Research Agent - Researches topics
2. Summary Agent - Summarizes content
3. Writer Agent - Creates polished content

The orchestrator shows how agents can communicate through A2A to complete
complex tasks that require multiple specialized capabilities.
"""

import asyncio
import os
import sys
from dotenv import load_dotenv

from a2a_client import A2AClientHelper


# Agent URLs
RESEARCH_AGENT_URL = "http://localhost:9001"
SUMMARY_AGENT_URL = "http://localhost:9002"
WRITER_AGENT_URL = "http://localhost:9003"


async def discover_agents(client: A2AClientHelper) -> bool:
    """
    Discover and connect to all agents.
    Returns True if all agents are available.
    """
    agents_to_discover = [
        (RESEARCH_AGENT_URL, "Research Agent"),
        (SUMMARY_AGENT_URL, "Summary Agent"),
        (WRITER_AGENT_URL, "Writer Agent"),
    ]

    print("\n" + "=" * 60)
    print("DISCOVERING AGENTS")
    print("=" * 60)

    all_discovered = True
    for url, name in agents_to_discover:
        try:
            connection = await client.discover_agent(url, name)
            info = client.get_agent_info(name)
            print(f"\n[OK] {name}")
            print(f"    URL: {url}")
            print(f"    Description: {info['description'][:60]}...")
            print(f"    Skills: {[s['name'] for s in info['skills']]}")
        except Exception as e:
            print(f"\n[ERROR] {name} at {url}")
            print(f"    Error: {e}")
            all_discovered = False

    return all_discovered


async def run_research_pipeline(client: A2AClientHelper, topic: str) -> dict:
    """
    Run a complete research pipeline across multiple agents.

    Pipeline:
    1. Research Agent researches the topic
    2. Summary Agent summarizes the research
    3. Writer Agent creates a polished article

    Returns dict with results from each stage.
    """
    results = {}

    print("\n" + "=" * 60)
    print(f"RESEARCH PIPELINE: {topic}")
    print("=" * 60)

    # Step 1: Research
    print("\n[STEP 1] Sending topic to Research Agent...")
    print("-" * 40)
    try:
        research_result = await client.send_message(
            "Research Agent",
            f"Please research this topic thoroughly: {topic}"
        )
        results["research"] = research_result
        print(f"Research completed ({len(research_result)} characters)")
        print("\nResearch Preview:")
        print(research_result[:500] + "..." if len(research_result) > 500 else research_result)
    except Exception as e:
        print(f"Error: {e}")
        results["research"] = f"Error: {e}"
        return results

    # Step 2: Summarize
    print("\n[STEP 2] Sending research to Summary Agent...")
    print("-" * 40)
    try:
        summary_result = await client.send_message(
            "Summary Agent",
            f"Please summarize this research:\n\n{research_result}"
        )
        results["summary"] = summary_result
        print(f"Summary completed ({len(summary_result)} characters)")
        print("\nSummary:")
        print(summary_result)
    except Exception as e:
        print(f"Error: {e}")
        results["summary"] = f"Error: {e}"
        return results

    # Step 3: Write Article
    print("\n[STEP 3] Sending to Writer Agent for final article...")
    print("-" * 40)
    try:
        write_prompt = f"""Based on the following research and summary, please write an engaging
blog post about {topic}.

RESEARCH:
{research_result}

SUMMARY:
{summary_result}

Please create a well-structured, engaging blog post that would appeal to a general audience
interested in technology and science."""

        article_result = await client.send_message("Writer Agent", write_prompt)
        results["article"] = article_result
        print(f"Article completed ({len(article_result)} characters)")
        print("\nFinal Article:")
        print("=" * 40)
        print(article_result)
    except Exception as e:
        print(f"Error: {e}")
        results["article"] = f"Error: {e}"

    return results


async def interactive_agent_chat(client: A2AClientHelper):
    """
    Interactive mode for chatting with individual agents.
    """
    print("\n" + "=" * 60)
    print("INTERACTIVE AGENT CHAT")
    print("=" * 60)
    print("\nAvailable agents:")
    for i, agent in enumerate(client.list_agents(), 1):
        print(f"  {i}. {agent}")
    print("\nCommands:")
    print("  'switch' - Switch to a different agent")
    print("  'list'   - List all agents")
    print("  'info'   - Show current agent info")
    print("  'quit'   - Exit interactive mode")

    current_agent = client.list_agents()[0] if client.list_agents() else None

    while True:
        print(f"\n[{current_agent}]")
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "quit":
            break
        elif user_input.lower() == "switch":
            print("\nSelect agent:")
            for i, agent in enumerate(client.list_agents(), 1):
                print(f"  {i}. {agent}")
            try:
                selection = int(input("Enter number: ")) - 1
                agents = client.list_agents()
                if 0 <= selection < len(agents):
                    current_agent = agents[selection]
                    print(f"Switched to {current_agent}")
            except (ValueError, IndexError):
                print("Invalid selection")
            continue
        elif user_input.lower() == "list":
            print("\nAvailable agents:")
            for agent in client.list_agents():
                print(f"  - {agent}")
            continue
        elif user_input.lower() == "info":
            if current_agent:
                info = client.get_agent_info(current_agent)
                print(f"\n{info['name']}")
                print(f"Description: {info['description']}")
                print(f"Skills: {[s['name'] for s in info['skills']]}")
            continue

        # Send message to current agent
        if current_agent:
            try:
                print("\nAgent: ", end="", flush=True)
                response = await client.send_message(current_agent, user_input)
                print(response)
            except Exception as e:
                print(f"Error: {e}")


async def demo_agent_discovery(client: A2AClientHelper):
    """
    Demonstrate A2A agent discovery capabilities.
    """
    print("\n" + "=" * 60)
    print("A2A AGENT DISCOVERY DEMO")
    print("=" * 60)

    for agent_name in client.list_agents():
        info = client.get_agent_info(agent_name)
        print(f"\n{'=' * 40}")
        print(f"AGENT: {info['name']}")
        print(f"{'=' * 40}")
        print(f"URL: {info['url']}")
        print(f"Version: {info['version']}")
        print(f"Description: {info['description']}")
        print(f"\nSkills:")
        for skill in info['skills']:
            print(f"  - {skill['name']}: {skill['description'][:60]}...")
            if skill['examples']:
                print(f"    Examples: {skill['examples'][:2]}")


async def main():
    """
    Main entry point for the A2A demo.
    """
    load_dotenv()

    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set")
        print("Please set it in your .env file or export it")
        sys.exit(1)

    print("=" * 60)
    print("A2A PROTOCOL DEMO - LangChain Agents with OpenAI")
    print("=" * 60)
    print("\nThis demo shows agents communicating via Google's A2A protocol.")
    print("Make sure all agent servers are running before proceeding.")
    print("\nStart agents in separate terminals:")
    print("  Terminal 1: python agents/research_agent.py")
    print("  Terminal 2: python agents/summary_agent.py")
    print("  Terminal 3: python agents/writer_agent.py")

    input("\nPress Enter when agents are ready...")

    async with A2AClientHelper() as client:
        # Discover agents
        if not await discover_agents(client):
            print("\n[WARNING] Some agents not available.")

        while True:
            print("\n" + "=" * 60)
            print("MAIN MENU")
            print("=" * 60)
            print("\n1. Run Research Pipeline (topic -> research -> summary -> article)")
            print("2. Interactive Agent Chat")
            print("3. Show Agent Discovery Info")
            print("4. Quick Test (single message to each agent)")
            print("5. Exit")

            choice = input("\nSelect option (1-5): ").strip()

            if choice == "1":
                topic = input("\nEnter topic to research: ").strip()
                if topic:
                    results = await run_research_pipeline(client, topic)
                    print("\n" + "=" * 60)
                    print("PIPELINE COMPLETE")
                    print("=" * 60)

            elif choice == "2":
                await interactive_agent_chat(client)

            elif choice == "3":
                await demo_agent_discovery(client)

            elif choice == "4":
                print("\n[Quick Test] Sending test messages to all agents...")
                for agent_name in client.list_agents():
                    try:
                        print(f"\n{agent_name}:")
                        response = await client.send_message(
                            agent_name,
                            "Hello! Please briefly describe what you can do."
                        )
                        print(f"  {response[:200]}...")
                    except Exception as e:
                        print(f"  Error: {e}")

            elif choice == "5":
                print("\nGoodbye!")
                break

            else:
                print("Invalid option. Please select 1-5.")


if __name__ == "__main__":
    asyncio.run(main())
