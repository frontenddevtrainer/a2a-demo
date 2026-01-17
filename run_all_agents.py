"""
Helper script to run all A2A agents in separate processes.
This is useful for development and testing.
"""

import subprocess
import sys
import os
import signal
import time
from dotenv import load_dotenv

load_dotenv()

AGENTS = [
    ("Research Agent", "agents/research_agent.py", 9001),
    ("Summary Agent", "agents/summary_agent.py", 9002),
    ("Writer Agent", "agents/writer_agent.py", 9003),
]

processes = []


def cleanup(signum=None, frame=None):
    """Cleanup all agent processes on exit."""
    print("\n\nShutting down all agents...")
    for name, proc in processes:
        print(f"  Stopping {name}...")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    print("All agents stopped.")
    sys.exit(0)


def main():
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set")
        print("Please set it in your .env file or export it")
        sys.exit(1)

    # Register signal handlers
    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    print("=" * 60)
    print("Starting All A2A Agents")
    print("=" * 60)

    # Start each agent
    for name, script, port in AGENTS:
        print(f"\nStarting {name} on port {port}...")
        proc = subprocess.Popen(
            [sys.executable, script],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            env=os.environ.copy(),
        )
        processes.append((name, proc))
        time.sleep(1)  # Give each agent time to start

    print("\n" + "=" * 60)
    print("All agents running!")
    print("=" * 60)
    print("\nAgent URLs:")
    for name, script, port in AGENTS:
        print(f"  {name}: http://localhost:{port}")
        print(f"    Agent Card: http://localhost:{port}/.well-known/agent.json")

    print("\nPress Ctrl+C to stop all agents")
    print("\nIn another terminal, run:")
    print("  python orchestrator.py")

    # Wait for processes
    try:
        while True:
            # Check if any process has died
            for name, proc in processes:
                if proc.poll() is not None:
                    print(f"\n[WARNING] {name} has stopped unexpectedly")
            time.sleep(1)
    except KeyboardInterrupt:
        cleanup()


if __name__ == "__main__":
    main()
