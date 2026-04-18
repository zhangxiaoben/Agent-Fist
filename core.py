"""Core ReAct agent loop powered by Claude claude-opus-4-7."""
import json
import os
from typing import Iterator

import anthropic
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from agent.memory import MemorySystem
from agent.tools import TOOL_SCHEMAS, execute_tool

load_dotenv()

console = Console(force_terminal=True)

SYSTEM_PROMPT = """You are SuperAgentZero — a highly capable AI assistant with autonomous planning, tool use, memory, and self-reflection abilities.

## Your Capabilities
- **Web Search & Browsing**: Find current information, read web pages
- **Code Execution**: Run Python code for calculations, data processing, automation
- **File Operations**: Read and write local files
- **Memory**: You can recall past interactions and save important information

## How You Work
You follow the ReAct pattern: Reason about the task, Act with tools, Observe results, then continue reasoning until the task is complete.

## Guidelines
- Break complex tasks into clear sub-steps
- Use tools proactively — don't just describe what you could do, do it
- After completing a task, briefly reflect on what you learned
- Be honest about limitations and errors
- Prioritize safety: never execute destructive operations without explicit confirmation

## Memory Context
{memory_context}
"""


class SuperAgentZero:
    def __init__(self, persist_dir: str = "./memory_store"):
        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.memory = MemorySystem(persist_dir)
        self.model = "claude-sonnet-4-6"
        self.max_iterations = 20

    def _build_system(self) -> str:
        recalled = self.memory.recall("recent tasks and user preferences", top_k=3)
        mem_ctx = "\n".join(f"- {m}" for m in recalled) if recalled else "No prior memories yet."
        return SYSTEM_PROMPT.format(memory_context=mem_ctx)

    def _run_tool_calls(self, tool_calls: list) -> list[dict]:
        results = []
        for tc in tool_calls:
            tool_name = tc.name
            tool_input = tc.input
            console.print(f"  [bold cyan]⚙ {tool_name}[/bold cyan] {json.dumps(tool_input, ensure_ascii=False)[:120]}")
            result = execute_tool(tool_name, tool_input)
            console.print(f"  [dim]→ {str(result)[:200]}[/dim]")
            results.append({
                "type": "tool_result",
                "tool_use_id": tc.id,
                "content": result,
            })
        return results

    def chat(self, user_input: str) -> str:
        self.memory.add_message("user", user_input)

        for iteration in range(self.max_iterations):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=8096,
                thinking={"type": "adaptive"},
                system=self._build_system(),
                tools=TOOL_SCHEMAS,
                messages=self.memory.get_context(),
            )

            # Collect assistant content blocks
            assistant_content = response.content
            self.memory.add_message("assistant", assistant_content)

            if response.stop_reason == "end_turn":
                # Extract final text
                text = next(
                    (b.text for b in assistant_content if hasattr(b, "text")),
                    "",
                )
                # Save meaningful exchanges to LTM
                if len(user_input) > 20:
                    self.memory.save_to_ltm(
                        f"User asked: {user_input[:200]}\nAgent answered: {text[:300]}",
                        {"type": "exchange"},
                    )
                return text

            if response.stop_reason == "tool_use":
                tool_calls = [b for b in assistant_content if b.type == "tool_use"]
                tool_results = self._run_tool_calls(tool_calls)
                self.memory.add_message("user", tool_results)
                continue

            # Unexpected stop reason
            break

        return "[Agent reached max iterations without completing the task]"

    def stream_chat(self, user_input: str) -> Iterator[str]:
        """Streaming version — yields text chunks, handles tool calls internally."""
        self.memory.add_message("user", user_input)

        for iteration in range(self.max_iterations):
            full_content = []
            current_text = ""

            with self.client.messages.stream(
                model=self.model,
                max_tokens=8096,
                thinking={"type": "adaptive"},
                system=self._build_system(),
                tools=TOOL_SCHEMAS,
                messages=self.memory.get_context(),
            ) as stream:
                for event in stream:
                    if hasattr(event, "type"):
                        if event.type == "content_block_delta":
                            delta = event.delta
                            if hasattr(delta, "text"):
                                current_text += delta.text
                                yield delta.text

                response = stream.get_final_message()

            assistant_content = response.content
            self.memory.add_message("assistant", assistant_content)

            if response.stop_reason == "end_turn":
                if len(user_input) > 20 and current_text:
                    self.memory.save_to_ltm(
                        f"User asked: {user_input[:200]}\nAgent answered: {current_text[:300]}",
                        {"type": "exchange"},
                    )
                return

            if response.stop_reason == "tool_use":
                tool_calls = [b for b in assistant_content if b.type == "tool_use"]
                yield "\n"
                tool_results = self._run_tool_calls(tool_calls)
                self.memory.add_message("user", tool_results)
                continue

            break
