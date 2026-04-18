"""Tool definitions for SuperAgentZero."""
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime

import requests
from bs4 import BeautifulSoup

try:
    from duckduckgo_search import DDGS
    _DDG_AVAILABLE = True
except ImportError:
    _DDG_AVAILABLE = False


# ── Tool implementations ──────────────────────────────────────────────────────

def web_search(query: str, max_results: int = 5) -> str:
    if not _DDG_AVAILABLE:
        return "[ERROR] duckduckgo_search not installed. Run: pip install duckduckgo-search"
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return "No results found."
        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. {r['title']}\n   {r['href']}\n   {r['body'][:200]}")
        return "\n\n".join(lines)
    except Exception as e:
        return f"[ERROR] Search failed: {e}"


def fetch_url(url: str) -> str:
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        return text[:3000]
    except Exception as e:
        return f"[ERROR] Fetch failed: {e}"


def run_python(code: str) -> str:
    """Execute Python code in a restricted subprocess."""
    # Basic safety: block dangerous imports
    blocked = ["os.system", "subprocess", "shutil.rmtree", "__import__('os').remove",
                "open('/", "open(\"/" ]
    for b in blocked:
        if b in code:
            return f"[BLOCKED] Dangerous pattern detected: {b}"
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=15,
        )
        out = result.stdout.strip()
        err = result.stderr.strip()
        if err:
            return f"STDOUT:\n{out}\nSTDERR:\n{err}" if out else f"[ERROR]\n{err}"
        return out or "(no output)"
    except subprocess.TimeoutExpired:
        return "[ERROR] Code execution timed out (15s limit)"
    except Exception as e:
        return f"[ERROR] {e}"


def read_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()[:4000]
    except Exception as e:
        return f"[ERROR] {e}"


def write_file(path: str, content: str) -> str:
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"File written: {path}"
    except Exception as e:
        return f"[ERROR] {e}"


def get_datetime() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ── Tool schema registry ──────────────────────────────────────────────────────

TOOL_SCHEMAS = [
    {
        "name": "web_search",
        "description": "Search the web for current information, news, facts, or any topic.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Number of results (default 5)", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_url",
        "description": "Fetch and read the content of a web page.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full URL to fetch"},
            },
            "required": ["url"],
        },
    },
    {
        "name": "run_python",
        "description": "Execute Python code and return the output. Use for calculations, data processing, or logic.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute"},
            },
            "required": ["code"],
        },
    },
    {
        "name": "read_file",
        "description": "Read the contents of a local file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to read"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a local file (creates directories as needed).",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to write"},
                "content": {"type": "string", "description": "Content to write"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "get_datetime",
        "description": "Get the current date and time.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
]

TOOL_MAP = {
    "web_search": lambda args: web_search(args["query"], args.get("max_results", 5)),
    "fetch_url": lambda args: fetch_url(args["url"]),
    "run_python": lambda args: run_python(args["code"]),
    "read_file": lambda args: read_file(args["path"]),
    "write_file": lambda args: write_file(args["path"], args["content"]),
    "get_datetime": lambda args: get_datetime(),
}


def execute_tool(name: str, args: dict) -> str:
    if name not in TOOL_MAP:
        return f"[ERROR] Unknown tool: {name}"
    try:
        return str(TOOL_MAP[name](args))
    except Exception as e:
        return f"[ERROR] Tool '{name}' raised: {e}\n{traceback.format_exc()}"
