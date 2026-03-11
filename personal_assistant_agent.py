#!/usr/bin/env python3
"""Config-driven personal assistant agent using Anthropic Claude."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

try:
    from anthropic import Anthropic
except ImportError as exc:  # Runtime dependency check
    raise SystemExit(
        "Missing dependency: anthropic. Run `pip install -r requirements.txt`."
    ) from exc


@dataclass
class AgentConfig:
    raw: dict[str, Any]

    @property
    def assistant_name(self) -> str:
        return self.raw.get("assistant", {}).get("name", "ClaudeAssistant")

    @property
    def model(self) -> str:
        return os.getenv("CLAUDE_MODEL") or self.raw["model"]["name"]

    @property
    def max_tokens(self) -> int:
        env = os.getenv("CLAUDE_MAX_TOKENS")
        return int(env) if env else int(self.raw["model"].get("max_tokens", 1200))

    @property
    def temperature(self) -> float:
        env = os.getenv("CLAUDE_TEMPERATURE")
        return float(env) if env else float(self.raw["model"].get("temperature", 0.4))

    @property
    def top_p(self) -> float:
        return float(self.raw["model"].get("top_p", 1.0))

    @property
    def stop_sequences(self) -> list[str]:
        return list(self.raw["model"].get("stop_sequences", []))

    @property
    def system_prompt(self) -> str:
        return str(self.raw.get("system_prompt", "You are a helpful assistant."))

    @property
    def stream(self) -> bool:
        return bool(self.raw.get("runtime", {}).get("stream", True))

    @property
    def max_history_turns(self) -> int:
        return int(self.raw.get("runtime", {}).get("max_history_turns", 24))

    @property
    def save_memory(self) -> bool:
        return bool(self.raw.get("runtime", {}).get("save_memory", True))

    @property
    def memory_file(self) -> Path:
        return Path(self.raw.get("runtime", {}).get("memory_file", "data/memory.json"))


def load_config(path: Path) -> AgentConfig:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return AgentConfig(raw=raw)


def load_memory(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_memory(path: Path, messages: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(messages, f, indent=2)


def trim_history(messages: list[dict[str, str]], max_turns: int) -> list[dict[str, str]]:
    max_messages = max_turns * 2
    if len(messages) <= max_messages:
        return messages
    return messages[-max_messages:]


def print_streamed_response(client: Anthropic, params: dict[str, Any]) -> str:
    full_text: list[str] = []
    with client.messages.stream(**params) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
            full_text.append(text)
    print()
    return "".join(full_text)


def get_response_text(client: Anthropic, params: dict[str, Any]) -> str:
    message = client.messages.create(**params)
    chunks: list[str] = []
    for block in message.content:
        if getattr(block, "type", None) == "text":
            chunks.append(block.text)
    return "\n".join(chunks)


def run_chat(config: AgentConfig) -> None:
    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("ANTHROPIC_API_KEY is missing. Add it to .env or your environment.")

    client = Anthropic(api_key=api_key)
    messages: list[dict[str, str]] = load_memory(config.memory_file) if config.save_memory else []
    messages = trim_history(messages, config.max_history_turns)

    print(f"\n{config.assistant_name} ready. Type 'exit' to quit, 'reset' to clear session history.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input.lower() == "reset":
            messages = []
            if config.save_memory:
                save_memory(config.memory_file, messages)
            print("Session history cleared.")
            continue

        messages.append({"role": "user", "content": user_input})
        messages = trim_history(messages, config.max_history_turns)

        request_params: dict[str, Any] = {
            "model": config.model,
            "system": config.system_prompt,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "stop_sequences": config.stop_sequences,
            "messages": messages,
        }

        print(f"{config.assistant_name}: ", end="", flush=True)
        if config.stream:
            assistant_text = print_streamed_response(client, request_params)
        else:
            assistant_text = get_response_text(client, request_params)
            print(assistant_text)

        messages.append({"role": "assistant", "content": assistant_text})
        messages = trim_history(messages, config.max_history_turns)

        if config.save_memory:
            save_memory(config.memory_file, messages)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a personal Claude assistant agent.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/assistant_config.yaml"),
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_chat(config)


if __name__ == "__main__":
    main()
