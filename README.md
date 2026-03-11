# Personal Claude Assistant Agent

This repository contains a configurable personal assistant agent built on the latest Claude model family via Anthropic's API.

## What you get
- A production-ready Python agent script with:
  - Persistent memory
  - Config-driven model/temperature/max token settings
  - Safe defaults for personal assistant behavior
  - Optional tool support scaffolding
- A complete YAML config with all core parameters
- `.env` template for API keys and overrides

## Quick start
1. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set secrets:
   ```bash
   cp .env.example .env
   # then edit .env and add ANTHROPIC_API_KEY
   ```
4. Run the assistant:
   ```bash
   python personal_assistant_agent.py --config config/assistant_config.yaml
   ```

## Recommended model
The config defaults to `claude-sonnet-4-5`, a strong general-purpose Claude model suitable for personal assistant tasks. You can change this in `config/assistant_config.yaml`.

## Usage notes
- Type `exit` or `quit` to end the session.
- Type `reset` to clear conversation context for the current run.
- Memory is persisted to `data/memory.json` by default.

## Safety and behavior
The assistant is configured to:
- Prefer concise, practical help.
- Ask clarifying questions before making assumptions.
- Avoid hallucinating facts and state uncertainty clearly.
- Protect personal data and avoid unsafe guidance.

You can tune behavior in the `system_prompt`, `assistant_preferences`, and `safety` sections of the YAML config.
