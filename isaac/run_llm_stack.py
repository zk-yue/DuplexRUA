"""Run an LLM tool-calling agent against the live EEF-pose robot control server."""

from __future__ import annotations

import argparse
import json
import sys

from isaac.control.llm_agent import LlmAgentConfig, LlmStackAgent
from isaac.control.protocol import EefPoseClient


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--server", default="http://127.0.0.1:8765", help="Running EEF control server URL")
    parser.add_argument(
        "--provider",
        choices=("openai", "gemini"),
        default="openai",
        help="LLM API protocol (openai-compatible or gemini)",
    )
    parser.add_argument("--model", default="", help="Model name (defaults from env or provider default)")
    parser.add_argument("--base-url", default="", help="Optional API base URL override")
    parser.add_argument("--api-key", default="", help="Optional API key (defaults from env)")
    parser.add_argument("--vision", action="store_true", help="Attach live D435 RGB image to LLM prompt")
    parser.add_argument("--max-turns", type=int, default=32, help="Maximum LLM turns (default 32)")
    parser.add_argument(
        "--instruction",
        type=str,
        default=None,
        help="Optional instruction to reset the scene with before running the LLM",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional reset seed")
    args = parser.parse_args()

    client = EefPoseClient(args.server)
    if args.instruction is not None or args.seed is not None:
        state = client.reset_scene(instruction=args.instruction, seed=args.seed)
        print(f"[LLM-STACK] Reset scene: {state['task']['instruction']}", flush=True)

    def _log_event(ev: dict):
        kind = ev.get("type")
        if kind == "tool_call":
            print(
                f"[Turn {ev['turn']}] CALL {ev['name']}({json.dumps(ev['arguments'], ensure_ascii=False)})",
                flush=True,
            )
        elif kind == "tool_result":
            task = (ev.get("result") or {}).get("task") or {}
            print(
                f"[Turn {ev['turn']}] RESP {ev['name']} -> "
                f"stage1={task.get('stage1_stacked')} stage2={task.get('stage2_stacked')} "
                f"completed={task.get('task_completed')}",
                flush=True,
            )
        elif kind == "assistant":
            print(f"[Turn {ev['turn']}] LLM: {ev['content']}", flush=True)

    cfg = LlmAgentConfig(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        include_vision=args.vision,
        max_turns=args.max_turns,
    )
    agent = LlmStackAgent(client, cfg, on_event=_log_event)
    result = agent.run()
    print(
        json.dumps(
            {
                "success": result.success,
                "turns": result.turns,
                "tool_calls": result.tool_calls,
                "final_message": result.final_message,
                "task": result.final_state.get("task", {}),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
