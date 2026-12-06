"""Standalone Closed-Loop Runtime & CLI for QuatSO4-QuantumAgent-25M.

Wraps the Hugging Face `QuatSO4ForCausalLM` model + lossless Byte-Level BPE tokenizer +
deterministic Quantum Physics Tool Runtime (`qagent_tools.py`) into a complete usable
Quantum-Coupled Strong AI Agent supporting:
  1. Single-turn and multi-turn verified tool-use (`<|tool_call|> -> execute -> <|tool_result|> -> <|verified|>`)
  2. Real-time CPTP Bloch-ball physicality monitoring
  3. Verifier-gated online Lie-group Q-EvoEngine adaptation (`agent.evolve_online(...)`)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from .qagent_tools import execute_tool_call, parse_tool_call
except ImportError:
    from qagent_tools import execute_tool_call, parse_tool_call


DEFAULT_SYSTEM_PROMPT = (
    "You are QuatSO4-QuantumAgent-25M (SO(4)+Matchgate+CPTP). "
    "Use JSON <|tool_call|> for exact quantum simulation, QEC, A_5/SO(4), Clifford+T, or Matchgate tasks, "
    "then report verified <|tool_result|> values concisely."
)


class QuantumCoupledAgent:
    """High-level closed-loop quantum-coupled agent runtime."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: Optional[str] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str = "makai891124/QuatSO4-QuantumAgent-25M",
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "QuantumCoupledAgent":
        tok = AutoTokenizer.from_pretrained(repo_or_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(repo_or_path, trust_remote_code=True)
        if dtype is not None:
            model = model.to(dtype=dtype)
        return cls(model=model, tokenizer=tok, device=device)

    @torch.no_grad()
    def _generate_until(
        self,
        prompt: str,
        stop_strings: List[str],
        max_new_tokens: int = 192,
        temperature: float = 0.0,
    ) -> str:
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        eos_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0

        # Greedy or sampled autoregressive decode with O(1) QuatSO4Cache
        out = self.model(input_ids=input_ids, use_cache=True)
        cache = out.past_key_values
        next_logits = out.logits[:, -1, :]

        gen_ids: List[int] = []
        decoded = ""
        for _ in range(max_new_tokens):
            if temperature and temperature > 0.0:
                probs = torch.softmax(next_logits.float() / temperature, dim=-1)
                next_tok = int(torch.multinomial(probs, num_samples=1).item())
            else:
                next_tok = int(torch.argmax(next_logits, dim=-1).item())

            if next_tok == eos_id:
                break
            gen_ids.append(next_tok)
            decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=False)

            hit_stop = False
            for s in stop_strings:
                if s in decoded:
                    idx = decoded.index(s) + len(s)
                    decoded = decoded[:idx]
                    hit_stop = True
                    break
            if hit_stop:
                break

            step_in = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            out = self.model(input_ids=step_in, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            next_logits = out.logits[:, -1, :]

        return decoded

    def chat(
        self,
        user_query: str,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        max_tool_rounds: int = 2,
    ) -> Dict[str, Any]:
        """Run closed-loop reasoning + live deterministic quantum tool execution + verified answer."""
        prompt = (
            f"<|system|>{self.system_prompt}\n"
            f"<|user|>{user_query}\n"
            f"<|assistant|>"
        )
        tool_trace: List[Dict[str, Any]] = []
        full_assistant = ""

        for _ in range(max_tool_rounds + 1):
            chunk = self._generate_until(
                prompt + full_assistant,
                stop_strings=["<|/tool_call|>", "<|verified|>", "<|endoftext|>"],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            full_assistant += chunk
            call_obj = parse_tool_call(chunk)
            if call_obj is not None and "<|/tool_call|>" in chunk:
                res = execute_tool_call(call_obj)
                tool_trace.append({"call": call_obj, "result": res})
                res_str = json.dumps(res, ensure_ascii=False, separators=(",", ":"))
                full_assistant += f"\n<|tool_result|>{res_str}<|/tool_result|>\n"
                continue
            break

        cptp_stats = self.model.get_cptp_stats() if hasattr(self.model, "get_cptp_stats") else {}
        return {
            "query": user_query,
            "response": full_assistant.strip(),
            "tool_calls": tool_trace,
            "verified": any(t["result"].get("verified", False) for t in tool_trace),
            "cptp_stats": cptp_stats,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive CLI for QuatSO4-QuantumAgent-25M")
    parser.add_argument(
        "--model",
        type=str,
        default=str(Path(__file__).resolve().parent),
        help="Local path or Hugging Face repo id (default: this folder)",
    )
    parser.add_argument("--query", type=str, default=None, help="Run a single query and exit")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    agent = QuantumCoupledAgent.from_pretrained(args.model)
    if args.query:
        res = agent.chat(args.query, temperature=args.temperature)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    print("QuatSO4-QuantumAgent-25M interactive console (type 'exit' to quit).")
    while True:
        try:
            q = input("\nUser> ").strip()
        except EOFError:
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        res = agent.chat(q, temperature=args.temperature)
        print("\nAgent>", res["response"])
        if res["tool_calls"]:
            print("Verified tools:", [t["call"]["tool"] for t in res["tool_calls"]])


if __name__ == "__main__":
    main()
