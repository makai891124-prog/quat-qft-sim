"""Standalone Interactive CLI & Agent Runtime for QuatSO4-QuantumAgent-350M (Phase-VI v2).

Supports:
  - Interactive EN/ZH closed-loop scientific & mathematical tool execution
    (<|tool_call|> -> deterministic exact verifier -> <|tool_result|> -> <|verified|>)
  - 7 built-in exact verifiers (qsv_simulate, qec513_verify, a5_word_reduce,
    so4_group_eval, clifford_t_bloch, matchgate_lightcone, python_math_verify)
  - Optional algebraic Cl(2d) Matchgate inference folding (zero extra inference FLOPs)
  - Optional Subspace-Orthogonal Modular Q-EvoEngine v2 continual learning hooks
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from qagent_tools_v5 import execute_tool_call, parse_tool_call

DEFAULT_SYSTEM_PROMPT = (
    "You are QuatSO4-QuantumAgent-350M, a quantum-coupled scientific and mathematical AI agent. "
    "For exact quantum simulation, QEC, Lie group algebra, Matchgate evolution, or mathematical verification, "
    "emit a single JSON call inside <|tool_call|>...</|/tool_call|> and report the exact verified result "
    "from <|tool_result|>...</|/tool_result|> followed by <|verified|>."
)


class QuantumCoupledAgentV6:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str = "cuda",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        fold_matchgate: bool = True,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.system_prompt = system_prompt
        if fold_matchgate and hasattr(self.model, "fold_matchgate_for_inference"):
            self.model.fold_matchgate_for_inference()

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str,
        device: str | None = None,
        fold_matchgate: bool = True,
    ) -> "QuantumCoupledAgentV6":
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(repo_or_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(repo_or_dir, trust_remote_code=True).to(dev)
        model.eval()
        return cls(model=model, tokenizer=tok, device=dev, fold_matchgate=fold_matchgate)

    @torch.no_grad()
    def chat(
        self,
        user_prompt: str,
        max_new_tokens: int = 280,
        temperature: float = 0.0,
        max_tool_rounds: int = 2,
    ) -> Dict[str, Any]:
        self.model.eval()
        prompt = f"<|system|>\n{self.system_prompt}\n<|user|>\n{user_prompt}\n<|assistant|>\n"
        cur = prompt
        tool_events: List[Dict[str, Any]] = []

        close_tc_ids = self.tokenizer.encode("<|/tool_call|>", add_special_tokens=False)
        close_tc_id = close_tc_ids[0] if len(close_tc_ids) == 1 else None

        for r in range(max_tool_rounds + 1):
            ids = torch.tensor([self.tokenizer.encode(cur, add_special_tokens=False)], dtype=torch.long, device=self.device)
            eos_ids: Any = self.tokenizer.eos_token_id
            if close_tc_id is not None and r < max_tool_rounds:
                eos_ids = [self.tokenizer.eos_token_id, close_tc_id]
            gen_kwargs: Dict[str, Any] = {
                "input_ids": ids,
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0.0,
                "eos_token_id": eos_ids,
                "pad_token_id": self.tokenizer.pad_token_id,
                "use_cache": True,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.9

            if self.device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = self.model.generate(**gen_kwargs)
            else:
                out = self.model.generate(**gen_kwargs)
            gen_txt = self.tokenizer.decode(out[0, ids.shape[1] :].tolist(), skip_special_tokens=False)
            if "<|eos|>" in gen_txt:
                gen_txt = gen_txt.split("<|eos|>", 1)[0]

            if "<|/tool_call|>" in gen_txt and r < max_tool_rounds:
                prefix = gen_txt.split("<|/tool_call|>", 1)[0] + "<|/tool_call|>"
                call_obj = parse_tool_call(prefix)
                if call_obj is not None:
                    res = execute_tool_call(call_obj)
                    tool_events.append({"call": call_obj, "result": res})
                    res_json = json.dumps(res, ensure_ascii=False, separators=(",", ":"))
                    cur = cur + prefix + f"\n<|tool_result|>{res_json}<|/tool_result|>\n"
                    continue
            cur = cur + gen_txt
            break

        cptp_stats = self.model.get_cptp_stats() if hasattr(self.model, "get_cptp_stats") else {}
        return {
            "user": user_prompt,
            "response": cur[len(prompt) :],
            "tool_events": tool_events,
            "verified": bool(tool_events and all(ev["result"].get("verified") for ev in tool_events)),
            "cptp_stats": cptp_stats,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="QuatSO4-QuantumAgent-350M CLI")
    ap.add_argument("--model", type=str, default=str(THIS_DIR))
    ap.add_argument("--prompt", type=str, default="")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    agent = QuantumCoupledAgentV6.from_pretrained(args.model, device=args.device)
    if args.prompt:
        print(json.dumps(agent.chat(args.prompt), indent=2, ensure_ascii=False))
        return

    print("QuatSO4-QuantumAgent-350M Interactive CLI (type 'exit' to quit)")
    while True:
        try:
            q = input("\nYou> ").strip()
        except EOFError:
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        out = agent.chat(q)
        print(f"\nAgent> {out['response']}")
        if out["cptp_stats"]:
            print(f"[CPTP] {out['cptp_stats']}")


if __name__ == "__main__":
    main()
