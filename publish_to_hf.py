"""Publish QuatSO4-QuantumAgent-25M to Hugging Face Hub and verify public round-trip loading."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
HF_DIR = ROOT / "hf_release" / "QuatSO4-QuantumAgent-25M"
REPO_ID = "makai891124/QuatSO4-QuantumAgent-25M"


def main() -> None:
    api = HfApi()
    who = api.whoami()
    print(f"[HF] Authenticated as: {who.get('name')} | target repo: {REPO_ID}", flush=True)

    required = [
        "config.json",
        "model.safetensors",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "configuration_quat_so4.py",
        "modeling_quat_so4.py",
        "qagent_tools.py",
        "agent_cli.py",
        "README.md",
    ]
    missing = [f for f in required if not (HF_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required HF release files in {HF_DIR}: {missing}")

    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True, private=False)
    print(f"[HF] Uploading folder {HF_DIR} -> https://huggingface.co/{REPO_ID} ...", flush=True)
    commit_info = api.upload_folder(
        folder_path=str(HF_DIR),
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Release QuatSO4-QuantumAgent-25M: native Lean-4-certified SO(4)+Matchgate+CPTP quantum-coupled agent",
        ignore_patterns=["__pycache__/*", "*.pyc"],
    )
    print(f"[HF] Upload complete! Commit URL: {commit_info.commit_url}", flush=True)

    # Verify public round-trip load directly from Hugging Face Hub!
    print(f"[HF] Verifying public round-trip AutoModelForCausalLM.from_pretrained('{REPO_ID}', trust_remote_code=True)...", flush=True)
    tok = AutoTokenizer.from_pretrained(REPO_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(REPO_ID, trust_remote_code=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    sys.path.insert(0, str(HF_DIR))
    from agent_cli import QuantumCoupledAgent

    agent = QuantumCoupledAgent(model=model, tokenizer=tok, device=device)
    sample = agent.chat("Simulate an exact 3-qubit GHZ state circuit and verify its norm and entanglement entropy.")
    print("[HF] Round-trip verification PASS! Live HF-loaded agent response:", flush=True)
    print(json.dumps(sample, ensure_ascii=False, indent=2), flush=True)
    assert sample["verified"] is True, "Round-trip HF agent did not emit a verified tool call!"


if __name__ == "__main__":
    main()
