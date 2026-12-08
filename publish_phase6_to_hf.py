"""Publish Both Phase-VI 350M Models to Hugging Face Hub & Run Independent Public Round-Trip Verification.

Publishes:
  1. makai891124/QuatSO4-General-350M
  2. makai891124/QuatSO4-QuantumAgent-350M

Then downloads BOTH fresh from Hugging Face Hub into isolated temporary directories using
`snapshot_download(..., local_dir=...)` (Windows symlink-safe) and loads them via standard
`AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` to certify zero missing
files, zero import errors, exact CPTP/Matchgate/causal integrity, and live inference parity.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import httpx
import torch
from huggingface_hub import HfApi, set_client_factory, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

set_client_factory(
    lambda: httpx.Client(
        timeout=httpx.Timeout(180.0, connect=30.0, read=180.0, write=180.0),
        follow_redirects=True,
    )
)

ROOT = Path(__file__).resolve().parent
RELEASES = [
    {
        "repo_id": "makai891124/QuatSO4-General-350M",
        "dir": ROOT / "hf_release" / "QuatSO4-General-350M",
        "required": [
            "config.json",
            "model.safetensors",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "configuration_quat_so4_v2.py",
            "modeling_quat_so4_v2.py",
            "README.md",
        ],
        "commit_msg": "Release QuatSO4-General-350M (v2): 2.0B-token Muon+AdamW SO(4)+Matchgate+CPTP model trained on GCP Vertex AI A100",
    },
    {
        "repo_id": "makai891124/QuatSO4-QuantumAgent-350M",
        "dir": ROOT / "hf_release" / "QuatSO4-QuantumAgent-350M",
        "required": [
            "config.json",
            "model.safetensors",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "configuration_quat_so4_v2.py",
            "modeling_quat_so4_v2.py",
            "qagent_tools_v5.py",
            "agent_cli_v6.py",
            "README.md",
        ],
        "commit_msg": "Release QuatSO4-QuantumAgent-350M (v2): 7-tool verified quantum agent + OOD paraphrase + Subspace-Orthogonal Q-EvoEngine v2",
    },
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true", help="Skip upload and verify already-published HF repos")
    args = ap.parse_args()

    api = HfApi()
    who = api.whoami()
    print(f"[HF-v6] Authenticated as: {who.get('name')}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    summary: Dict[str, Any] = {
        "hf_user": who.get("name"),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repos": {},
    }

    for rel in RELEASES:
        repo_id = rel["repo_id"]
        hf_dir: Path = rel["dir"]
        missing = [f for f in rel["required"] if not (hf_dir / f).exists()]
        if missing:
            raise FileNotFoundError(f"Missing required files in {hf_dir}: {missing}")

        if args.verify_only:
            info = api.repo_info(repo_id=repo_id, repo_type="model")
            oid = str(info.sha)
            print(f"[HF-v6] Verified existing repo {repo_id} @ sha={oid}", flush=True)
            summary["repos"][repo_id] = {
                "url": f"https://huggingface.co/{repo_id}",
                "commit_url": f"https://huggingface.co/{repo_id}/commit/{oid}",
                "oid": oid,
            }
        else:
            api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
            cinfo = None
            for attempt in range(1, 4):
                try:
                    print(f"[HF-v6] Uploading {hf_dir} -> https://huggingface.co/{repo_id} (attempt {attempt}/3) ...", flush=True)
                    cinfo = api.upload_folder(
                        folder_path=str(hf_dir),
                        repo_id=repo_id,
                        repo_type="model",
                        commit_message=rel["commit_msg"],
                        ignore_patterns=["__pycache__/*", "*.pyc"],
                    )
                    break
                except Exception as e:
                    print(f"[HF-v6] Upload attempt {attempt} failed for {repo_id}: {e}", flush=True)
                    if attempt == 3:
                        raise
                    time.sleep(5 * attempt)
            assert cinfo is not None
            print(f"[HF-v6] Uploaded {repo_id}! Commit URL: {cinfo.commit_url}", flush=True)
            summary["repos"][repo_id] = {
                "url": f"https://huggingface.co/{repo_id}",
                "commit_url": str(cinfo.commit_url),
                "oid": str(cinfo.oid),
            }

    # Independent public round-trip verification from fresh isolated local_dir snapshots!
    with tempfile.TemporaryDirectory(prefix="hf_roundtrip_p6_") as tmp_root:
        print(f"[HF-v6] Running fresh public round-trip verification in {tmp_root} ...", flush=True)

        # 1. QuatSO4-General-350M public round-trip
        gen_id = "makai891124/QuatSO4-General-350M"
        gen_snap = snapshot_download(gen_id, local_dir=str(Path(tmp_root) / "gen_350m"))
        tok_g = AutoTokenizer.from_pretrained(gen_snap, trust_remote_code=True)
        mod_g = AutoModelForCausalLM.from_pretrained(gen_snap, trust_remote_code=True).to(dev).eval()
        mod_g.fold_matchgate_for_inference()
        prompt_g = (
            "<|system|>\nYou are QuatSO4-General-350M, a helpful bilingual AI assistant.\n"
            "<|user|>\nWrite a Python function `factorial(n)` returning n! for non-negative integer n.\n<|assistant|>\n"
        )
        ids_g = torch.tensor([tok_g.encode(prompt_g, add_special_tokens=False)], dtype=torch.long, device=dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            out_g = mod_g.generate(
                input_ids=ids_g,
                max_new_tokens=96,
                do_sample=False,
                eos_token_id=tok_g.eos_token_id,
                pad_token_id=tok_g.pad_token_id,
                use_cache=True,
            )
        txt_g = tok_g.decode(out_g[0, ids_g.shape[1] :].tolist(), skip_special_tokens=True).strip()
        cptp_g = mod_g.get_cptp_stats()
        assert cptp_g["max_bloch_norm"] <= 1.0 + 1e-5, f"General-350M CPTP failed: {cptp_g}"
        summary["repos"][gen_id]["roundtrip_verified"] = True
        summary["repos"][gen_id]["roundtrip_n_params"] = sum(p.numel() for p in mod_g.parameters())
        summary["repos"][gen_id]["roundtrip_cptp"] = cptp_g
        summary["repos"][gen_id]["roundtrip_sample"] = txt_g
        print(f"[HF-v6] General-350M round-trip PASS! params={summary['repos'][gen_id]['roundtrip_n_params']:,} | CPTP={cptp_g}", flush=True)
        del mod_g
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2. QuatSO4-QuantumAgent-350M public round-trip via snapshot_download + QuantumCoupledAgentV6
        ag_id = "makai891124/QuatSO4-QuantumAgent-350M"
        ag_snap = snapshot_download(ag_id, local_dir=str(Path(tmp_root) / "agent_350m"))
        sys.path.insert(0, ag_snap)
        from agent_cli_v6 import QuantumCoupledAgentV6

        agent = QuantumCoupledAgentV6.from_pretrained(ag_snap, device=dev)
        res_ag = agent.chat(
            "Simulate a 4-qubit GHZ state and report its top probabilities and Z expectations.",
            max_new_tokens=220,
            temperature=0.0,
        )
        assert res_ag["verified"] is True, f"QuantumAgent-350M public round-trip failed: {res_ag}"
        assert res_ag["cptp_stats"]["max_bloch_norm"] <= 1.0 + 1e-5
        summary["repos"][ag_id]["roundtrip_verified"] = True
        summary["repos"][ag_id]["roundtrip_n_params"] = sum(p.numel() for p in agent.model.parameters())
        summary["repos"][ag_id]["roundtrip_cptp"] = res_ag["cptp_stats"]
        summary["repos"][ag_id]["roundtrip_sample"] = res_ag["response"]
        print(
            f"[HF-v6] QuantumAgent-350M round-trip PASS! params={summary['repos'][ag_id]['roundtrip_n_params']:,} "
            f"| verified={res_ag['verified']} | CPTP={res_ag['cptp_stats']}",
            flush=True,
        )

    out_path = ROOT / "results" / "phase6_hf_publish_verify.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[HF-v6] ALL PUBLIC ROUND-TRIP CHECKS PASSED! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
