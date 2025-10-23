#!/usr/bin/env python3
"""
Retrieval + generation script that:
- Embeds local .txt docs with SentenceTransformers
- Retrieves top-k passages
- Tries to use HuggingFace transformers (AutoTokenizer + AutoModelForCausalLM)
- If the repo points to a GGUF-only model, falls back to llama.cpp (llama_cpp)
"""

import os
import sys
import glob
from typing import List
import numpy as np

from sentence_transformers import SentenceTransformer, util

# transformers/hf helper imports (import inside try to avoid hard failure)
from huggingface_hub import hf_hub_download, list_repo_files

# --------- text utilities ----------
def read_text_files(paths: List[str]) -> List[str]:
    texts = []
    for path in paths:
        for fn in glob.glob(os.path.join(path, "**", "*.txt"), recursive=True):
            try:
                with open(fn, "r", encoding="utf-8") as f:
                    texts.append(f.read())
            except Exception:
                with open(fn, "r", encoding="latin-1") as f:
                    texts.append(f.read())
    return texts


def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> List[str]:
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def build_corpus_chunks(texts: List[str], max_chars: int = 800, overlap: int = 100) -> List[str]:
    chunks = []
    for t in texts:
        chunks.extend(chunk_text(t, max_chars, overlap))
    return chunks


def retrieve(query: str, model: SentenceTransformer, embeddings: np.ndarray, chunks: List[str], top_k: int = 3):
    q_emb = model.encode([query], convert_to_numpy=True)
    sims = util.cos_sim(q_emb, embeddings)[0].cpu().numpy()
    idx = np.argsort(-sims)[:top_k]
    return [(int(i), float(sims[int(i)]), chunks[int(i)]) for i in idx]


# --------- main ----------
def main():
    # ====== USER SETTINGS ======
    query = "Generate a quiz on bacterial diseases as a combination of 10 MCQ and 10 fill-in-the-blank questions. Include answer key at the end."
    top_k = 3
    embed_model_name = "sentence-transformers/all-MiniLM-L6-v2"

    # This can be either:
    # - a HF repo with tokenizer & model (transformers-compatible), e.g. "gpt2" or "someuser/somerepo"
    # - or a repo containing a .gguf file (llama.cpp model), e.g. "mradermacher/JSL-Med-Phi-3.5-Mini-v3-i1-GGUF"
    causal_model_repo = "mradermacher/JSL-Med-Phi-3.5-Mini-v3-GGUF"
    max_new_tokens = 4096

    # ====== LOAD DATA ======
    base_dir = os.path.dirname(__file__) if "__file__" in globals() else os.getcwd()
    candidate_dirs = [
        os.path.join(base_dir, "database"),
        os.path.join(base_dir, "data"),
    ]
    existing_dirs = [d for d in candidate_dirs if os.path.isdir(d)]
    if not existing_dirs:
        print(f"No data directories found in {candidate_dirs}. Create one with .txt files.")
        sys.exit(1)

    print(f"Loading text files from: {existing_dirs}")
    texts = read_text_files(existing_dirs)
    if not texts:
        print("No .txt files found in data directories.")
        sys.exit(1)

    print(f"Chunking {len(texts)} documents...")
    chunks = build_corpus_chunks(texts)
    print(f"Total chunks: {len(chunks)}")

    # ====== EMBEDDINGS ======
    print(f"Creating embeddings with {embed_model_name}...")
    embed_model = SentenceTransformer(embed_model_name)
    embeddings = embed_model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)

    # ====== RETRIEVE RELEVANT PASSAGES ======
    print("Retrieving relevant passages...")
    retrieved = retrieve(query, embed_model, embeddings, chunks, top_k=top_k)
    for i, score, text in retrieved:
        print(f"- passage {i} (score={score:.4f}) len={len(text)}")

    # Build context prompt
    ctxs = [f"[passage {i}]\n{chunk}" for i, _, chunk in retrieved]
    context = "\n\n".join(ctxs)
    prompt = f"""Context from documents :

{context}

Question: {query}

Answer:"""

    # ====== Try transformers first (HF checkpoint with tokenizer) ======
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch

        print(f"\nAttempting to load HF transformer model/tokenizer from: {causal_model_repo} ...")
        tokenizer = AutoTokenizer.from_pretrained(causal_model_repo, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(causal_model_repo, torch_dtype="auto", device_map="auto", trust_remote_code=True)

        print("Tokenizer and model loaded (transformers). Generating...")
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=getattr(tokenizer, "eos_token_id", None) or tokenizer.pad_token_id or 0,
        )
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("\n===== ANSWER =====")
        print(answer)
        return

    except Exception as e:
        # If tokenizer/model loading fails, show a helpful message and attempt GGUF/llama.cpp fallback
        print(f"\nTransformer path failed: {e!r}")
        print("This usually means the repo does not contain HF tokenizer/config files (likely a GGUF-only repo).")

    # ====== Fallback: try to find a .gguf in the repo and use llama.cpp (llama_cpp) ======
    try:
        print(f"\nChecking repository files for GGUF artifacts in: {causal_model_repo} ...")
        files = list_repo_files(causal_model_repo)
        gguf_candidates = [f for f in files if f.endswith(".gguf")]
        if not gguf_candidates:
            print("No .gguf files found in the repo. Cannot use llama.cpp fallback.")
            print("Either provide a HF-style repo that contains tokenizer/model files or a repo with a .gguf file.")
            sys.exit(1)

        # Prioritize Q8 models (best quality for this size)
        q8_candidates = [f for f in gguf_candidates if "q8" in f.lower() or "Q8" in f]
        if q8_candidates:
            gguf_filename = q8_candidates[0]
            print(f"Found Q8 GGUF model: {gguf_filename}")
        else:
            gguf_filename = gguf_candidates[0]
            print(f"No Q8 model found. Using: {gguf_filename}")
        
        print(f"Downloading GGUF model...")
        gguf_path = hf_hub_download(repo_id=causal_model_repo, filename=gguf_filename)

        # load llama.cpp Llama
        try:
            from llama_cpp import Llama
        except Exception as exc:
            print("llama_cpp not installed. Install with: pip install llama-cpp-python")
            print("Error:", exc)
            sys.exit(1)

        import torch
        device = 0 if torch.cuda.is_available() else -1
        print(f"Loading GGUF model via llama.cpp from {gguf_path} (device={device}) ...")
        llm = Llama(model_path=gguf_path, n_ctx=2048, n_gpu_layers=-1 if device == 0 else 0, verbose=False)

        # generate
        print("Generating with llama.cpp ...")
        out = llm(prompt, max_tokens=max_new_tokens, temperature=0.7, top_p=0.9, echo=False)
        answer = out["choices"][0]["text"].strip()
        print("\n===== ANSWER =====")
        print(answer)
        return

    except Exception as e:
        print(f"GGUF / llama.cpp fallback failed: {e!r}")
        print("At this point, neither transformers nor GGUF fallback worked. Possible fixes:")
        print("- If you intended to use a HF transformer checkpoint, supply a HF repo id that contains tokenizer/config files.")
        print("- If you intended to use GGUF/llama.cpp, ensure the repo has a .gguf file and install llama-cpp-python.")
        sys.exit(1)


if __name__ == "__main__":
    main()
