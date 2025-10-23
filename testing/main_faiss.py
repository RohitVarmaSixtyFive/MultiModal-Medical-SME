#!/usr/bin/env python3
"""
RAG pipeline with FAISS for efficient retrieval and GGUF/HF model support.

Key improvements:
- Uses FAISS for 10-100x faster retrieval
- Caches embeddings and index to disk (no re-encoding on subsequent runs)
- Supports Q8 GGUF models via llama-cpp-python
- Supports HuggingFace transformers models
- Reduced chunk size (600 chars) to fit more context in model input
"""
import argparse
import glob
import os
import sys
import pickle
from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import faiss
except ImportError:
    print("ERROR: faiss not installed. Install with: pip install faiss-cpu")
    print("(or faiss-gpu if you have CUDA)")
    sys.exit(1)

from huggingface_hub import hf_hub_download, list_repo_files


def read_text_files(paths: List[str]) -> List[str]:
    """Read all .txt files from given directory paths."""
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


def chunk_text(text: str, max_chars: int = 600, overlap: int = 100) -> List[str]:
    """Chunk text with overlap."""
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


def build_corpus_chunks(texts: List[str], max_chars: int = 600, overlap: int = 100) -> List[str]:
    """Build chunks from multiple documents."""
    chunks = []
    for t in texts:
        chunks.extend(chunk_text(t, max_chars, overlap))
    return chunks


def build_or_load_faiss_index(chunks: List[str], embed_model: SentenceTransformer, 
                               cache_dir: str) -> Tuple[faiss.Index, np.ndarray]:
    """Build FAISS index or load from cache."""
    index_path = os.path.join(cache_dir, "faiss_index.bin")
    embeddings_path = os.path.join(cache_dir, "embeddings.npy")
    chunks_path = os.path.join(cache_dir, "chunks.pkl")
    
    # Check if cached index exists and chunks match
    if os.path.exists(index_path) and os.path.exists(embeddings_path) and os.path.exists(chunks_path):
        try:
            with open(chunks_path, "rb") as f:
                cached_chunks = pickle.load(f)
            
            if cached_chunks == chunks:
                print("✓ Loading cached FAISS index and embeddings...")
                index = faiss.read_index(index_path)
                embeddings = np.load(embeddings_path)
                print(f"✓ Loaded index with {index.ntotal} vectors")
                return index, embeddings
            else:
                print("⚠ Chunks changed, rebuilding index...")
        except Exception as e:
            print(f"⚠ Cache load failed: {e}. Rebuilding...")
    
    # Build new index
    print("Building FAISS index from scratch...")
    embeddings = embed_model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
    
    # Create FAISS index (using Inner Product for cosine similarity on normalized vectors)
    dimension = embeddings.shape[1]
    
    # Normalize embeddings for cosine similarity via Inner Product
    faiss.normalize_L2(embeddings)
    
    index = faiss.IndexFlatIP(dimension)  # Inner Product = cosine similarity for normalized vectors
    index.add(embeddings)
    
    # Save cache
    os.makedirs(cache_dir, exist_ok=True)
    faiss.write_index(index, index_path)
    np.save(embeddings_path, embeddings)
    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)
    
    print(f"✓ Cached FAISS index with {index.ntotal} vectors to {cache_dir}")
    return index, embeddings


def retrieve_faiss(query: str, model: SentenceTransformer, index: faiss.Index, 
                   chunks: List[str], top_k: int = 5) -> List[Tuple[int, float, str]]:
    """Retrieve top-k passages using FAISS."""
    q_emb = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)  # Normalize for cosine similarity
    
    distances, indices = index.search(q_emb, top_k)
    
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        if idx < len(chunks):
            results.append((int(idx), float(dist), chunks[int(idx)]))
    
    return results


def main():
    parser = argparse.ArgumentParser(description="RAG pipeline with FAISS and GGUF support")
    parser.add_argument("--query", type=str, help="User query to answer", required=True)
    parser.add_argument("--top_k", type=int, default=5, help="Number of passages to retrieve (default: 5)")
    parser.add_argument("--embed_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--gen_model", type=str, default="google/flan-t5-small", 
                       help="Text2text generation model (used if --causal_model not provided)")
    parser.add_argument("--causal_model", type=str, default=None, 
                       help="Causal LM model (HF repo or GGUF repo like mradermacher/Llama-3.1-8B-UltraMedical-i1-GGUF)")
    parser.add_argument("--max_length", type=int, default=512, help="Max tokens to generate")
    parser.add_argument("--cache_dir", type=str, default="./cache", 
                       help="Directory to cache FAISS index")
    parser.add_argument("--rebuild_index", action="store_true", 
                       help="Force rebuild FAISS index even if cached")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidate_dirs = [
        os.path.join(base_dir, "database"),
        os.path.join(base_dir, "data"),
    ]
    existing = [d for d in candidate_dirs if os.path.isdir(d)]
    if not existing:
        print(f"❌ No data directories found in {candidate_dirs}.")
        sys.exit(1)

    print(f"📁 Loading text files from: {existing}")
    texts = read_text_files(existing)
    if not texts:
        print("❌ No .txt files found.")
        sys.exit(1)

    print(f"📄 Chunking {len(texts)} documents...")
    chunks = build_corpus_chunks(texts, max_chars=600, overlap=100)
    print(f"✓ Total chunks: {len(chunks)}")

    # Load embedding model
    print(f"🔧 Loading embedding model: {args.embed_model}")
    embed_model = SentenceTransformer(args.embed_model)

    # Build or load FAISS index
    cache_dir = os.path.join(base_dir, args.cache_dir)
    if args.rebuild_index and os.path.exists(cache_dir):
        import shutil
        print(f"🗑️  Removing old cache: {cache_dir}")
        shutil.rmtree(cache_dir)
    
    index, embeddings = build_or_load_faiss_index(chunks, embed_model, cache_dir)

    # Retrieve
    print(f"\n🔍 Retrieving top {args.top_k} passages...")
    retrieved = retrieve_faiss(args.query, embed_model, index, chunks, top_k=args.top_k)
    for i, score, text in retrieved:
        preview = text[:80].replace('\n', ' ')
        print(f"  - passage {i} (score={score:.4f}): {preview}...")

    # Determine device
    try:
        import torch
        device = 0 if torch.cuda.is_available() else -1
        device_name = "GPU" if device == 0 else "CPU"
        print(f"\n💻 Device: {device_name}")
    except Exception:
        device = -1
        print("\n💻 Device: CPU")

    # Generate answer
    if args.causal_model:
        # Check if GGUF
        if args.causal_model.lower().endswith("-gguf") or "gguf" in args.causal_model.lower():
            print(f"\n🦙 Loading GGUF model: {args.causal_model}")
            try:
                from llama_cpp import Llama
            except ImportError:
                print("❌ llama-cpp-python not installed. Install with: pip install llama-cpp-python")
                sys.exit(1)
            
            # Find Q8 GGUF files
            print("📥 Fetching repository file list...")
            files = list_repo_files(args.causal_model)
            gguf_candidates = [f for f in files if f.endswith(".gguf")]
            
            if not gguf_candidates:
                print("❌ No GGUF files found in repo!")
                sys.exit(1)
            
            # Prioritize Q8
            q8_files = [f for f in gguf_candidates if "q8" in f.lower()]
            if q8_files:
                gguf_file = q8_files[0]
                print(f"✓ Found Q8 model: {gguf_file}")
            else:
                gguf_file = gguf_candidates[0]
                print(f"⚠ No Q8 found, using: {gguf_file}")
            
            print(f"📥 Downloading GGUF file (this may take a while)...")
            gguf_path = hf_hub_download(repo_id=args.causal_model, filename=gguf_file)
            
            print(f"🔧 Loading model with llama.cpp...")
            llm = Llama(
                model_path=gguf_path,
                n_ctx=2048,
                n_gpu_layers=-1 if device == 0 else 0,
                verbose=False
            )
            
            # Build prompt
            ctxs = [f"[Passage {i+1}]\n{chunk[:500]}" for i, (_, _, chunk) in enumerate(retrieved)]
            context = "\n\n".join(ctxs)
            prompt = f"""You are a medical expert assistant. Use the following passages from medical documents to answer the question comprehensively.

{context}

Question: {args.query}

Answer:"""
            
            print("✨ Generating answer...")
            output = llm(prompt, max_tokens=args.max_length, temperature=0.7, top_p=0.9, echo=False)
            answer = output['choices'][0]['text'].strip()
            
        else:
            # Regular HF model
            print(f"\n🤗 Loading HuggingFace model: {args.causal_model}")
            from transformers import AutoTokenizer, AutoModelForCausalLM
            
            try:
                tokenizer = AutoTokenizer.from_pretrained(args.causal_model, trust_remote_code=True)
                model = AutoModelForCausalLM.from_pretrained(
                    args.causal_model, 
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )
            except Exception as e:
                print(f"❌ Failed to load model: {e}")
                sys.exit(1)
            
            # Build prompt
            ctxs = [f"[Passage {i+1}]\n{chunk[:500]}" for i, (_, _, chunk) in enumerate(retrieved)]
            context = "\n\n".join(ctxs)
            prompt = f"""You are a medical expert assistant. Use the following passages from medical documents to answer the question comprehensively.

{context}

Question: {args.query}

Answer:"""
            
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            
            try:
                import torch
                if torch.cuda.is_available():
                    model = model.to("cuda")
                    inputs = {k: v.cuda() for k, v in inputs.items()}
            except Exception:
                pass
            
            print("✨ Generating answer...")
            out = model.generate(**inputs, max_new_tokens=args.max_length, 
                               do_sample=True, temperature=0.7, top_p=0.9)
            answer = tokenizer.decode(out[0], skip_special_tokens=True)
    
    else:
        # Use default text2text model
        print(f"\n🤗 Loading text2text model: {args.gen_model}")
        from transformers import pipeline
        
        generator = pipeline("text2text-generation", model=args.gen_model, device=device)
        
        ctxs = [f"[Passage {i+1}]\n{chunk[:400]}" for i, (_, _, chunk) in enumerate(retrieved)]
        context = "\n\n".join(ctxs)
        prompt = f"Context:\n{context}\n\nQuestion: {args.query}\n\nAnswer:"
        
        print("✨ Generating answer...")
        out = generator(prompt, max_new_tokens=args.max_length, do_sample=True, temperature=0.7, truncation=True)
        if isinstance(out, list) and len(out) > 0 and "generated_text" in out[0]:
            answer = out[0]["generated_text"].strip()
        else:
            answer = str(out)

    print('\n' + '='*60)
    print('ANSWER')
    print('='*60)
    print(answer)
    print('='*60 + '\n')


if __name__ == "__main__":
    main()
