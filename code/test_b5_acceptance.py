#!/usr/bin/env python3
"""B5 Module Acceptance Test — verifies all P0/P1/P2 fixes."""
import sys, os, json, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

# Force offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from b5_memory import (
    load_memory, save_memory, _fuzzy_keyword_search,
    _keyword_search, _char_ngrams, _merge_documents,
    _memory_paths, _read_index, compare_retrieval_strategies,
    MemoryStore, SemanticMatcher,
)
CONFIG = str(PROJECT_ROOT / "configs" / "memory.yaml")
OUTDIR = str(PROJECT_ROOT / "outputs" / "B5_acceptance")
Path(OUTDIR).mkdir(parents=True, exist_ok=True)

passed = 0
failed = 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  [PASS] {name}")
    else:
        failed += 1
        print(f"  [FAIL] {name} -- {detail}")

print("=" * 60)
print("B5 Acceptance Test — P0/P1/P2 Fix Verification")
print("=" * 60)

# === P0.1: Embedding model offline loading ===
print("\n--- P0.1: Embedding model offline ---")
try:
    paths = _memory_paths(CONFIG)
    model_path = paths.get("embedding_model_path", "")
    check("Config has embedding_model_path", "embedding_model_path" in str(paths.keys()))
    check("Model path is local (not HuggingFace ID)", "/" in str(model_path) and "bge" not in str(model_path).lower())
    check("Model directory exists", Path(str(model_path)).exists())
    print(f"    Model path: {model_path}")
except Exception as e:
    check("P0.1 setup", False, str(e))

# === P0.2: MemoryStore backend tracking ===
print("\n--- P0.2: Backend tracking ---")
try:
    store = MemoryStore(paths)
    info = store.backend_info
    check("Has backend_info", isinstance(info, dict))
    check("Has embedding_available field", "embedding_available" in info)
    check("Has semantic_backend field", "semantic_backend" in info)
    check("Has embedding_model_path field", "embedding_model_path" in info)
    print(f"    Backend: semantic={info['semantic_backend']}, embedding={info['embedding_available']}")
except Exception as e:
    check("P0.2 backend_info", False, str(e))

# === P0.3: Embedding model actually loads ===
print("\n--- P0.3: Embedding model loads offline ---")
try:
    store.sync_embeddings()
    info2 = store.backend_info
    if info2["embedding_available"]:
        check("Embedding model available offline", True)
        print(f"    Embedding model loaded successfully")
    else:
        check("Embedding model available offline", False,
              f"model path exists but failed to load. Error: {info2.get('embedding_error', 'unknown')}")
except Exception as e:
    check("P0.3 embedding load", False, str(e))

# === P0.4: SemanticMatcher uses correct backend ===
print("\n--- P0.4: SemanticMatcher backend ---")
try:
    matcher = SemanticMatcher(model_path=model_path)
    check("SemanticMatcher created", matcher is not None)
    check("Backend is sklearn or pure (not downloading)", matcher.backend in ("sklearn", "pure"))
    print(f"    Backend used: {matcher.backend}")
    if matcher._st_model_error:
        check("ST model error recorded", True)
        print(f"    ST error: {matcher._st_model_error[:80]}...")
except Exception as e:
    check("P0.4 SemanticMatcher", False, str(e))

# === P1.1: load_memory with fallback tracking ===
print("\n--- P1.1: load_memory fallback tracking ---")
try:
    result = load_memory(
        CONFIG, [], False, "Agent test", OUTDIR,
        retrieval_mode="vector", top_k=3,
    )
    check("load_memory succeeds", isinstance(result, dict))
    check("Has backend_used field", "backend_used" in result)
    check("Has fallback_used field", "fallback_used" in result)
    check("Has fallback_reason field", "fallback_reason" in result)
    check("Has backend_info field", "backend_info" in result)
    print(f"    backend_used={result.get('backend_used')}, fallback={result.get('fallback_used')}")
    if result.get("fallback_used"):
        print(f"    fallback_reason={result.get('fallback_reason')}")
except Exception as e:
    check("P1.1 fallback tracking", False, str(e))

# === P1.2: All 7 retrieval modes run without crash ===
print("\n--- P1.2: All retrieval modes run ---")
modes = ["id", "keyword", "fuzzy_keyword", "semantic", "vector", "graph", "multi_path", "multi_path_semantic"]
for mode in modes:
    try:
        if mode == "id":
            result = load_memory(CONFIG, [], True, "test", OUTDIR, retrieval_mode=mode)
        else:
            result = load_memory(CONFIG, [], False, "Agent", OUTDIR, retrieval_mode=mode, top_k=3)
        check(f"Mode '{mode}' runs", result.get("status") in ("success", "partial", "error"))
        print(f"    {mode}: backend={result.get('backend_used')}, docs={len(result.get('selected_memory_docs', []))}")
    except Exception as e:
        check(f"Mode '{mode}' runs", False, str(e))

# === P1.3: save_memory with compression metrics ===
print("\n--- P1.3: save_memory compression metrics ---")
try:
    test_dir = Path(OUTDIR) / "compress_metrics"
    test_dir.mkdir(parents=True, exist_ok=True)
    msgs = test_dir / "msgs.json"
    trace = test_dir / "trace.json"
    answer = test_dir / "answer.md"
    msgs.write_text('[{"role":"user","content":"test"}]', encoding="utf-8")
    trace.write_text('{"status":"ok"}', encoding="utf-8")
    answer.write_text("X" * 5000, encoding="utf-8")

    result = save_memory(
        CONFIG, "test_compress_metrics", "conversation",
        str(msgs), str(trace), str(answer), str(test_dir),
        length_mode="llm_compress", compression_trigger_chars=100,
    )
    check("save_memory succeeds", isinstance(result, dict))
    check("Has compression_metrics", "compression_metrics" in result)
    metrics = result.get("compression_metrics", {})
    check("Has answer_compression_ratio", "answer_compression_ratio" in metrics)
    check("Has original_answer_chars", "original_answer_chars" in metrics)
    print(f"    Compression ratio: {metrics.get('answer_compression_ratio')}")
    print(f"    Original → Compressed: {metrics.get('original_answer_chars')} → {metrics.get('compressed_answer_chars')}")
except Exception as e:
    check("P1.3 compression metrics", False, str(e))

# === P1.4: compare_retrieval_strategies clarity ===
print("\n--- P1.4: compare_retrieval_strategies clarity ---")
try:
    report = compare_retrieval_strategies(CONFIG, "Agent", top_k=3, outdir=str(Path(OUTDIR)/"compare"))
    check("Report generated", isinstance(report, dict))
    check("Has note about accuracy", "note" in report)
    note = report.get("note", "")
    check("Note mentions answer accuracy limitation", "answer accuracy" in note.lower() or "final answer" in note.lower())
    check("Has backend info per strategy", all("backend" in s for s in report.get("strategies", {}).values()))
    print(f"    Recommendation: {report.get('recommendation')}")
except Exception as e:
    check("P1.4 compare clarity", False, str(e))

# === P2.1: Doc rank and retrieval_source tagging ===
print("\n--- P2.1: Document rank tagging ---")
try:
    result = load_memory(CONFIG, [], False, "Agent", OUTDIR, retrieval_mode="keyword", top_k=3)
    docs = result.get("selected_memory_docs", [])
    if docs:
        check("First doc has rank=1", docs[0].get("rank") == 1)
        check("Docs have retrieval_source", all("retrieval_source" in d for d in docs))
        print(f"    Rank 1: {docs[0].get('memory_id')}, source={docs[0].get('retrieval_source')}")
except Exception as e:
    check("P2.1 doc tagging", False, str(e))

# === P2.2: memory.yaml path consistency ===
print("\n--- P2.2: Config path consistency ---")
try:
    check("LLM model path is configured", str(paths.get("llm_model_path", "")).endswith("Qwen3.5-4B"))
    check("Embedding model path is configured", str(paths.get("embedding_model_path", "")).endswith("Qwen3-Embedding-0.6B"))
except Exception as e:
    check("P2.2 path consistency", False, str(e))

# === Summary ===
print("\n" + "=" * 60)
print(f"Results: {passed} passed, {failed} failed out of {passed + failed}")
print("=" * 60)
sys.exit(0 if failed == 0 else 1)
