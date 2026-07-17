#!/usr/bin/env python3
"""B5 Module test runner - verify backward compatibility and new features."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from b5_memory import (
    load_memory, save_memory, _fuzzy_keyword_search,
    _keyword_search, _char_ngrams, _merge_documents,
    _memory_paths, _read_index, compare_retrieval_strategies,
)
import json

CONFIG = str(PROJECT_ROOT / "configs" / "memory.yaml")
OUTDIR = str(PROJECT_ROOT / "outputs" / "B5_test")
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

print("=" * 50)
print("B5 Module Test Suite v2")
print("=" * 50)

# Test 1: load_memory backward compatibility (id mode, no new params)
print("\n--- Test 1: load_memory backward compatibility ---")
try:
    result = load_memory(CONFIG, ["mem_conversation_conv_sample_001"], False, "test", OUTDIR)
    check("Returns dict", isinstance(result, dict))
    check("Has status field", "status" in result)
    check("Has selected_memory_docs", "selected_memory_docs" in result)
    check("Has retrieval_mode field", result.get("retrieval_mode") == "id")
    print(f"    Status: {result.get('status')}, Docs: {len(result.get('selected_memory_docs', []))}")
except Exception as e:
    check("load_memory(id)", False, str(e))

# Test 2: load_memory with keyword retrieval
print("\n--- Test 2: load_memory keyword retrieval ---")
try:
    result = load_memory(
        CONFIG, [], False, "Agent", OUTDIR,
        retrieval_mode="keyword", top_k=3,
    )
    check("Keyword mode works", isinstance(result, dict))
    check("Has retrieval_mode=keyword", result.get("retrieval_mode") == "keyword")
    print(f"    Found {len(result.get('selected_memory_docs', []))} documents")
except Exception as e:
    check("load_memory(keyword)", False, str(e))

# Test 3: load_memory with fuzzy_keyword retrieval
print("\n--- Test 3: load_memory fuzzy_keyword retrieval ---")
try:
    result = load_memory(
        CONFIG, [], False, "Agent System", OUTDIR,
        retrieval_mode="fuzzy_keyword", top_k=3,
    )
    check("Fuzzy keyword mode works", isinstance(result, dict))
    check("Has retrieval_mode=fuzzy_keyword", result.get("retrieval_mode") == "fuzzy_keyword")
    print(f"    Found {len(result.get('selected_memory_docs', []))} documents")
except Exception as e:
    check("load_memory(fuzzy_keyword)", False, str(e))

# Test 4: _fuzzy_keyword_search function
print("\n--- Test 4: _fuzzy_keyword_search ---")
try:
    paths = _memory_paths(CONFIG)
    index = _read_index(paths["index"])
    results = _fuzzy_keyword_search("Agent", index, top_k=3)
    check("Returns results", len(results) > 0 if index else True)
    check("Returns (id, score) tuples", all(len(r) == 2 for r in results) if results else True)
    if results:
        print(f"    Top result: {results[0][0]} (score: {results[0][1]:.4f})")
except Exception as e:
    check("_fuzzy_keyword_search", False, str(e))

# Test 5: _char_ngrams
print("\n--- Test 5: _char_ngrams ---")
try:
    ngrams = _char_ngrams("Agent", n=2)
    check("Returns set", isinstance(ngrams, set))
    # _char_ngrams lowercases input, so check for lowercase n-grams
    check("Has 'ag' n-gram", "ag" in ngrams)
    check("Has 'en' n-gram", "en" in ngrams)
    check("Has 'nt' n-gram", "nt" in ngrams)
    check("Has 'ge' n-gram", "ge" in ngrams)
    check("Has 4 n-grams total", len(ngrams) == 4)
except Exception as e:
    check("_char_ngrams", False, str(e))

# Test 6: _merge_documents
print("\n--- Test 6: _merge_documents ---")
try:
    # Use clearly distinct sections to test merge logic
    old = "## Header\n\nProject Alpha was launched in 2023\n\nThe database uses PostgreSQL"
    new = "## Header\n\nProject Alpha was launched in 2023\n\nThe frontend uses React 18"
    merged, merged_summary = _merge_documents(old, new, "old summary", "new summary")
    check("Merged is string", isinstance(merged, str))
    check("Contains old unique (PostgreSQL)", "PostgreSQL" in merged)
    check("Contains new unique (React)", "React" in merged)
    check("Contains common content (Project Alpha)", "Project Alpha" in merged)
    check("Merged summary non-empty", len(merged_summary) > 0)
except Exception as e:
    check("_merge_documents", False, str(e))

# Test 7: save_memory backward compatibility
print("\n--- Test 7: save_memory backward compatibility ---")
try:
    test_dir = Path(OUTDIR) / "save_test"
    test_dir.mkdir(parents=True, exist_ok=True)
    msgs = test_dir / "test_messages.json"
    trace = test_dir / "test_trace.json"
    answer = test_dir / "test_answer.md"
    msgs.write_text('[{"role": "user", "content": "test"}]', encoding="utf-8")
    trace.write_text('{"status": "ok"}', encoding="utf-8")
    answer.write_text("# Test Answer\n\nThis is a test answer.", encoding="utf-8")

    result = save_memory(
        CONFIG, "test_backward_compat", "conversation",
        str(msgs), str(trace), str(answer), str(test_dir),
    )
    check("save_memory returns dict", isinstance(result, dict))
    check("Has merge_action", "merge_action" in result)
    check("Default merge_action is overwrite", result.get("merge_action") == "overwrite")
    print(f"    Status: {result.get('status')}, memory_id: {result.get('memory_id')}")
except Exception as e:
    check("save_memory", False, str(e))

# Test 8: save_memory with merge mode
print("\n--- Test 8: save_memory merge mode ---")
try:
    test_dir = Path(OUTDIR) / "merge_test"
    test_dir.mkdir(parents=True, exist_ok=True)
    msgs = test_dir / "test_messages.json"
    trace = test_dir / "test_trace.json"
    answer = test_dir / "test_answer.md"
    msgs.write_text('[{"role": "user", "content": "merge test"}]', encoding="utf-8")
    trace.write_text('{"status": "ok"}', encoding="utf-8")
    answer.write_text("# Merge Test\n\nUpdated content for merge testing.", encoding="utf-8")

    result = save_memory(
        CONFIG, "test_merge_compat", "conversation",
        str(msgs), str(trace), str(answer), str(test_dir),
        merge_mode="merge",
    )
    check("Merge mode returns dict", isinstance(result, dict))
    check("Has merge_action", "merge_action" in result)
    print(f"    Status: {result.get('status')}, merge_action: {result.get('merge_action')}")
except Exception as e:
    check("save_memory(merge)", False, str(e))

# Test 9: compare_retrieval_strategies
print("\n--- Test 9: compare_retrieval_strategies ---")
try:
    report = compare_retrieval_strategies(
        CONFIG, "Agent", top_k=3,
        outdir=str(Path(OUTDIR) / "compare_test"),
    )
    check("Report is dict", isinstance(report, dict))
    check("Has strategies", "strategies" in report)
    check("Has comparisons", "comparisons" in report)
    check("Has recommendation", "recommendation" in report)
    print(f"    Recommendation: {report.get('recommendation')}")
    print(f"    Strategies tested: {list(report.get('strategies', {}).keys())}")
except Exception as e:
    check("compare_retrieval_strategies", False, str(e))

# Test 10: save_memory with llm_compress (without LLM)
print("\n--- Test 10: save_memory llm_compress mode ---")
try:
    test_dir = Path(OUTDIR) / "compress_test"
    test_dir.mkdir(parents=True, exist_ok=True)
    msgs = test_dir / "test_messages.json"
    trace = test_dir / "test_trace.json"
    answer = test_dir / "test_answer.md"
    long_answer = "X" * 5000  # Trigger compression
    msgs.write_text('[{"role": "user", "content": "compress test"}]', encoding="utf-8")
    trace.write_text('{"status": "ok"}', encoding="utf-8")
    answer.write_text(long_answer, encoding="utf-8")

    result = save_memory(
        CONFIG, "test_compress_compat", "conversation",
        str(msgs), str(trace), str(answer), str(test_dir),
        length_mode="llm_compress",
        compression_trigger_chars=100,  # Low threshold to trigger
    )
    check("Compress mode returns dict", isinstance(result, dict))
    check("Compression applied", result.get("compression_applied") == True)
    print(f"    Compression: {result.get('compression_applied')}")
except Exception as e:
    check("save_memory(llm_compress)", False, str(e))

# Test 11: save_memory with merge mode on existing memory (test UPDATE path)
print("\n--- Test 11: save_memory merge on existing ---")
try:
    test_dir = Path(OUTDIR) / "merge_existing"
    test_dir.mkdir(parents=True, exist_ok=True)
    msgs = test_dir / "test_messages.json"
    trace = test_dir / "test_trace.json"
    answer = test_dir / "test_answer.md"
    msgs.write_text('[{"role": "user", "content": "merge existing test"}]', encoding="utf-8")
    trace.write_text('{"status": "ok"}', encoding="utf-8")
    answer.write_text("# Merge Existing\n\nDifferent content for testing merge with existing.", encoding="utf-8")

    # First save
    save_memory(
        CONFIG, "test_merge_existing", "conversation",
        str(msgs), str(trace), str(answer), str(test_dir),
    )
    # Second save with merge mode
    result = save_memory(
        CONFIG, "test_merge_existing", "conversation",
        str(msgs), str(trace), str(answer), str(test_dir),
        merge_mode="merge",
    )
    check("Merge on existing returns dict", isinstance(result, dict))
    check("Has merge_action", "merge_action" in result)
    print(f"    Status: {result.get('status')}, merge_action: {result.get('merge_action')}")
except Exception as e:
    check("save_memory(merge existing)", False, str(e))

# Summary
print("\n" + "=" * 50)
print(f"Results: {passed} passed, {failed} failed out of {passed + failed}")
print("=" * 50)

sys.exit(0 if failed == 0 else 1)
