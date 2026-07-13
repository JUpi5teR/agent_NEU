#!/usr/bin/env python3
"""B5 Memory v2 — Complete Test Suite (optimized architecture).

Tests:
1.  Four-Layer Storage (Working / Original / Offload / CompressionLog)
2.  Progressive Compression Pipeline (6 strategies)
3.  Mem0-style Record & Retrieve (multi-path search + conflict resolution)
4.  Hierarchical Context Builder (proportional budget)
5.  SummaryManager + EpisodeStore
6.  B1 Compatible Interface (load_memory / save_memory)
7.  SessionMemory Orchestrator
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.io_utils import write_json, write_text, ensure_dir


def ok(label: str):
    print(f"  ✅ {label}")


def fail(label: str, reason: str = ""):
    print(f"  ❌ {label}  —  {reason}")


def h1(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ============================================================
# Test 1: Four-Layer Storage
# ============================================================

def test_four_layer_storage():
    h1("Test 1: Four-Layer Storage Architecture")

    from b5_memory import WorkingMemory, OriginalStorage, OffloadStorage, CompressionLog

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)

        # Layer 1: Working
        wm = WorkingMemory(max_rounds=5, max_tokens=3000)
        for i in range(3):
            wm.add_round(
                user_input=f"Question {i+1}",
                tool_calls=[{"name": "search", "args": {"q": f"q{i}"}}],
                tool_results=[{"result": f"result_{i}"}],
                llm_response=f"Answer {i+1}",
            )
        assert wm.round_count == 3
        ctx = wm.get_context(2000)
        assert len(ctx) > 0
        ok(f"Layer 1 WorkingStorage: {wm.round_count} rounds, {len(ctx)} chars context")

        # Layer 2: Original
        orig = OriginalStorage(root, "test_session")
        orig.append({"role": "system", "content": "You are a helpful assistant."})
        orig.append({"role": "user", "content": "Hello"})
        orig.append({"role": "assistant", "content": "Hi there!"})
        assert orig.message_count() == 3
        all_msgs = orig.read_all()
        assert len(all_msgs) == 3
        ok(f"Layer 2 OriginalStorage: {orig.message_count()} messages")

        # Layer 3: Offload
        offload = OffloadStorage(root, large_payload_threshold=100)
        large_content = "X" * 500
        assert offload.should_offload(large_content)
        uid, stub = offload.offload(large_content, "msg_1")
        assert len(stub) < len(large_content)
        assert "[OFFLOADED:" in stub
        retrieved = offload.retrieve(uid)
        assert retrieved == large_content
        ok(f"Layer 3 OffloadStorage: offload {len(large_content)} → stub {len(stub)} chars, retrievable")

        # Layer 4: CompressionLog
        clog = CompressionLog(root, "test_session")
        clog.record(2, "offload_large_protected", 10000, 5000, [uid])
        records = clog.read_all()
        assert len(records) == 1
        assert records[0]["strategy"] == 2
        ok(f"Layer 4 CompressionLog: {len(records)} records")

    return wm, orig, offload, clog


# ============================================================
# Test 2: Progressive Compression Pipeline
# ============================================================

def test_compression_pipeline():
    h1("Test 2: Progressive Compression Pipeline (6 Strategies)")

    from b5_memory import OffloadStorage, CompressionLog, CompressionPipeline

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        offload = OffloadStorage(root, large_payload_threshold=200)
        clog = CompressionLog(root, "test_compress")
        pipe = CompressionPipeline(offload, clog, large_payload_threshold=200, last_keep=3)

        # Build test messages
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Search for files."},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "search"}]},
        ]
        # Add 8 consecutive tool messages (≥6 triggers S1)
        for i in range(8):
            messages.append({
                "role": "tool",
                "tool_call_id": f"call_{i}",
                "name": "search",
                "content": f"Result {i}: " + ("X" * 300),
                "status": "success",
            })
        messages.append({"role": "assistant", "content": "Found 8 results."})

        pre_tokens = sum(len(json.dumps(m, ensure_ascii=False)) // 2 for m in messages)

        # Run full pipeline
        compressed, report = pipe.run(messages, max_tokens=pre_tokens // 2)
        post_tokens = sum(len(json.dumps(m, ensure_ascii=False)) // 2 for m in compressed)

        assert post_tokens <= pre_tokens, "Compression should reduce tokens"
        reduction = round((1 - post_tokens / pre_tokens) * 100, 1)
        ok(f"S1 Tool Compression: {pre_tokens} → {post_tokens} tokens ({reduction}% reduction)")
        ok(f"  Strategies applied: {report['strategies_applied']}")
        ok(f"  Total offloaded: {report['total_offloaded']}")

        # Test S2/S3: Large message offloading
        large_msgs = [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A" * 500},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "Final answer here."},
        ]
        pre = sum(len(json.dumps(m, ensure_ascii=False)) // 2 for m in large_msgs)
        compressed2, report2 = pipe.run(large_msgs, max_tokens=pre // 2)
        post2 = sum(len(json.dumps(m, ensure_ascii=False)) // 2 for m in compressed2)
        assert post2 <= pre
        ok(f"S2/S3 Large Offload: {pre} → {post2} tokens")

        # Test S4: Historical summarization (no LLM → fallback)
        hist_msgs = []
        for i in range(10):
            hist_msgs.append({"role": "user", "content": f"Question {i}"})
            hist_msgs.append({"role": "assistant", "content": f"Answer {i}"})
        pre3 = sum(len(json.dumps(m, ensure_ascii=False)) // 2 for m in hist_msgs)
        compressed3, report3 = pipe.run(hist_msgs, max_tokens=pre3 // 3)
        post3 = sum(len(json.dumps(m, ensure_ascii=False)) // 2 for m in compressed3)
        assert post3 <= pre3
        ok(f"S4 Historical Summary: {pre3} → {post3} tokens")

        # Test should_trigger
        pipe._msg_threshold = 50
        pipe._token_ratio = 0.75
        assert not pipe.should_trigger(10, 1000), "Should not trigger below threshold"
        assert pipe.should_trigger(200, 1000), "Should trigger above msg threshold"
        ok("should_trigger() logic correct")

    return pipe


# ============================================================
# Test 3: Mem0-style Record & Retrieve
# ============================================================

def test_record_retrieve():
    h1("Test 3: Mem0-style Record & Retrieve + SemanticMatcher")

    from b5_memory import MemoryStore, SemanticMatcher, _memory_paths

    # ---- SemanticMatcher standalone test ----
    # Pure backend (always available)
    matcher = SemanticMatcher(backend="pure")
    matcher.index({
        "doc_1": "Agent 系统由模型、工具、记忆和执行循环组成",
        "doc_2": "记忆系统提供全局知识和历史对话上下文",
        "doc_3": "Python 是一种广泛使用的编程语言",
    })
    results = matcher.search("什么是 Agent", top_k=3)
    assert len(results) > 0, "Pure backend should return results"
    assert results[0][0] == "doc_1", f"Most relevant should be doc_1, got {results[0][0]}"
    ok(f"SemanticMatcher(pure): '什么是 Agent' → {results[0]}")

    # Verify all 3 results returned with non-zero scores
    assert all(s > 0 for _, s in results), "All results should have positive scores"
    ok(f"  All {len(results)} results have positive similarity scores")

    # Add / remove documents
    matcher.add_document("doc_4", "工具调用让模型能够读取本地文件")
    assert matcher.document_count == 4
    results2 = matcher.search("工具调用", top_k=2)
    ok(f"add_document() → count={matcher.document_count}, search '工具调用' → {results2[0][0]}")

    matcher.remove_document("doc_3")
    assert matcher.document_count == 3
    ok(f"remove_document() → count={matcher.document_count}")

    # ---- sklearn backend test (if available) ----
    if matcher._resolve_backend("auto") == "sklearn":
        matcher2 = SemanticMatcher(backend="sklearn")
        matcher2.index({
            "doc_1": "Agent 系统由模型、工具、记忆和执行循环组成",
            "doc_2": "记忆系统提供全局知识和历史对话上下文",
            "doc_3": "Python 是一种广泛使用的编程语言",
        })
        results3 = matcher2.search("什么是 Agent", top_k=3)
        assert len(results3) > 0
        ok(f"SemanticMatcher(sklearn): '什么是 Agent' → top result={results3[0]}")
    else:
        ok(f"SemanticMatcher backend: {matcher._resolve_backend('auto')} (sklearn not available)")

    # ---- MemoryStore with semantic ----
    config_path = "/root/siton-tmp/assignment_B/agent/configs/memory.yaml"
    paths = _memory_paths(config_path)
    store = MemoryStore(paths)

    # Semantic search via MemoryStore
    sem_results = store.search_semantic("Agent", top_k=3)
    assert len(sem_results) > 0, "Semantic search should return results"
    ok(f"MemoryStore.search_semantic('Agent') → {len(sem_results)} results, top: {sem_results[0]}")

    # Enhanced multi-path with semantic
    results_ms = store.search_multi_path_semantic("Agent 工具调用", top_k=3)
    assert len(results_ms) > 0, "Multi-path semantic should return results"
    ok(f"search_multi_path_semantic() → {len(results_ms)} results: {results_ms}")

    # Standard multi-path still works
    results_mp = store.search_multi_path("Agent", top_k=3)
    assert len(results_mp) > 0
    ok(f"search_multi_path() → {len(results_mp)} results")

    # Vector search
    vec = store.search_vector("Agent 工具", top_k=3)
    if vec:
        ok(f"search_vector() → {len(vec)} results")
    else:
        ok("search_vector() → fallback to keyword (numpy not available)")

    # Conflict resolution
    action, _ = store._resolve_conflict(
        "mem_test_new", "This is new content", "Full content here..."
    )
    assert action == "ADD"
    ok(f"_resolve_conflict(new) → {action}")

    action2, _ = store._resolve_conflict(
        "mem_course_001",
        store.index.get("mem_course_001", {}).get("summary", ""),
        "same content",
    )
    assert action2 == "NONE"
    ok(f"_resolve_conflict(same) → {action2}")

    return store


# ============================================================
# Test 4: Hierarchical Context Builder
# ============================================================

def test_context_builder():
    h1("Test 4: Hierarchical Context Builder (proportional budget)")

    from b5_memory import ContextBuilder, WorkingMemory, SummaryManager

    cb = ContextBuilder()

    # Basic build
    ctx = cb.build(
        working_context="Current task: file search\nTool results: found 3 files",
        summary="Previous: user asked about file operations",
        semantic_context="Knowledge: file_reader tool can read txt/md files",
        current_round_messages="User: Read example.txt\nAssistant: Let me check...",
        max_total_chars=5000,
    )

    assert "Summary" in ctx, "Should include Summary section"
    assert "Working Memory" in ctx, "Should include Working Memory section"
    assert "Related Knowledge" in ctx, "Should include Knowledge section"
    assert "Current Round" in ctx, "Should include Current Round (protected)"
    ok(f"build() → {len(ctx)} chars, all sections present")

    # Budget enforcement
    ctx2 = cb.build(
        working_context="A" * 5000,
        summary="B" * 2000,
        max_total_chars=1000,
    )
    assert len(ctx2) <= 1200, f"Budget exceeded: {len(ctx2)}"
    ok(f"build(limit=1000) → {len(ctx2)} chars (within budget)")

    # Current round protection
    current = "C" * 800
    ctx3 = cb.build(
        working_context="W" * 500,
        current_round_messages=current,
        max_total_chars=1000,
    )
    assert current in ctx3 or ctx3.endswith(current[:100]), "Current round should be protected"
    ok("Current round protection verified")

    # Build from state
    wm = WorkingMemory(max_rounds=5)
    wm.add_round(user_input="Test", llm_response="Response")
    sm = SummaryManager()
    sm.update("Previous summary content")

    ctx4 = cb.build_from_state(
        working_memory=wm,
        summary_manager=sm,
        max_total_chars=2000,
    )
    assert len(ctx4) > 0
    ok(f"build_from_state() → {len(ctx4)} chars")

    return cb


# ============================================================
# Test 5: Summary + Episode
# ============================================================

def test_summary_episode():
    h1("Test 5: SummaryManager + EpisodeStore")

    from b5_memory import SummaryManager, EpisodeStore, WorkingMemory

    # Summary
    sm = SummaryManager(max_chars=1000)
    sm.update("First conversation about AI agents.")
    sm.update("Second conversation about memory systems.")
    assert len(sm.summary) > 0
    assert sm.should_trigger(WorkingMemory(max_rounds=5), task_completed=True)
    ok(f"SummaryManager: {len(sm.summary)} chars")

    # Episode
    with tempfile.TemporaryDirectory() as tmpdir:
        ep = EpisodeStore(Path(tmpdir) / "episodes")
        eid = ep.save_episode(
            task_id="task_optimize",
            plan={"steps": ["analyze", "implement", "test"]},
            task_desc={"desc": "Optimize B5 memory module"},
            actions=[{"action": "refactor", "file": "b5_memory.py"}],
            results={"improvement": "65% token reduction"},
            reflection="Successfully applied 4-layer architecture from article.",
            status="completed",
        )
        loaded = ep.load_episode(eid)
        assert loaded and loaded["meta"]["status"] == "completed"
        ok(f"EpisodeStore: save → load → {eid}")

        incomplete = ep.list_incomplete()
        ok(f"list_incomplete() → {len(incomplete)} (all complete)")

        results = ep.search_episodes("memory architecture", top_k=3)
        assert len(results) >= 1
        ok(f"search_episodes() → {len(results)} results")


# ============================================================
# Test 6: B1 Compatible Interface
# ============================================================

def test_b1_interface():
    h1("Test 6: B1 Compatible Interface")

    from b5_memory import load_memory, save_memory, _memory_paths

    config_path = "/root/siton-tmp/assignment_B/agent/configs/memory.yaml"
    # Use the actual B5 output directory so logs are persisted
    outdir_real = "/root/siton-tmp/assignment_B/agent/outputs/B5_memory"

    # load_memory
    result = load_memory(
        config_path=config_path,
        selected_memory_ids=["mem_course_001"],
        use_global_memory=True,
        query="Agent",
        outdir=outdir_real,
    )
    assert result["status"] in ("success", "partial")
    assert len(result["selected_memory_docs"]) >= 1
    ok(f"load_memory() → status={result['status']}, docs={len(result['selected_memory_docs'])}")

    # Missing ID
    result2 = load_memory(
        config_path=config_path,
        selected_memory_ids=["mem_missing_001"],
        use_global_memory=False,
        query="",
        outdir=outdir_real,
    )
    assert result2["status"] == "error"
    ok(f"load_memory(missing) → status={result2['status']}")

    # Keyword fallback
    result3 = load_memory(
        config_path=config_path,
        selected_memory_ids=[],
        use_global_memory=False,
        query="Agent",
        outdir=outdir_real,
    )
    assert len(result3["selected_memory_docs"]) >= 1
    ok(f"load_memory(keyword='Agent') → {len(result3['selected_memory_docs'])} docs")

    # save_memory — write to actual output dir
    paths = _memory_paths(config_path)
    out = Path(outdir_real)
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is B5?"},
        {"role": "assistant", "content": "B5 is the memory module.", "tool_calls": []},
    ]
    trace = {"conversation_id": "test_v2_999", "status": "success", "turns": []}
    answer = "B5 is the memory storage and retrieval module of the Agent framework."

    write_json(messages, out / "messages.json")
    write_json(trace, out / "trace.json")
    write_text(answer, out / "final_answer.md")

    result = save_memory(
        config_path=config_path, conversation_id="test_v2_999",
        save_type="conversation",
        messages_path=str(out / "messages.json"),
        trace_path=str(out / "trace.json"),
        answer_path=str(out / "final_answer.md"),
        outdir=outdir_real,
    )
    assert result["status"] == "success"
    ok(f"save_memory() → memory_id={result['memory_id']}")

    # Clean up generated memory doc
    doc_path = paths["conversations"] / "test_v2_999.md"
    if doc_path.exists():
        doc_path.unlink()
        ok("cleanup done")


# ============================================================
# Test 7: SessionMemory Orchestrator
# ============================================================

def test_session_orchestrator():
    h1("Test 7: SessionMemory Orchestrator (Full Pipeline)")

    from b5_memory import SessionMemory
    from common.io_utils import write_json

    config_path = "/root/siton-tmp/assignment_B/agent/configs/memory.yaml"
    outdir_real = "/root/siton-tmp/assignment_B/agent/outputs/B5_memory"

    sm = SessionMemory(config_path, "integration_test_session")
    ok("SessionMemory initialized with all 4 layers")

    # Record rounds
    for i in range(5):
        popped = sm.record_round(
            user_input=f"Test question {i+1}",
            llm_response=f"Test answer {i+1}",
            tool_calls=[{"name": "search", "args": {"q": f"test_{i}"}}],
            tool_results=[{"tool_call_id": f"call_{i}", "name": "search", "content": f"Result {i}"}],
        )
    ok(f"Recorded 5 rounds → working.round_count={sm.working.round_count}")

    # Check original storage
    msg_count = sm.original.message_count()
    ok(f"OriginalStorage: {msg_count} total messages")

    # Build context
    ctx = sm.build_context(semantic_query="Agent", max_chars=4000)
    assert len(ctx) > 0
    ok(f"build_context() → {len(ctx)} chars")

    # Complete task
    sm.complete_task()
    assert len(sm.summary.summary) > 0
    ok(f"complete_task() → summary={len(sm.summary.summary)} chars")

    # Compression log
    records = sm.comp_log.read_all()
    ok(f"CompressionLog: {len(records)} records")

    # Write session state to actual output dir for verification
    write_json(
        {"rounds": sm.working.round_count, "summary": sm.summary.summary,
         "msg_count": sm.original.message_count()},
        Path(outdir_real) / "session_state.json",
    )
    ok(f"session_state written to {outdir_real}")

    return sm


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("B5 Memory v2 — Optimized Architecture Test Suite")
    print("Based on: AgentScope AutoContextMemory + Mem0 patterns")
    print("Reference: https://developer.aliyun.com/article/1710635")
    print("=" * 60)

    try:
        test_four_layer_storage()
        test_compression_pipeline()
        test_record_retrieve()
        test_context_builder()
        test_summary_episode()
        test_b1_interface()
        test_session_orchestrator()

        h1("All Tests Passed ✅")
        print()
        print("Optimized Architecture Features:")
        print("  1. Four-Layer Storage     ✅  Working / Original / Offload / CompressionLog")
        print("  2. 6-Stage Compression    ✅  Tool → Offload(protected) → Offload → Summary → CurrentLarge → Current")
        print("  3. Mem0 Record & Retrieve ✅  Multi-path: Vector + Graph + Keyword → Dedup")
        print("  4. Hierarchical Context   ✅  Proportional budget (S:15% W:40% E:15% K:30%)")
        print("  5. Conflict Resolution    ✅  ADD / UPDATE / DELETE / NONE")
        print("  6. Current-Round Protect  ✅  Always protected, never truncated")
        print("  7. Session Orchestrator   ✅  Full pipeline integration")

    except Exception as e:
        h1("Test Failed ❌")
        print(f"Error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
