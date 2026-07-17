from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = PROJECT_ROOT / "code"
for entry in (str(PROJECT_ROOT), str(CODE_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from b1_advanced_runner import (
    _load_case_index,
    _runtime_from_case,
    evaluate_case,
    run_benchmark,
    score_case,
)
from b1_agent_runtime import _validate_runtime_input


BENCHMARK_ROOT = PROJECT_ROOT / "data" / "b1_advanced"
SYSTEM_PROMPT = PROJECT_ROOT / "prompts" / "local_tool_agent.txt"
TOOLS_CONFIG = PROJECT_ROOT / "configs" / "tools.yaml"
MEMORY_CONFIG = PROJECT_ROOT / "configs" / "memory.yaml"
MODEL_CONFIG = PROJECT_ROOT / "configs" / "model.yaml"


class B1AdvancedBenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.case_index, self.fixture_ids = _load_case_index(BENCHMARK_ROOT)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_case_index_matches_frozen_public_and_fixture_counts(self) -> None:
        self.assertEqual(len(self.case_index), 127)
        self.assertEqual(len(self.fixture_ids), 19)

    def test_runtime_adapter_excludes_gold_and_accepts_dataset_prompt_operations(self) -> None:
        for case_id in ("locomo_cross_0001", "tatoeba_prompt_0001", "mgsm_zh_calc_0001"):
            with self.subTest(case_id=case_id):
                runtime = _runtime_from_case(
                    self.case_index[case_id],
                    BENCHMARK_ROOT,
                    SYSTEM_PROMPT,
                    4,
                    "off",
                )
                serialized = json.dumps(runtime, ensure_ascii=False)
                self.assertNotIn('"expected"', serialized)
                self.assertNotIn('"scoring"', serialized)
                validated = _validate_runtime_input(runtime)
                self.assertTrue(validated["conversation_turns"])
                self.assertFalse(validated["history_compaction"]["enabled"])
                if case_id == "locomo_cross_0001":
                    self.assertTrue(
                        all("primary_file:" in turn["content"] for turn in validated["conversation_turns"])
                    )

    def test_numeric_json_and_fact_scorers_use_post_run_gold_only(self) -> None:
        numeric = self.case_index["mgsm_zh_calc_0001"]
        numeric_result = {
            "status": "success",
            "final_answer": "答案是 15。",
            "user_turn_results": [{"answer": "答案是 15。"}],
        }
        self.assertTrue(score_case(numeric, numeric_result)["passed"])

        batch_case = self.case_index["tatoeba_batch_0001"]
        expected_items = batch_case["expected"]["answer"]
        batch_answer = json.dumps(
            [
                {"chinese": item["chinese"], "english": item["english_candidates"][0]}
                for item in expected_items
            ],
            ensure_ascii=False,
        )
        batch_result = {
            "status": "success",
            "final_answer": batch_answer,
            "user_turn_results": [{"answer": batch_answer}],
        }
        self.assertTrue(score_case(batch_case, batch_result)["passed"])

        summary_case = self.case_index["locomo_summary_0001"]
        fact_answer = " ".join(summary_case["expected"]["required_facts"])
        fact_result = {
            "status": "success",
            "final_answer": fact_answer,
            "user_turn_results": [{"answer": fact_answer}],
        }
        self.assertTrue(score_case(summary_case, fact_result)["passed"])

    @staticmethod
    def _tool_turn(turn_index: int, user_turn_id: int, name: str, output: dict) -> dict:
        return {
            "turn_index": turn_index,
            "user_turn_id": user_turn_id,
            "tool_messages": [
                {
                    "name": name,
                    "status": "success",
                    "content": json.dumps(
                        {
                            "skill_name": name,
                            "status": "success",
                            "input": {"path": output.get("source", "fixture.txt")},
                            "output": output,
                            "error": None,
                        },
                        ensure_ascii=False,
                    ),
                }
            ],
        }

    def test_dual_track_bridge_accepts_minimal_evidence_and_reports_partial_recall(self) -> None:
        case = self.case_index["hotpotqa_bridge_0001"]
        first_fact = case["expected"]["required_facts"][0]
        answer = "Michael Whitham briefly managed Gainsborough Trinity in Lincolnshire, England."
        result = {
            "status": "success",
            "final_answer": answer,
            "user_turn_results": [{"user_turn_id": 1, "answer": answer}],
            "turns": [
                self._tool_turn(
                    1,
                    1,
                    "local_file_search",
                    {
                        "results": [
                            {
                                "path": "Gainsborough_Trinity_F.C.txt",
                                "snippet": "Gainsborough Trinity",
                            },
                            {
                                "path": "distractor.txt",
                                "snippet": "A football club based somewhere in England.",
                            },
                        ]
                    },
                ),
                self._tool_turn(
                    2,
                    1,
                    "file_reader",
                    {"content": first_fact, "source": "michael.txt"},
                ),
            ],
        }

        evaluation = evaluate_case(case, result)

        self.assertTrue(evaluation["primary"]["answer_correct"])
        self.assertTrue(evaluation["primary"]["minimal_evidence_sufficient"])
        self.assertTrue(evaluation["primary"]["task_pass"])
        self.assertFalse(evaluation["strict"]["passed"])
        self.assertEqual(evaluation["advanced"]["matched_fact_count"], 1)
        self.assertEqual(evaluation["advanced"]["required_fact_count"], 2)
        self.assertEqual(evaluation["advanced"]["full_evidence_recall"], 0.5)

    def test_dual_track_locomo_uses_per_turn_minimal_evidence(self) -> None:
        case = self.case_index["locomo_cross_0002"]
        expectations = case["expected"]["turn_expectations"]
        first_answer = "Maria's auntie gave her family money during the difficult period."
        second_answer = "Maria donated her car on 21 December 2022."
        result = {
            "status": "success",
            "final_answer": second_answer,
            "user_turn_results": [
                {"user_turn_id": 1, "answer": first_answer},
                {"user_turn_id": 2, "answer": second_answer},
            ],
            "turns": [
                self._tool_turn(
                    1,
                    1,
                    "file_reader",
                    {"content": expectations[0]["required_facts"][0], "source": "session_6.txt"},
                ),
                self._tool_turn(
                    2,
                    2,
                    "file_reader",
                    {"content": expectations[1]["required_facts"][0], "source": "session_2.txt"},
                ),
            ],
        }

        evaluation = evaluate_case(case, result)

        self.assertTrue(evaluation["primary"]["task_pass"])
        self.assertEqual(evaluation["advanced"]["matched_fact_count"], 2)
        self.assertEqual(evaluation["advanced"]["required_fact_count"], 3)
        self.assertEqual(evaluation["advanced"]["full_evidence_recall"], 0.666667)
        self.assertFalse(evaluation["advanced"]["full_evidence_complete"])

    def test_dual_track_requires_real_tool_evidence(self) -> None:
        case = self.case_index["hotpotqa_bridge_0001"]
        answer = case["expected"]["answer"]
        result = {
            "status": "success",
            "final_answer": answer,
            "user_turn_results": [{"user_turn_id": 1, "answer": answer}],
            "turns": [],
        }

        evaluation = evaluate_case(case, result)

        self.assertTrue(evaluation["primary"]["answer_correct"])
        self.assertFalse(evaluation["primary"]["minimal_evidence_sufficient"])
        self.assertFalse(evaluation["primary"]["task_pass"])

    def test_dual_track_comparison_requires_all_supporting_facts(self) -> None:
        case = self.case_index["hotpotqa_comparison_0001"]
        first_fact = case["expected"]["required_facts"][0]
        answer = case["expected"]["answer"]
        result = {
            "status": "success",
            "final_answer": answer,
            "user_turn_results": [{"user_turn_id": 1, "answer": answer}],
            "turns": [self._tool_turn(1, 1, "file_reader", {"content": first_fact, "source": "first.txt"})],
        }

        evaluation = evaluate_case(case, result)

        self.assertTrue(evaluation["primary"]["answer_correct"])
        self.assertFalse(evaluation["primary"]["minimal_evidence_sufficient"])
        self.assertFalse(evaluation["primary"]["task_pass"])
        self.assertEqual(
            evaluation["primary"]["per_turn_evidence"][0]["minimum_required_fact_count"],
            len(case["expected"]["required_facts"]),
        )

    def test_advanced_metrics_report_duplicate_tool_calls(self) -> None:
        case = self.case_index["hotpotqa_bridge_0001"]
        first_fact = case["expected"]["required_facts"][0]
        answer = "Gainsborough Trinity is the club Michael Whitham briefly managed."
        repeated = {"content": first_fact, "source": "michael.txt"}
        result = {
            "status": "success",
            "final_answer": answer,
            "user_turn_results": [{"user_turn_id": 1, "answer": answer}],
            "turns": [
                self._tool_turn(1, 1, "file_reader", repeated),
                self._tool_turn(2, 1, "file_reader", repeated),
            ],
        }

        evaluation = evaluate_case(case, result)

        self.assertEqual(evaluation["advanced"]["tool_call_count"], 2)
        self.assertEqual(evaluation["advanced"]["duplicate_tool_call_count"], 1)

    def test_single_public_case_runs_through_batch_and_is_scored(self) -> None:
        def fake_batch(batch_path: str, outdir: str) -> dict:
            payload = json.loads(Path(batch_path).read_text(encoding="utf-8"))
            task = payload["tasks"][0]
            runtime = task["runtime_input"]
            self.assertNotIn("expected", runtime)
            result = {
                "conversation_id": runtime["conversation_id"],
                "status": "success",
                "final_answer": "15",
                "user_turn_results": [{"user_turn_id": 1, "answer": "15", "status": "success"}],
                "turns": [
                    self._tool_turn(
                        1,
                        1,
                        "calculator",
                        {"result": 15},
                    )
                ],
            }
            return {
                "status": "success",
                "batch_report_path": str(Path(outdir) / "batch_report.json"),
                "tasks": [
                    {
                        "task_id": task["task_id"],
                        "runtime_status": "success",
                        "output_dir": str(Path(outdir) / task["task_id"]),
                        "result": result,
                        "error": None,
                    }
                ],
            }

        with patch("b1_advanced_runner.run_batch", side_effect=fake_batch):
            report = run_benchmark(
                str(BENCHMARK_ROOT),
                str(self.root / "benchmark"),
                str(TOOLS_CONFIG),
                str(MEMORY_CONFIG),
                str(MODEL_CONFIG),
                str(SYSTEM_PROMPT),
                "mock",
                case_ids=["mgsm_zh_calc_0001"],
            )

        self.assertEqual(report["public_executed_count"], 1)
        self.assertEqual(report["passed_count"], 1)
        self.assertEqual(report["pass_rate"], 1.0)
        self.assertEqual(report["evaluation_version"], "2.0")
        self.assertEqual(report["evaluation_gate"], "primary.task_pass")
        self.assertEqual(report["strict_passed_count"], 1)
        self.assertTrue(report["results"][0]["task_pass"])

    def test_fixture_cases_are_linked_to_fault_harness_not_natural_prompt_runs(self) -> None:
        fixture_id = sorted(self.fixture_ids)[0]
        with patch("b1_advanced_runner.run_batch") as batch:
            report = run_benchmark(
                str(BENCHMARK_ROOT),
                str(self.root / "fixture"),
                str(TOOLS_CONFIG),
                str(MEMORY_CONFIG),
                str(MODEL_CONFIG),
                str(SYSTEM_PROMPT),
                "mock",
                case_ids=[fixture_id],
            )
        batch.assert_not_called()
        self.assertEqual(report["fixture_harness_count"], 1)
        self.assertEqual(report["results"][0]["runtime_status"], "fixture_harness_required")


if __name__ == "__main__":
    unittest.main()
