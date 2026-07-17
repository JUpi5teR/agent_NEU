from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = PROJECT_ROOT / "code"
for entry in (str(PROJECT_ROOT), str(CODE_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from interactive_agent_cli import (
    InteractiveAgentSession,
    _resolve_paths,
    build_parser,
    build_runtime_payload,
    run_interactive,
    validate_startup,
)


class InteractiveAgentCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def args(self, *extra: str):
        values = ["--outdir", str(self.root / "outputs"), "--no_color", *extra]
        args = _resolve_paths(build_parser().parse_args(values))
        validate_startup(args)
        return args

    @staticmethod
    def write_fake_artifacts(outdir: Path, answer: str = "225") -> None:
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "trace.json").write_text(
            json.dumps(
                {
                    "status": "success",
                    "conversation_id": "cli-test",
                    "llm_call_count": 2,
                    "tool_rounds_used": 1,
                    "tool_execution_summary": {"cache_hits": 1, "retry_count": 0},
                    "module_calls": [
                        {"module": "B5", "status": "partial"},
                        {"module": "B3", "status": "success"},
                        {"module": "B4", "status": "success"},
                        {"module": "B3", "status": "success"},
                    ],
                    "turns": [
                        {
                            "ai_message": {
                                "tool_calls": [
                                    {
                                        "id": "call_001",
                                        "name": "calculator",
                                        "args": {"expression": "15*15"},
                                    }
                                ]
                            },
                            "tool_messages": [
                                {
                                    "role": "tool",
                                    "tool_call_id": "call_001",
                                    "name": "calculator",
                                    "status": "success",
                                    "content": "{}",
                                }
                            ],
                        }
                    ],
                    "state_history": [{"phase": "DONE"}],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (outdir / "agent_state_final.json").write_text(
            json.dumps({"phase": "DONE"}), encoding="utf-8"
        )
        (outdir / "selected_memory.json").write_text(
            json.dumps({"selected_memory_docs": [{"memory_id": "mem_test"}]}),
            encoding="utf-8",
        )
        (outdir / "memory_injection_decisions.jsonl").write_text(
            json.dumps({"phase": "planning", "memory_injected": True}) + "\n",
            encoding="utf-8",
        )
        (outdir / "final_answer.md").write_text(answer + "\n", encoding="utf-8")

    def fake_runner(self, calls: list[dict]):
        def run(input_path, tools, memory, model, outdir, mode):
            payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
            calls.append(
                {
                    "input_path": input_path,
                    "payload": payload,
                    "tools": tools,
                    "memory": memory,
                    "model": model,
                    "outdir": outdir,
                    "mode": mode,
                }
            )
            self.write_fake_artifacts(Path(outdir))
            return {
                "conversation_id": payload.get("conversation_id", "cli-test"),
                "status": "success",
                "final_answer": "225",
                "elapsed_ms": 12.5,
            }

        return run

    def test_zero_argument_defaults_are_project_local_and_valid(self) -> None:
        args = _resolve_paths(build_parser().parse_args([]))
        validate_startup(args)
        self.assertEqual(Path(args.tools_config), PROJECT_ROOT / "configs" / "tools.yaml")
        self.assertEqual(Path(args.memory_config), PROJECT_ROOT / "configs" / "memory.yaml")
        self.assertEqual(Path(args.model_config), PROJECT_ROOT / "configs" / "model.yaml")
        self.assertEqual(Path(args.system_prompt), PROJECT_ROOT / "prompts" / "local_tool_agent.txt")
        self.assertEqual(args.toolset, "basic_tools")
        self.assertEqual(args.memory_injection_mode, "phase_aware")
        self.assertEqual(args.save_memory, "none")
        self.assertEqual(args.llm_mode, "prompt_json")

    def test_generated_runtime_uses_explicit_safe_defaults(self) -> None:
        args = self.args()
        payload = build_runtime_payload(args, "calculate 15*15", "cli_case_001")
        self.assertEqual(payload["execution_mode"], "integrated")
        self.assertEqual(payload["conversation_id"], "cli_case_001")
        self.assertEqual(payload["toolset"], "basic_tools")
        self.assertEqual(payload["memory_injection_mode"], "phase_aware")
        self.assertEqual(payload["save_memory"], "none")
        self.assertFalse(payload["enable_checkpoint"])
        self.assertEqual(payload["selected_memory_ids"], [])
        self.assertFalse(payload["use_global_memory"])

    def test_text_task_calls_only_b1_runner_and_records_evidence(self) -> None:
        calls: list[dict] = []
        stdout = io.StringIO()
        session = InteractiveAgentSession(
            self.args(), runner=self.fake_runner(calls), stdout=stdout, stderr=io.StringIO()
        )
        summary = session.run_text("calculate 15*15")

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["payload"]["user_input"], "calculate 15*15")
        self.assertEqual(calls[0]["mode"], "prompt_json")
        self.assertEqual(summary["status"], "success")
        self.assertEqual(summary["agent_state_phase"], "DONE")
        self.assertEqual(summary["tool_successes"], 1)
        self.assertEqual(summary["cache_hits"], 1)
        self.assertEqual(summary["selected_memory_ids"], ["mem_test"])
        self.assertEqual(summary["module_status_counts"]["B5"], {"partial": 1})
        self.assertTrue(Path(summary["output_dir"], "cli_task_summary.json").is_file())
        self.assertTrue((session.session_dir / "session_summary.json").is_file())
        self.assertIn("status=success", stdout.getvalue())
        self.assertIn("B5[partial:1]", stdout.getvalue())

    def test_runtime_file_executes_source_to_preserve_relative_paths(self) -> None:
        calls: list[dict] = []
        runtime_path = self.root / "source" / "runtime.json"
        runtime_path.parent.mkdir()
        runtime_path.write_text(
            json.dumps(
                {
                    "conversation_id": "source-case",
                    "system_prompt_path": "../prompt.txt",
                }
            ),
            encoding="utf-8",
        )
        session = InteractiveAgentSession(
            self.args(), runner=self.fake_runner(calls), stdout=io.StringIO(), stderr=io.StringIO()
        )
        summary = session.run_runtime_file(str(runtime_path))

        self.assertEqual(Path(calls[0]["input_path"]), runtime_path.resolve())
        task_dir = Path(summary["output_dir"])
        self.assertTrue((task_dir / "runtime_input.json").is_file())
        source_metadata = json.loads(
            (task_dir / "runtime_input_source.json").read_text(encoding="utf-8")
        )
        self.assertEqual(Path(source_metadata["execution_input_path"]), runtime_path.resolve())

    def test_repl_history_show_and_clean_quit(self) -> None:
        calls: list[dict] = []
        stdout = io.StringIO()
        session = InteractiveAgentSession(
            self.args(), runner=self.fake_runner(calls), stdout=stdout, stderr=io.StringIO()
        )
        commands = iter(["calculate 15*15", ":history", ":show 1 tools", ":quit"])
        exit_code = run_interactive(session, input_func=lambda _prompt: next(commands))

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(calls), 1)
        self.assertIn("calculator", stdout.getvalue())
        summary = json.loads(
            (session.session_dir / "session_summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(summary["task_count"], 1)
        self.assertEqual(summary["status_counts"], {"success": 1})

    def test_task_exception_is_preserved_and_makes_session_fail(self) -> None:
        def failing_runner(*_args, **_kwargs):
            raise RuntimeError("injected CLI adapter failure")

        session = InteractiveAgentSession(
            self.args(), runner=failing_runner, stdout=io.StringIO(), stderr=io.StringIO()
        )
        session.run_text("fail")
        exit_code = session.finish()

        self.assertEqual(exit_code, 2)
        self.assertEqual(session.tasks[0]["status"], "exception")
        self.assertEqual(session.tasks[0]["error"]["type"], "RuntimeError")
        self.assertIn("injected CLI adapter failure", session.tasks[0]["error"]["message"])


if __name__ == "__main__":
    unittest.main()
