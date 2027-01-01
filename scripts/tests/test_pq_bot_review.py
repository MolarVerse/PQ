#!/usr/bin/env python3
"""Contract tests for the review trigger and comment-only publisher."""

import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pq_bot_review as review


def comment(body, association="MEMBER", is_pr=True):
    return {
        "issue": {"number": 12, "pull_request": {} if is_pr else None},
        "comment": {"body": body, "author_association": association},
    }


class ReviewTriggerTests(unittest.TestCase):
    def test_slash_and_literal_mentions_work(self):
        for body in ("@pq-bot", "/pq-bot review", "@pq-bot please look again", "Please look.\n/PQ-Bot \nThanks"):
            self.assertEqual(12, review.selected_review("issue_comment", comment(body)))

    def test_opened_and_ready_pull_requests_are_reviewed_automatically(self):
        def event(action, draft=False, sender="User"):
            return {"action": action, "pull_request": {"number": 23, "draft": draft}, "sender": {"type": sender}}

        for action in ("opened", "ready_for_review"):
            self.assertEqual(23, review.selected_review("pull_request_target", event(action)))
        self.assertIsNone(review.selected_review("pull_request_target", event("synchronize")))
        self.assertIsNone(review.selected_review("pull_request_target", event("opened", draft=True)))
        self.assertIsNone(review.selected_review("pull_request_target", event("opened", sender="Bot")))

    def test_reviewer_requests_are_out_of_scope_until_tagging_is_added(self):
        event = {
            "action": "review_requested",
            "requested_reviewer": {"login": "molarverse-pq-bot"},
            "pull_request": {"number": 23},
        }
        self.assertIsNone(review.selected_review("pull_request_target", event))

    def test_quotes_outsiders_and_other_commands_do_not_run(self):
        for body in (
            "Someone said @pq-bot review",
            "> @pq-bot review",
            "    /pq-bot review",
            "```\n/pq-bot review\n```",
            "/pq-bot-review",
        ):
            self.assertIsNone(review.selected_review("issue_comment", comment(body)))
        self.assertIsNone(
            review.selected_review("issue_comment", comment("/pq-bot review", "NONE"))
        )
        self.assertIsNone(
            review.selected_review(
                "issue_comment", comment("/pq-bot review", is_pr=False)
            )
        )
        private = comment("/pq-bot review")
        private["repository"] = {"private": True}
        self.assertIsNone(review.selected_review("issue_comment", private))

    def test_actual_repository_permission_controls_review(self):
        with mock.patch.object(review, "api", return_value={"permission": "read"}):
            self.assertFalse(review.repository_writer("MolarVerse/PQ", "reader", "token"))
        with mock.patch.object(review, "api", return_value={"permission": "write"}) as api:
            self.assertTrue(review.repository_writer("MolarVerse/PQ", "writer", "token"))
            self.assertEqual("MolarVerse/PQ/collaborators/writer/permission", api.call_args.args[1])
        with mock.patch.object(review, "api", side_effect=urllib.error.HTTPError("", 404, "", {}, None)):
            self.assertFalse(review.repository_writer("MolarVerse/PQ", "outsider", "token"))

    def test_review_model_comes_from_one_variable(self):
        with mock.patch.dict("os.environ", {"PQ_BOT_MODEL": "opencode-go/review"}):
            self.assertEqual("opencode-go/review", review.review_model())
        for value in ("", "no-provider"):
            with mock.patch.dict("os.environ", {"PQ_BOT_MODEL": value}):
                with self.assertRaisesRegex(ValueError, "PQ_BOT_MODEL"):
                    review.review_model()

    def run_prepare(self, directory, writer, payload):
        event = comment("/pq-bot review")
        event["sender"] = {"login": "someone"}
        event_path = Path(directory, "event.json")
        event_path.write_text(json.dumps(event), encoding="utf-8")
        output_path = Path(directory, "output")
        env = {
            "GITHUB_EVENT_NAME": "issue_comment",
            "GITHUB_EVENT_PATH": str(event_path),
            "GITHUB_OUTPUT": str(output_path),
            "GITHUB_REPOSITORY": "MolarVerse/PQ",
            "GH_TOKEN": "token",
            "PQ_BOT_MODEL": "opencode-go/review",
        }
        with mock.patch.dict("os.environ", env), mock.patch.object(
            review, "repository_writer", return_value=writer
        ), mock.patch.object(review, "review_payload", **payload) as fetched:
            review.prepare(directory)
        return output_path.read_text(encoding="utf-8"), fetched

    def test_prepare_stays_silent_for_a_reader_and_fetches_no_diff(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs, fetched = self.run_prepare(directory, False, {})
            self.assertEqual("reply=false\nreview=false\n", outputs)
            fetched.assert_not_called()

    def test_prepare_hands_the_diff_to_the_model(self):
        with tempfile.TemporaryDirectory() as directory:
            details = {"head_sha": "abc", "base_sha": "def", "allowed_lines": {}}
            outputs, _ = self.run_prepare(directory, True, {"return_value": (details, "prompt")})
            self.assertEqual("reply=true\nreview=true\nmodel=opencode-go/review\n", outputs)
            self.assertEqual("prompt", Path(directory, "pq-review-prompt.txt").read_text(encoding="utf-8"))
            context = json.loads(Path(directory, "pq-review-context.json").read_text(encoding="utf-8"))
            self.assertEqual({"repo": "MolarVerse/PQ", "number": 12} | details, context)

    def test_prepare_keeps_the_reason_when_it_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs, _ = self.run_prepare(directory, True, {"side_effect": ValueError("Too large")})
            self.assertEqual("reply=true\nreview=false\n", outputs)
            context = json.loads(Path(directory, "pq-review-context.json").read_text(encoding="utf-8"))
            self.assertEqual("Too large", context["refusal"])
            self.assertFalse(Path(directory, "pq-review-prompt.txt").exists())


class ReviewOutputTests(unittest.TestCase):
    def test_added_lines_across_hunks(self):
        patch = "@@ -2,3 +2,4 @@\n old\n-removed\n+added\n+++literal pluses\n end\n@@ -20,1 +21,1 @@\n-later\n+replacement\n"
        self.assertEqual({3, 4, 21}, review.added_lines(patch))

    def test_only_changed_lines_are_published(self):
        result = {
            "summary": "Found one regression.",
            "findings": [
                {"path": "src/a.cpp", "line": 8, "body": "This path can dereference null."},
                {"path": "src/a.cpp", "line": 9, "body": "Not a changed line."},
                {"path": ".github/workflows/b.yml", "line": 8, "body": "Wrong file."},
            ],
        }
        summary, comments = review.validated_review(result, {"src/a.cpp": [8]})
        self.assertEqual("Found one regression.", summary)
        self.assertEqual([{"path": "src/a.cpp", "line": 8, "side": "RIGHT", "body": "This path can dereference null."}], comments)

    def test_reads_only_model_text_event(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "events.jsonl")
            path.write_text(
                json.dumps({"type": "tool_use", "part": {"text": "ignore"}}) + "\n"
                + json.dumps({"type": "text", "part": {"text": '{"summary":"Clear","findings":[]}'}}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual("Clear", review.read_model_result(path)["summary"])

    def test_review_object_accepts_json_inside_a_code_block(self):
        expected = {"summary": "Clear", "findings": []}
        block = '```json\n{"summary": "Clear", "findings": []}\n```'
        for answer in (json.dumps(expected), block, "I looked at the diff.\n\n" + block + "\nDone."):
            self.assertEqual(expected, review.review_object(answer))
        with self.assertRaisesRegex(ValueError, "JSON review"):
            review.review_object("Looks good to me.")

    def test_publisher_posts_comment_review_only(self):
        context = {
            "repo": "MolarVerse/PQ",
            "number": 12,
            "head_sha": "abc123",
            "base_sha": "base123",
            "allowed_lines": {"src/a.cpp": [8]},
        }
        events = {
            "type": "text",
            "part": {
                "text": json.dumps(
                    {
                        "summary": "One issue",
                        "findings": [{"path": "src/a.cpp", "line": 8, "body": "Fix this."}],
                    }
                )
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "pq-review-context.json").write_text(json.dumps(context), encoding="utf-8")
            Path(directory, "pq-review-events.jsonl").write_text(json.dumps(events) + "\n", encoding="utf-8")
            pull = {
                "state": "open",
                "head": {"sha": "abc123"},
                "base": {"sha": "base123"},
            }
            with mock.patch.dict(
                "os.environ", {"GH_TOKEN": "test-token"}
            ), mock.patch.object(review, "api", side_effect=[pull, {}]) as api:
                review.publish(directory)
            self.assertEqual("COMMENT", api.call_args_list[1].args[3]["event"])
            self.assertEqual(2, api.call_count)

    CONTEXT = {"repo": "MolarVerse/PQ", "number": 12, "head_sha": "abc123", "base_sha": "base123", "allowed_lines": {}}

    def publish(self, context, events, pull=None):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "pq-review-context.json").write_text(json.dumps(context), encoding="utf-8")
            if events is not None:
                Path(directory, "pq-review-events.jsonl").write_text(events, encoding="utf-8")
            with mock.patch.dict("os.environ", {"GH_TOKEN": "test-token"}, clear=True), mock.patch.object(
                review, "api", return_value=pull
            ) as api:
                try:
                    review.publish(directory)
                    failed = False
                except SystemExit:
                    failed = True
        return failed, [call.args[:2] + call.args[3:] for call in api.call_args_list]

    def test_publisher_posts_the_refusal_as_a_comment(self):
        failed, calls = self.publish({"repo": "MolarVerse/PQ", "number": 12, "refusal": "Too large"}, None)
        self.assertFalse(failed)
        self.assertEqual(
            [("POST", "MolarVerse/PQ/issues/12/comments", {"body": "PQ Bot did not review this pull request. Too large."})],
            calls,
        )

    def test_publisher_reports_a_failed_review_and_fails_the_run(self):
        answer = json.dumps({"type": "text", "part": {"text": '{"summary":"No issue","findings":[]}'}}) + "\n"
        moved = {"state": "open", "head": {"sha": "new"}, "base": {"sha": "base123"}}
        prose = json.dumps({"type": "text", "part": {"text": "Looks good to me."}}) + "\n"
        for events, pull, reason in (
            (None, None, "The model run failed"),
            (prose, None, "The model did not answer with a JSON review"),
            (answer, moved, "The pull request changed during the review"),
        ):
            failed, calls = self.publish(self.CONTEXT, events, pull)
            self.assertTrue(failed)
            self.assertEqual(("POST", "MolarVerse/PQ/issues/12/comments"), calls[-1][:2])
            self.assertEqual(f"PQ Bot could not finish the review. {reason}.", calls[-1][2]["body"])
            self.assertNotIn("MolarVerse/PQ/pulls/12/reviews", [call[1] for call in calls])

    def test_failure_comment_links_the_run(self):
        env = {"GITHUB_SERVER_URL": "https://github.com", "GITHUB_REPOSITORY": "MolarVerse/PQ", "GITHUB_RUN_ID": "7"}
        with mock.patch.dict("os.environ", env):
            self.assertEqual(" [Run log](https://github.com/MolarVerse/PQ/actions/runs/7)", review.run_link())


class ReviewWorkflowTests(unittest.TestCase):
    def test_review_workflow_uses_comment_trigger_and_scoped_app_token(self):
        workflow = Path(".github/workflows/pq-bot.yml").read_text(encoding="utf-8")
        self.assertNotIn("pull_request.head", workflow)
        self.assertEqual(1, workflow.count("ref: ${{ github.sha }}"))
        self.assertNotIn("permission-contents", workflow)
        self.assertIn("permission-pull-requests: write", workflow)
        self.assertLess(workflow.index("OPENCODE_API_KEY"), workflow.index("create-github-app-token"))


if __name__ == "__main__":
    unittest.main()
