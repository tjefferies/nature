"""The pods' logging, and the results server's: it never logs the run's token."""

import contextlib
import io
import logging
import os
import signal
import tempfile
from pathlib import Path
from unittest import mock

from absl.testing import absltest

from nature.shared import logs
from nature.shared.serve import ResultsServer

LINE = r"(?m)^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ INFO    nature\.worker: unit u: done$"


class LogsTest(absltest.TestCase):
    """Where the log goes, what it holds, and that close() undoes setup()."""

    def test_stdout_and_a_file_until_close(self):
        """Lines go to stdout and the file; JAX's INFO doesn't; close() restores."""
        root = logging.getLogger()
        before = (list(root.handlers), root.level, signal.getsignal(signal.SIGTERM))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logs" / "worker-0.log"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                logs.setup()
                try:
                    self.assertEqual(logs.to_file(path), path)
                    logging.getLogger("nature.worker").info("unit u: done")
                    logging.getLogger("jax").info("chatter")
                    logging.getLogger("jax").warning("a warning")
                finally:
                    logs.close()
            self.assertRegex(out.getvalue(), LINE)
            self.assertIn("a warning", out.getvalue())
            self.assertNotIn("chatter", out.getvalue())
            self.assertEqual(path.read_text(), out.getvalue())
        after = (list(root.handlers), root.level, signal.getsignal(signal.SIGTERM))
        self.assertEqual(after, before)

    def test_an_unwritable_file_leaves_stdout(self):
        """A log file that can't be opened is reported, and stdout carries on."""
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "file"
            blocker.write_text("")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                logs.setup()
                try:
                    self.assertIsNone(logs.to_file(blocker / "logs" / "x.log"))
                finally:
                    logs.close()
            self.assertIn("can't keep a log", out.getvalue())

    def test_level_from_the_environment(self):
        """BENCH_LOG_LEVEL=DEBUG logs the benchmark's debug lines."""
        out = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"BENCH_LOG_LEVEL": "debug"}),
            contextlib.redirect_stdout(out),
        ):
            logs.setup()
            try:
                logging.getLogger("nature.worker").debug("details")
            finally:
                logs.close()
        self.assertIn("DEBUG   nature.worker: details", out.getvalue())

    def test_sigterm_is_logged_before_exiting(self):
        """Runpod's SIGTERM is logged, then the process exits with 128 + 15."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            logs.setup()
            try:
                if signal.getsignal(signal.SIGTERM) is not logs._on_sigterm:
                    self.skipTest("signal handlers need the main thread")
                with self.assertRaises(SystemExit) as stop:
                    signal.raise_signal(signal.SIGTERM)
            finally:
                logs.close()
        self.assertEqual(stop.exception.code, 128 + signal.SIGTERM)
        self.assertIn("received SIGTERM", out.getvalue())

    def test_duration(self):
        """Durations read as seconds, minutes or hours."""
        self.assertEqual(
            [logs.duration(s) for s in (42, 185, 3720, -1)],
            ["42s", "3m05s", "1h02m", "0s"],
        )

    def test_the_server_never_logs_its_token(self):
        """Requests are logged by file name only: the token is in every path."""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "status.json").write_text("{}")
            (Path(tmp) / "results.jsonl").write_text("")
            server = ResultsServer(Path(tmp), "s3cret-token", 0)
            try:
                with self.assertLogs("nature.serve", "DEBUG") as logged:
                    for path in (
                        "/s3cret-token/status.json",
                        "/s3cret-token/results.jsonl",
                        "/s3cret-tokeX/results.jsonl",
                        "/s3cret-token/missing",
                        "/s3cret-token/ack",
                    ):
                        server.respond(path)
            finally:
                server.httpd.server_close()
        text = "\n".join(logged.output)
        self.assertNotIn("s3cret", text)
        self.assertIn("INFO:nature.serve:served results.jsonl", text)
        self.assertIn("DEBUG:nature.serve:served status.json", text)
        self.assertIn("acknowledged", text)


if __name__ == "__main__":
    absltest.main()
