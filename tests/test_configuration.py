import argparse
from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
import unittest

from nc_msi.runtime.configuration import parse_experiment_arguments


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        commands = self.parser.add_subparsers(dest="command", required=True)
        identify = commands.add_parser("identify")
        identify.add_argument("--config", type=Path)
        identify.add_argument("--data", required=True, type=Path)
        identify.add_argument("--method", choices=("jd", "pg"), default="jd")
        identify.add_argument("--n", type=int, default=50)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "paper.toml"

    def parse_config(self, contents, *options):
        self.path.write_text(contents, encoding="utf-8")
        return parse_experiment_arguments(
            self.parser, ["identify", "--data", "prompts.jsonl", "--config", str(self.path), *options]
        )

    def test_preset_and_cli_override(self):
        args = self.parse_config('[identify]\nmethod="pg"\nn=12\n[set]\nsteps=100\n', "--n", "3")
        self.assertEqual((args.method, args.n, args.data), ("pg", 3, Path("prompts.jsonl")))

    def test_unknown_and_invalid_preset_values(self):
        for config, message in (
            ('[identify]\ndata="prompts.jsonl"\n', "unsupported option identify.data"),
            ('[identify]\nn=true\n', "identify.n: expected a positive integer"),
            ('[identify]\ngamma=nan\n', "identify.gamma: expected a finite number"),
            ('[identify]\n[spa]\nsteps=0\n', "spa.steps: expected a positive integer"),
            ('[set]\nsteps=100\n', "missing [identify] table"),
        ):
            with self.subTest(config=config), redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit):
                    self.parse_config(config)
                self.assertIn(message, stderr.getvalue())

    def test_cli_without_a_preset(self):
        args = parse_experiment_arguments(self.parser, ["identify", "--data", "prompts.jsonl"])
        self.assertEqual((args.method, args.n, args.config), ("jd", 50, None))
