"""Contract tests for the ARDY architecture document."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import unittest


class _ArchitectureParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.section_ids: set[str] = set()
        self.links: set[str] = set()
        self.title_text: list[str] = []
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "section" and attributes.get("id"):
            self.section_ids.add(attributes["id"] or "")
        if tag == "a" and attributes.get("href"):
            self.links.add(attributes["href"] or "")
        if tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_text.append(data)


class ArchitectureDocumentContractTests(unittest.TestCase):
    def test_architecture_root_exposes_sections_and_physical_source_links(self) -> None:
        document = Path(__file__).parents[1] / "docs" / "ardy-architecture.html"
        self.assertTrue(document.exists(), "the ARDY architecture root must exist")

        parser = _ArchitectureParser()
        parser.feed(document.read_text(encoding="utf-8"))

        self.assertRegex("".join(parser.title_text), r"M-\d+")
        self.assertTrue(
            {
                "architecture-governance-root",
                "purpose-and-non-goals",
                "source-map",
                "runtime-topology",
                "module-map",
                "data-flow",
                "testing-harness",
                "artifact-boundary",
                "change-routing",
            }.issubset(parser.section_ids)
        )

        required_sources = {
            "../ardy/model/load_model.py",
            "../ardy/model/ardy_model.py",
            "../ardy/motion_rep/reps/ardy_motionrep.py",
            "../ardy/skeleton/base.py",
            "../ardy/viz/core_skin.py",
            "../scripts/generation_service.py",
            "../scripts/visualize.py",
            "../scripts/harness.py",
            "../tests/test_local_ardy_contract.py",
            "../tests/test_harness_contract.py",
            "../docs/large-files.json",
        }
        self.assertTrue(required_sources.issubset(parser.links))

        for relative_path in required_sources:
            self.assertTrue((document.parent / relative_path).resolve().exists(), relative_path)

        html = document.read_text(encoding="utf-8")
        self.assertIn('id="document-summary"', html)
        self.assertIn('data-contract="vsdir.progressive-document.v1"', html)
        self.assertIn("<nav", html)
        self.assertIn('data-relation="', html)
        self.assertIn("SHA-256", html)
        self.assertIn("large-file-manifest", html)
        self.assertIn("LFS", html)
        self.assertIn("unittest", html)
        self.assertIn("compileall", html)

        operational_note = document.parent / "local-inference-tdd.md"
        self.assertIn("ardy-architecture.html", operational_note.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
