import json
import tempfile
import unittest
from pathlib import Path
from geo_pipeline.io import load_documents


class LoadDocumentsTests(unittest.TestCase):
    def test_extra_fields_fold_into_metadata(self):
        row = {"doc_id": "a", "title": "T", "text": "body", "url": "https://x", "host": "x.com"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "docs.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            docs = load_documents(path)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].metadata, {"url": "https://x", "host": "x.com"})

    def test_existing_metadata_is_preserved_alongside_extras(self):
        row = {"doc_id": "a", "title": "T", "text": "body",
               "metadata": {"split": "demo"}, "host": "x.com"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "docs.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            docs = load_documents(path)
        self.assertEqual(docs[0].metadata, {"split": "demo", "host": "x.com"})

    def test_duplicate_doc_id_still_rejected(self):
        rows = [{"doc_id": "a", "title": "T", "text": "1"}, {"doc_id": "a", "title": "T", "text": "2"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "docs.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_documents(path)


    def write(self, tmp, rows):
        path = Path(tmp) / "docs.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    def test_conflicting_top_level_and_metadata_values_are_rejected(self):
        row = {"doc_id": "a", "title": "T", "text": "body", "metadata": {"split": "train"}, "split": "test"}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, r"docs.jsonl:1: \['split'\]"):
                load_documents(self.write(tmp, [row]))
            row["split"] = "train"  # the same value twice is fine
            self.assertEqual(load_documents(self.write(tmp, [row]))[0].metadata, {"split": "train"})

    def test_missing_title_reads_as_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_documents(self.write(tmp, [{"doc_id": "a", "text": "body"}]))[0].title, "")

    def test_wrong_types_are_reported_with_the_line(self):
        bad = [{"doc_id": 7, "title": "T", "text": "body"}, {"doc_id": "", "title": "T", "text": "body"},
               {"doc_id": "a", "title": "T"}, {"doc_id": "a", "title": "T", "text": "b", "metadata": ["x"]},
               {"doc_id": "a", "title": None, "text": "body"}]
        with tempfile.TemporaryDirectory() as tmp:
            for row in bad:
                with self.assertRaisesRegex(ValueError, "docs.jsonl:2:"):
                    load_documents(self.write(tmp, [{"doc_id": "ok", "title": "T", "text": "fine"}, row]))


if __name__ == "__main__":
    unittest.main()
