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


if __name__ == "__main__":
    unittest.main()
