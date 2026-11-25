import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from geo_pipeline.cli import main
from geo_pipeline.geo_defender import ShieldGenerator
from geo_pipeline.types import Document


class GeoDefenderTests(unittest.TestCase):
    def test_track2_pairs_each_condition_with_shield_results(self):
        reference = ModuleType("geo_defender.reranker")

        class ReferenceReranker:
            def __init__(self, *, adapter_path, load_in_4bit, trust_remote_code):
                json.loads((adapter_path / "adapter_config.json").read_text(encoding="utf-8"))
                if not (adapter_path / "adapter_model.safetensors").is_file():
                    raise FileNotFoundError("Adapter weights were not staged")

            def score(self, query, document):
                return float("LHA-7731" not in document)

        reference.ShieldReranker = ReferenceReranker
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "adapter_config.json").write_text("{}", encoding="utf-8-sig")
            (root / "adapter_model.safetensors").touch()
            config = json.loads(Path("configs/default.json").read_text())
            config["geo_defender"] = {"adapter_path": tmp, "load_in_4bit": False}
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            argv = ["geo-pipeline", "track2", "--config", str(config_path), "--out", tmp]
            with patch.dict(sys.modules, {reference.__name__: reference}), patch.object(sys, "argv", argv):
                main()
            results = json.loads((root / "track2_results.json").read_text())
            for name in ("baseline", "clean_geo", "synthetic_attack"):
                defended = results[f"{name}_geo_defender"]
                self.assertEqual(results[name]["retrieved_ids"], defended["retrieved_ids"])
            self.assertEqual(set(results["baseline_geo_defender"]["reranker_scores"].values()), {1.0})
            self.assertNotEqual(results["baseline"]["reranker_scores"],
                                results["baseline_geo_defender"]["reranker_scores"])
            self.assertEqual(results["clean_geo_trained"], results["clean_geo_trained_geo_defender"])
            manifest = json.loads((root / "run_config.json").read_text())
            self.assertEqual(manifest["geo_defender"]["reranker"]["backend"], "geo_defender_shield")

    def test_tfsg_maps_citations_to_corpus_ids(self):
        reference = ModuleType("geo_defender.tfsg.inference")

        def generate_answer(**kwargs):
            self.assertEqual(kwargs["documents"], [{"text": "First"}, {"text": "Second"}])
            return {"answer": "Supported by the second source [2]."}

        reference.generate_answer = generate_answer
        with TemporaryDirectory() as tmp:
            library = Path(tmp) / "library.json"
            library.write_text(json.dumps({"rules": [{"action": "keep"}]}))
            with patch.dict(sys.modules, {reference.__name__: reference}), patch.dict(
                "os.environ", {"GENERATOR_API_KEY": "test-key"}
            ):
                generator = ShieldGenerator(str(library), "test-model")
            docs = [Document("a", "", "First"), Document("b", "", "Second")]
            self.assertEqual(generator.generate("Question", docs).citations, ["b"])
