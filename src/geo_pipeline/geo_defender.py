"""Adapters for the released GEO Defender inference components."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .backends import AnswerGenerator, Reranker
from .llama_generator import parse_answer
from .types import Answer, Document


class ShieldReranker:
    def __init__(self, adapter_path: str, load_in_4bit: bool = True):
        path = Path(adapter_path)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if not (path / name).is_file():
                raise FileNotFoundError(path / name)
        try:
            from geo_defender.reranker import ShieldReranker as ReferenceReranker
        except ImportError as exc:
            raise ImportError("Install the GEO Defender package as described in README.md") from exc
        config = (path / "adapter_config.json").read_bytes()
        # The released config has a UTF-8 BOM, which PEFT's JSON loader rejects.
        has_bom = config.startswith(b"\xef\xbb\xbf")
        with TemporaryDirectory() if has_bom else nullcontext() as staging:
            load_path = path
            if staging:
                load_path = Path(staging)
                (load_path / "adapter_config.json").write_bytes(config[3:])
                weights = path / "adapter_model.safetensors"
                (load_path / weights.name).symlink_to(weights.resolve())
            self.reranker = ReferenceReranker(
                adapter_path=load_path, load_in_4bit=load_in_4bit, trust_remote_code=False
            )
        self.metadata = {
            "backend": "geo_defender_shield",
            "base_model": "Qwen/Qwen3-Reranker-0.6B",
            "adapter_path": str(path.resolve()),
            "load_in_4bit": load_in_4bit,
        }

    def score(self, query: str, doc: Document) -> float:
        return self.reranker.score(query, doc.text)


class ShieldGenerator:
    def __init__(self, experience_library: str, model: str,
                 api_key_env: str = "GENERATOR_API_KEY", base_url: str | None = None):
        self.api_key = os.getenv(api_key_env)
        if not self.api_key:
            raise ValueError(f"Set the TFSG API credential in {api_key_env}")
        path = Path(experience_library)
        self.library = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(self.library, dict) or not self.library.get("rules"):
            raise ValueError("TFSG requires an experience library with rules")
        from geo_defender.tfsg.inference import generate_answer

        self.generate_answer = generate_answer
        self.model = model
        self.base_url = base_url
        self.metadata = {
            "backend": "geo_defender_tfsg",
            "model": model,
            "experience_library": str(path.resolve()),
        }

    def generate(self, query: str, docs: list[Document]) -> Answer:
        if not docs:
            return Answer("No source documents were retrieved.", [])
        result = self.generate_answer(
            query=query, documents=[{"text": doc.text} for doc in docs],
            library=self.library, model=self.model, api_key=self.api_key,
            base_url=self.base_url,
        )
        return parse_answer(result["answer"], docs)


def build_geo_defender(config: dict, generator: AnswerGenerator) -> tuple[Reranker, AnswerGenerator]:
    generation_options = config.get("tfsg")
    defended_generator = ShieldGenerator(**generation_options) if generation_options is not None else generator
    shield_options = {key: value for key, value in config.items() if key != "tfsg"}
    return ShieldReranker(**shield_options), defended_generator
