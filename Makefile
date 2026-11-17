PYTHON ?= python3
export PYTHONPATH := src

CONFIG ?= configs/default.json
DATA ?= data/sample_docs.jsonl
OUT ?= outputs/demo
BATCH ?=
BATCH_FLAG = $(if $(BATCH),--batch-size $(BATCH),)

.PHONY: test track1 archive clean-archive

test:
	$(PYTHON) -m unittest discover -s tests

# Reusable: make track1 CONFIG=configs/qwen_llama.json DATA=data/sample_docs.jsonl OUT=outputs/demo [BATCH=10]
track1:
	$(PYTHON) -m geo_pipeline.cli track1 --config $(CONFIG) --data $(DATA) --out $(OUT) $(BATCH_FLAG)

# The 100-article T023 diabetes archive, rewritten (phi) + reranked (qwen) in batches of 10.
archive:
	$(MAKE) track1 CONFIG=configs/archive_t023.json DATA=data/archive/articles.jsonl OUT=outputs/archive BATCH=10

clean-archive:
	rm -rf outputs/archive
