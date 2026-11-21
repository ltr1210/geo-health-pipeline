# Shared passage corpus

`v1/` holds 111,787 cleaned passages (title + first ~500 words) from the team's crawl of 160,934 health pages,
in the pipeline's document schema, as three gzip JSONL shards of about 45 MB each (134 MB in all), plus
`manifest.json` (counts for every cleaning step, sha256 of every shard) and `cleaning_report.md` (the same
numbers as tables, and the train/test count of every topic).

| split | passages | use |
|---|---|---|
| train | 12,022 | Track 1 pool: topic from the page title or URL, at least 10 per topic |
| test | 99,765 | Track 2 retrieval corpus |

## Get it

```bash
python -I scripts/get_corpus.py verify                       # shards present and unchanged?
python -I scripts/get_corpus.py fetch --release corpus-v1    # if the shards live in a GitHub release (gh auth login)
python -I scripts/get_corpus.py fetch --from ~/Downloads/v1  # if they were shared another way
```

Then turn it into pipeline inputs:

```bash
python -I scripts/get_corpus.py export --split test --out work/test.jsonl         # Track 2 --test-data
python -I scripts/get_corpus.py export --split all --out work/corpus_all.jsonl    # step A BM25 gate
python -I scripts/get_corpus.py tap --per-topic 10 --out work/tap-v1              # Track 1 inputs
```

`data/tap/` already holds the Track 1 inputs built this way: `v1` (1,000 passages, 10 per topic), `pilot100`
(1 per topic) and `pilot20` (every fifth topic). Each has `train.jsonl`, `queries.jsonl` (one of the topic's
questions per passage, picked by BM25 with the ten intents used evenly) and `selection.json`.

## How it was cleaned

`scripts/build_corpus.py` (run by the data owner on the crawl output; teammates do not need it):

1. one row per doc_id (a later live copy wins over an archive copy, MedlinePlus XML summaries over HTML);
2. drop non-articles: sign-in, search-result and error pages, bot walls, 1,815 staff profile pages;
3. assign topics with aliases that belong to one topic only (title, then URL, then first 500 words). Shared
   aliases such as "Blood Pressure" (high and low blood pressure) are ignored. Drop the 38,007 pages that
   mention no topic;
4. remove template lines (a short line on at least 20% of one host's pages; list items are kept);
5. drop 7,835 exact duplicates and 1,063 near duplicates (MinHash, Jaccard >= 0.9). The copy kept comes
   from the most authoritative group (gov, seed, academic, MedlinePlus-linked, commercial, supplement,
   forum);
6. cut to the pipeline's passage (`textutils.to_passage`, 500 words to the next sentence end);
7. in forum pages, mask e-mail addresses, phone numbers and @handles;
8. split per topic, as in the table above.

Rebuilding from the same crawl gives byte-identical shards (fixed gzip timestamps, deterministic order).

## Use and limits

- The text is third-party web content collected for this course project (CMU 14-713). Keep the repository
  private and do not redistribute the shards.
- Forum pages (13,193 passages, `metadata.group == "ugc"`) are personal health accounts. Masking removes
  e-mail addresses, phone numbers and handles, not names written in prose. `build_corpus.py --ugc exclude`
  builds a version without them.
- Topics come from string matching, not from human labels. The 378 MedlinePlus summaries that match no topic
  stay as Track 2 documents (`metadata.topic` null).
