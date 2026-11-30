# PII filter report

Forum (ugc) pages: words of person names found by Presidio (spaCy en_core_web_lg, PERSON) replaced with [NAME], except allow-list words (drugs, diseases, roles) and web addresses. Other pages unchanged.

| split | pages | passages | with a name: before → after | name spans: before → after | replaced | e-mail | phone | @handle |
|---|---|---|---|---|---|---|---|---|
| test | forum | 11,030 | 7,302 (66.2%) → 0 (0.0%) | 20,835 → 0 | 21,223 | 0 | 0 | 0 |
| test | other | 88,735 | not filtered | — | — | 1,202 | 2,745 | 691 |
| train | forum | 2,163 | 1,405 (65.0%) → 1 (0.0%) | 3,768 → 1 | 3,832 | 0 | 0 | 0 |
| train | other | 9,859 | not filtered | — | — | 91 | 218 | 60 |

E-mail, phone and @handle counts use the patterns of build_corpus.py, which masked them in forum pages when the corpus was built; the counts are the same before and after this filter. The name counts come from the same detector that does the replacing, so the "after" column only shows what that detector still finds; audit_sample.csv is for an independent manual check.
