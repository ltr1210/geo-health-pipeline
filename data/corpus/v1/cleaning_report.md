# Corpus v1 — cleaning report

111,787 passages from 160,934 crawled pages (docs.jsonl, medlineplus_xml_docs.jsonl). Created 2026-11-21T04:18:25Z.

| step | removed | kept |
|---|---|---|
| one row per doc_id | 350 | 160,584 |
| not articles | 1,888 | 158,696 |
| no topic in title, URL or first 500 words | 38,007 | 120,689 |
| too short after boilerplate removal | 4 | 120,685 |
| exact duplicates | 7,835 | 112,850 |
| near duplicates (Jaccard >= 0.9) | 1,063 | 111,787 |

Not articles: {'title: sign-in, search, error or listing page': 70, 'staff profile page': 1815, 'bot or JavaScript wall': 3}.

Topic source of kept passages: {'title': 57066, 'text': 54322, 'url': 8923, None: 378}. Shared aliases ignored: blood pressure, familial combined hyperlipidemia, healthy sleep, hyperlipidemia, inflammatory bowel disease, insulin resistance syndrome, medicinal herbs, metabolic syndrome x, orthostatic hypotension, shy-drager syndrome, syndrome x (metabolic), teas, herbal, teas, medicinal, vascular headache.

Boilerplate: 135,198 template lines removed on 105 hosts (examples per host in manifest.json).

Forum pages: 199 pages had 264 e-mail addresses, phone numbers or @handles masked. Forum posts are personal health accounts; the masking does not remove names written in prose.

Split: train 12,022 (Track 1 pool, topic from title or URL), test 99,765 (Track 2 corpus).

| group | passages |
|---|---|
| commercial_publisher | 40,173 |
| academic_nonprofit | 18,801 |
| medlineplus_linked | 15,683 |
| ugc | 13,193 |
| supplement_wellness | 12,336 |
| gov | 9,829 |
| seed | 1,772 |

| topic | name | train | test |
|---|---|---|---|
| T001 | Fatigue | 171 | 3,395 |
| T002 | Insomnia | 140 | 1,042 |
| T003 | Obstructive sleep apnea | 117 | 842 |
| T004 | Sleep deprivation | 15 | 191 |
| T005 | Circadian rhythm sleep disorders | 11 | 167 |
| T006 | Restless legs syndrome | 65 | 326 |
| T007 | Narcolepsy | 53 | 247 |
| T008 | Sleep hygiene | 47 | 422 |
| T009 | Shift work sleep disorder | 10 | 55 |
| T010 | Jet lag | 10 | 66 |
| T011 | Gastroesophageal reflux disease | 225 | 1,570 |
| T012 | Irritable bowel syndrome | 159 | 904 |
| T013 | Indigestion | 52 | 446 |
| T014 | Constipation | 175 | 1,231 |
| T015 | Bloating | 120 | 831 |
| T016 | Diarrhea | 150 | 1,688 |
| T017 | Lactose intolerance | 24 | 113 |
| T018 | Celiac disease | 217 | 999 |
| T019 | Crohn's disease | 64 | 397 |
| T020 | Ulcerative colitis | 174 | 1,173 |
| T021 | Obesity | 293 | 3,042 |
| T022 | Weight management | 540 | 4,041 |
| T023 | Type 2 diabetes | 181 | 1,521 |
| T024 | Prediabetes | 35 | 187 |
| T025 | Insulin resistance | 22 | 198 |
| T026 | Metabolic syndrome | 21 | 126 |
| T027 | Fatty liver disease | 69 | 400 |
| T028 | Hypothyroidism | 83 | 835 |
| T029 | Hyperthyroidism | 71 | 591 |
| T030 | Gestational diabetes | 40 | 256 |
| T031 | High blood pressure | 265 | 3,231 |
| T032 | High cholesterol | 256 | 2,140 |
| T033 | High triglycerides | 29 | 158 |
| T034 | Atrial fibrillation | 122 | 668 |
| T035 | Coronary heart disease | 72 | 603 |
| T036 | Heart failure | 167 | 1,305 |
| T037 | Peripheral artery disease | 59 | 618 |
| T038 | Deep vein thrombosis | 62 | 810 |
| T039 | Low blood pressure | 32 | 329 |
| T040 | Postural orthostatic tachycardia syndrome | 47 | 296 |
| T041 | Knee osteoarthritis | 175 | 1,209 |
| T042 | Rheumatoid arthritis | 173 | 1,141 |
| T043 | Low back pain | 186 | 1,314 |
| T044 | Neck pain | 75 | 507 |
| T045 | Osteoporosis | 177 | 1,111 |
| T046 | Gout | 77 | 422 |
| T047 | Fibromyalgia | 106 | 616 |
| T048 | Tendinitis | 40 | 305 |
| T049 | Plantar fasciitis | 35 | 238 |
| T050 | Muscle atrophy | 57 | 367 |
| T051 | Acne | 187 | 1,296 |
| T052 | Atopic dermatitis | 244 | 1,490 |
| T053 | Psoriasis | 241 | 1,263 |
| T054 | Rosacea | 81 | 504 |
| T055 | Dry skin | 129 | 763 |
| T056 | Hair loss | 174 | 948 |
| T057 | Dandruff | 27 | 170 |
| T058 | Sun protection | 147 | 1,552 |
| T059 | Hyperpigmentation | 10 | 79 |
| T060 | Hives | 99 | 667 |
| T061 | Asthma | 387 | 3,206 |
| T062 | Chronic obstructive pulmonary disease | 175 | 1,053 |
| T063 | Allergic rhinitis | 59 | 460 |
| T064 | Chronic sinusitis | 45 | 296 |
| T065 | Food allergy | 111 | 1,133 |
| T066 | Chronic cough | 152 | 1,435 |
| T067 | Long COVID | 74 | 367 |
| T068 | Acute bronchitis | 29 | 151 |
| T069 | Common cold | 14 | 153 |
| T070 | Anaphylaxis | 28 | 253 |
| T071 | Generalized anxiety disorder | 412 | 4,408 |
| T072 | Depression | 422 | 3,305 |
| T073 | Stress management | 47 | 472 |
| T074 | Burnout | 45 | 383 |
| T075 | Online psychotherapy | 106 | 811 |
| T076 | Adult ADHD | 347 | 5,802 |
| T077 | Memory problems | 214 | 2,299 |
| T078 | Mild cognitive impairment | 17 | 130 |
| T079 | Migraine | 261 | 1,389 |
| T080 | Tension headache | 201 | 1,524 |
| T081 | Iron deficiency anemia | 147 | 1,032 |
| T082 | Vitamin B12 deficiency | 127 | 820 |
| T083 | Vitamin D deficiency | 162 | 910 |
| T084 | Magnesium deficiency | 222 | 1,654 |
| T085 | Calcium intake | 125 | 1,014 |
| T086 | Dietary fiber | 148 | 1,756 |
| T087 | Protein requirements | 395 | 5,607 |
| T088 | Dehydration | 58 | 575 |
| T089 | Vitamin C supplements | 54 | 419 |
| T090 | Folate | 57 | 413 |
| T091 | Melatonin | 57 | 344 |
| T092 | Probiotics | 115 | 707 |
| T093 | Omega-3 supplements | 97 | 601 |
| T094 | Turmeric supplements | 82 | 439 |
| T095 | Ashwagandha | 21 | 114 |
| T096 | Valerian | 10 | 46 |
| T097 | Cranberry supplements | 44 | 264 |
| T098 | Glucosamine and chondroitin | 18 | 97 |
| T099 | Coenzyme Q10 supplements | 22 | 103 |
| T100 | Rhodiola | 10 | 20 |
| none | no topic | 0 | 378 |

Course research only (CMU 14-713). Third-party text: keep the repository private; do not redistribute.
