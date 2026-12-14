# M1c: MTSamples EDA

Demo inputs only: no gold labels, never used for training or evaluation.

## Rows

| step | rows |
|---|---|
| raw rows | 4999 |
| non-empty transcription | 4966 |
| unique transcription | 2357 |

Removed: 33 empty, 2609 duplicates (exact match after stripping). 2148 unique notes are listed under more than one specialty.

## Top 15 specialties

Unique notes per specialty; a note counts under each of its specialties.

| specialty | notes |
|---|---|
| Surgery | 1088 |
| Consult - History and Phy. | 516 |
| Cardiovascular / Pulmonary | 371 |
| Orthopedic | 355 |
| Radiology | 273 |
| General Medicine | 259 |
| Gastroenterology | 224 |
| Neurology | 223 |
| SOAP / Chart / Progress Notes | 166 |
| Urology | 156 |
| Obstetrics / Gynecology | 155 |
| Discharge Summary | 108 |
| ENT - Otolaryngology | 96 |
| Neurosurgery | 94 |
| Hematology - Oncology | 90 |

## Note length (words)

| set | notes | min | mean | median | p95 | max |
|---|---|---|---|---|---|---|
| all unique | 2357 | 1 | 458 | 389 | 1032 | 3029 |
| demo | 30 | 150 | 465 | 489 | 953 | 1029 |

## Demo set

Seeded sample of notes with 150 to 1200 words.

| group | notes |
|---|---|
| cardiology | 5 |
| neurology | 5 |
| oncology/hematology | 5 |
| orthopedics | 5 |
| radiology | 5 |
| surgery | 5 |
