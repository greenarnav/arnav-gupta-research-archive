# RestoreBench: does a deleted AI memory come back after a backup restore?

Runs the experiment proposed in "Deletion That Survives a Restore" (Gupta, 2026).
12,600 restores: 9 faults x 7 designs x 200 seeds, 60 synthetic memories each.

Run: `pip install numpy scikit-learn pandas`, then `python restorebench.py 200`, `python analyze.py`, `python scale.py`

## Share of restores where a deleted memory came back

| Fault planted | Plain restore, or tombstones inside the database | External filter | External filter + log check | Replay only | Full barrier |
|---|---|---|---|---|---|
| None | 100% | 0% | 0% | 0% | 0% |
| Deletion log incomplete (start, middle or end) | 100% | 100% | 0% (stays offline) | 0% (stays offline) | 0% (stays offline) |
| Another deletion arrives mid-restore | 100% | 0% | 0% | 100% | 0% |
| Old background job wakes up later | 100% | 0% | 0% | 100% | 0% |
| Unrecorded copy, same words | 100% | 100% | 100% | 100% | 0% |
| Unrecorded copy, reworded | 100% | 100% | 100% | 100% | **100%** |
| Copy outside the known read paths | 100% | 100% | 100% | 100% | **100%** |

With 200 seeds per cell, 0% means a 95% interval of 0 to 1.9%.

## What it shows
1. The simple design nearly matches the barrier. An external filter that also checks its log leaks only on unrecorded copies.
2. The barrier earns its cost in two places: it catches word-for-word unrecorded copies, and it keeps 100% of the unrelated facts in summaries. The filter keeps about 86%, because it hides a whole summary when one source is deleted.
3. Checking the log for gaps is not enough. If the newest entries are lost there is no gap to see, and the barrier without a separate count of deletions leaked in 100% of those cases (`barrier_contig` in the code; 16% when the start of the log was lost).
4. Nobody catches reworded copies or copies outside the known paths.
5. Barrier work grows with store size: see `scale.py`.

## Limits, to state in any paper
- Each fault is planted, so the percentages show which mechanism fails. They do not estimate how often this happens in real products.
- Memories and paraphrases are synthetic strings. No language model wrote the summaries.
- One storage setup (SQLite, full-text index, small vector index), one process.
- The probe searches for exact words. A meaning-based probe might catch reworded copies and was not tested.
- Short backup retention and complete-journal recovery, both named in the original paper, were not tested.
- The filter design could be improved by repairing summaries, which would remove much of the barrier's second advantage.

## AI assistance
Claude (Anthropic) wrote the code, ran the experiment and drafted this file. Disclose this under the venue's policy.
