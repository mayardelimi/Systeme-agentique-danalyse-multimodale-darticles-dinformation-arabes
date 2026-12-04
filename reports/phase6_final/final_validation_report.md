# Phase 6: Final System Validation Report

## Live End-to-End Validation Scenarios (`http://127.0.0.1:8000/api/analyze`)
| Scenario | HTTP | Schema Valid | Text Cat | Visual Cat | CLIP Sim | Coherence | Alerts | Latency (ms) |
|---|---:|---|---|---|---:|---|---:|---:|
| 1_coherent_matched | 200 | True | finance | finance | 0.2922 | coherence_elevee | 4 | 70770.9 |
| 2_contradictory_mismatch | 200 | True | politics | sports | 0.2173 | coherence_faible | 12 | 157815.3 |
| 3_generic_image | 200 | True | tech | generic | 0.2058 | indeterminee | 12 | 155390.1 |
| 4_missing_image | 200 | True | finance | None | None | indeterminee | 10 | 128908.9 |
| 5_invalid_image | 400 | False | None | None | None | None | 0 | 42.1 |
| 6_empty_article | 400 | False | None | None | None | None | 0 | 9.7 |
| 7_amina_bbc_politics | 200 | True | politics | None | None | indeterminee | 10 | 131121.1 |
| 8_amina_youm7_sport | 200 | True | sports | None | None | indeterminee | 9 | 133470.6 |