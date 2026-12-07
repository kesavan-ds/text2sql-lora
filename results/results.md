| Model | Exact match | Execution accuracy |
|---|---|---|
| Base Qwen2.5-Coder-1.5B-Instruct | 4.0% | 39.8% |
| + LoRA fine-tuned | 76.0% | 84.0% |

Evaluated on 500 held-out test rows. Execution accuracy is computed on 332 rows
(rows whose gold query returns nothing on synthetic data are skipped).