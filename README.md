# Text-to-SQL with LoRA: fine-tuning Qwen2.5-Coder-1.5B on a free T4 GPU

Fine-tunes a small open LLM with QLoRA so it turns an English question plus a table schema into a SQL query. The project compares the base model with the fine-tuned model on held-out questions using exact match and execution accuracy.

**Adapter on Hugging Face:**[kesavan7777/qwen2.5-coder-1.5b-text2sql-lora](https://huggingface.co/kesavan7777/qwen2.5-coder-1.5b-text2sql-lora)
**Demo:** see screenshots below (Gradio app, `src/app.py`)

## Results

Evaluated on 500 held-out questions never used in training.

| Metric | Base Qwen2.5-Coder-1.5B-Instruct | + LoRA adapter (this project) |
|---|---|---|
| Exact match | 4.0% | **76.0%** |
| Execution accuracy* | 39.8% | **84.0%** |
| Failed questions (of 500) | 200 | **53** |

*Execution accuracy is scored on the 332 of 500 test rows whose gold query returns a non-empty result on a synthetic SQLite database built from each schema. The other 168 rows are skipped because they cannot be scored this way.

![Base vs LoRA](results/comparison.png)

### Where the failures went

| Failure type | Base | Fine-tuned |
|---|---|---|
| Value / spelling (casing, quoting, literal wording) | 92 | 11 |
| Aggregation (COUNT / SUM / AVG choice) | 40 | 27 |
| Other | 34 | 7 |
| Invalid SQL | 22 | 1 |
| DISTINCT | 8 | 3 |
| Join | 4 | 4 |

Failure buckets are assigned by simple rules (see `notebooks/05_eval.ipynb`), so treat them as a close approximation.

**Key finding:** the base model already writes reasonable SQL. Most of its failures come from not following this dataset's conventions (string casing, quoting, literal wording), and LoRA fixes most of that. Of the 53 remaining failures, 27 are aggregation choices. Only 62% of "How many ..." training questions use `COUNT` in their gold SQL, so the labels are inconsistent and no model can match all of them.

## Approach

| Item | Choice |
|---|---|
| Base model | Qwen/Qwen2.5-Coder-1.5B-Instruct |
| Dataset | b-mc2/sql-create-context (question, CREATE TABLE schema, gold SQL) |
| Data | about 8k train, 500 val, 500 test; training rows whose question appears in val/test removed; examples longer than the 99th-percentile length filtered out, not truncated |
| Method | QLoRA: 4-bit NF4 base model, fp16 compute (T4 has no bf16) |
| LoRA config | r=16, alpha=32, dropout=0.05, all attention and MLP projection layers |
| Training | 2 epochs, effective batch 16, lr 2e-4 cosine, 8-bit paged AdamW, gradient checkpointing |
| Loss | Computed on the SQL answer only (prompt/completion format), not on the schema or question |
| Hardware | Free Colab T4, driven from VS Code |
| Trainable parameters: 18,464,768 || all params: 1,562,179,072 || trainable%: 1.1820 |

The same prompt template (`src/t2s_utils.py`) is used for training, evaluation and the demo.

### Evaluation

- **Exact match:** normalized string equality with the gold SQL.
- **Execution accuracy:** build an in-memory SQLite database from each schema, fill it with synthetic rows (reusing literals from the gold query so filters match), run both queries, and compare results. Row order is only enforced when the gold query has `ORDER BY`.
- The evaluator was sanity-checked by scoring the gold queries against themselves (1.0 on both metrics).

## Demo
![alt text](image-1.png)

Run locally or in Colab:
```bash
pip install -r requirements.txt
ADAPTER=kesavan7777/qwen2.5-coder-1.5b-text2sql-lora python src/app.py
```

## Repo layout

```
notebooks/
  01_setup_data.ipynb   environment check, token, model download test
  02_data_prep.ipynb    dataset, prompt template, splits, length check
  03_baseline.ipynb     evaluator + base model scores
  04_train.ipynb        QLoRA fine-tuning
  05_eval.ipynb         fine-tuned scores, error analysis, chart
  06_demo.ipynb         push adapter to Hugging Face, launch demo
src/
  t2s_utils.py          prompt, SQL extraction, execution-accuracy evaluator
  app.py                Gradio demo
results/                metrics JSON, comparison chart, error breakdown, training log
```

## Limitations

- Single-table questions (WikiSQL style). Not evaluated on multi-join benchmarks such as Spider; the model is not expected to handle complex joins.
- Execution accuracy uses synthetic rows, so it can over-credit two different queries that happen to agree on fake data.
- The dataset reuses table schemas, so some test tables also appear in training. A split by table would be stricter.
- Gold labels are inconsistent in places (COUNT vs no COUNT, string casing), which caps achievable accuracy.
- Hyperparameters were not tuned (standard QLoRA settings, single run, single seed).

## Next steps

- Hold out entire tables for a stricter test split
- Evaluate on Spider (dev) to measure generalization to joins
- Ablate LoRA rank (8 / 16 / 32) and learning rate
- Add schema-aware self-correction: run the generated SQL and retry on error
