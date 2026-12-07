
import re, random, sqlite3, time
import torch

SYSTEM = "You are a SQL expert. Given a table schema and a question, write one correct SQL query. Return only the SQL."

def build_messages(row, with_answer=True):
    user = f"Schema:\n{row['context']}\n\nQuestion: {row['question']}"
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]
    if with_answer:
        msgs.append({"role": "assistant", "content": row["answer"]})
    return msgs

def extract_sql(text):
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    if m:
        text = m.group(1)
    return text.strip().rstrip(";").strip()

def normalize(sql):
    return re.sub(r"\s+", " ", sql.strip().rstrip(";")).lower()

def build_db(context, gold, n_rows=30, seed=0):
    rng = random.Random(seed)
    conn = sqlite3.connect(":memory:")
    conn.executescript(context)
    strs = (re.findall(r"'([^']*)'", gold) + re.findall(r'"([^"]*)"', gold)
            + ["x", "y", "z"])
    nums = [float(n) if "." in n else int(n)
            for n in re.findall(r"\b\d+(?:\.\d+)?\b", gold)] + [1, 2, 3, 4, 5]
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")]
    for t in tables:
        cols = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
        for _ in range(n_rows):
            vals = []
            for c in cols:
                typ = (c[2] or "").upper()
                if any(k in typ for k in ("INT", "REAL", "FLOAT", "DOUBLE", "NUM", "DEC")):
                    vals.append(rng.choice(nums))
                else:
                    vals.append(rng.choice(strs))
            conn.execute(f'INSERT INTO "{t}" VALUES ({",".join("?" * len(cols))})', vals)
    return conn

def run_query(conn, sql, timeout=2.0):
    deadline = time.time() + timeout
    conn.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
    try:
        rows = conn.execute(sql).fetchall()
        return [tuple(round(v, 4) if isinstance(v, float) else v for v in r) for r in rows]
    except Exception:
        return None
    finally:
        conn.set_progress_handler(None, 0)

def exec_match(context, gold, pred):
    """True/False, or None if the example is not usable for execution scoring."""
    try:
        conn = build_db(context, gold)
    except Exception:
        return None
    g = run_query(conn, gold)
    if not g or all(v is None for r in g for v in r):
        conn.close()
        return None          # empty/NULL gold result tells us nothing
    p = run_query(conn, pred)
    conn.close()
    if p is None:
        return False
    if "order by" in gold.lower():
        return g == p
    return sorted(map(str, g)) == sorted(map(str, p))

def evaluate(rows, preds):
    em, ex, used = 0, 0, 0
    for r, p in zip(rows, preds):
        em += normalize(p) == normalize(r["answer"])
        res = exec_match(r["context"], r["answer"], p)
        if res is not None:
            used += 1
            ex += res
    return {"n": len(rows),
            "exact_match": round(em / len(rows), 4),
            "exec_acc": round(ex / max(used, 1), 4),
            "exec_evaluated": used,
            "exec_skipped": len(rows) - used}

@torch.no_grad()
def generate_batch(model, tok, rows, bs=16, max_new_tokens=128):
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        prompts = [tok.apply_chat_template(build_messages(r, False),
                   tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        texts = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        outs += [extract_sql(t) for t in texts]
    return outs