SYSTEM = "You are a SQL expert. Given a table schema and a question," \
" write one correct SQL query. Return only the SQL."

def build_messages(row, with_answer=True):
    user = f"Schema:\n{row['context']}\n\nQuestion: {row['question']}"
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]
    if with_answer:
        msgs.append({"role": "assistant", "content": row["answer"]})
    return msgs