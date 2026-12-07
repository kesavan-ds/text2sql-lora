
import os, sys, sqlite3, torch, gradio as gr
sys.path.append(os.path.dirname(__file__))
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from t2s_utils import build_messages, extract_sql

BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ADAPTER = os.environ.get("ADAPTER", "/content/drive/MyDrive/text2sql-lora/adapter")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=dtype).to(device)
model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().eval()

def predict(schema, question):
    row = {"context": schema, "question": question}
    prompt = tok.apply_chat_template(build_messages(row, False),
                                     tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=128, do_sample=False)
    sql = extract_sql(tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True))
    try:                                   # check the SQL is valid for this schema
        conn = sqlite3.connect(":memory:")
        conn.executescript(schema)
        conn.execute("EXPLAIN " + sql)
        status = "Valid SQL for this schema"
    except Exception as e:
        status = f"Check this query: {e}"
    return sql, status

examples = [
    ["CREATE TABLE employees (id INT, name VARCHAR, department VARCHAR, salary INT)",
     "What is the highest salary in the sales department?"],
    ["CREATE TABLE matches (id INT, home_team VARCHAR, away_team VARCHAR, home_score INT, away_score INT, year INT)",
     "How many matches did the home team win in 2019?"],
]

demo = gr.Interface(
    fn=predict,
    inputs=[gr.Textbox(lines=6, label="Table schema (CREATE TABLE ...)"),
            gr.Textbox(lines=2, label="Question")],
    outputs=[gr.Code(language="sql", label="Generated SQL"),
             gr.Textbox(label="Validity check")],
    examples=examples,
    title="Text-to-SQL (Qwen2.5-Coder-1.5B + LoRA)",
    description="Paste a CREATE TABLE schema, ask a question in English, get SQL. Single-table queries work best.",
)

if __name__ == "__main__":
    demo.launch()