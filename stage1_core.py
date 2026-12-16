import json, os
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

class LineItem(BaseModel):
    name: str
    qty: float
    price: float

class Invoice(BaseModel):
    vendor: str
    date: str | None = None
    items: list[LineItem]
    total: float

client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")

raw_receipt = """
BLUE TOKAI COFFEE ROASTERS
Date: 14-12-2026
2x Iced Pour Over   440.00
1x Almond Croissant 220.00
Tax included. GRAND TOTAL Rs. 660.00
"""

# schema-injected prompt -> teacher call -> strict validation -> jsonl
sys_prompt = f"Extract invoice fields as strict JSON matching this schema:\n{json.dumps(Invoice.model_json_schema())}"
res = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    temperature=0,
    response_format={"type": "json_object"},
    messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": raw_receipt}],
)
parsed = Invoice.model_validate_json(res.choices[0].message.content)

row = {"messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": raw_receipt}, {"role": "assistant", "content": parsed.model_dump_json()}]}
with open("train.jsonl", "a") as f:
    f.write(json.dumps(row) + "\n")
print("ok:", parsed.model_dump_json())