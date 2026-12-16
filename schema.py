import json
from pydantic import BaseModel, Field

class LineItem(BaseModel):
    name: str
    qty: float = 1.0
    price: float

class Receipt(BaseModel):
    items: list[LineItem] = Field(min_length=1)
    subtotal: float | None = None
    tax: float | None = None
    discount: float | None = None
    total: float

# compact schema json to save prompt tokens during training and serving
SCHEMA_STR = json.dumps(Receipt.model_json_schema(), separators=(",", ":"))

SYSTEM_PROMPT = (
    "Extract receipt fields as strict JSON matching this schema. "
    "Use plain numbers with no currency symbols or thousands separators "
    "(e.g. '25.000' or '25,000' -> 25000.0). Use null if subtotal, tax, or discount is not printed.\n"
    f"{SCHEMA_STR}"
)