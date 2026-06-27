"""Send one image to a vLLM OpenAI-compatible endpoint and parse the defect JSON."""
from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from openai import OpenAI
from PIL import Image

from .schema import DefectResult, GUIDED_JSON_SCHEMA


@dataclass
class Prediction:
    image: str
    ok: bool
    latency_s: float
    result: Optional[DefectResult] = None
    raw_text: str = ""
    error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


def encode_image(path: Path, max_side: int = 1024) -> str:
    """Load, optionally downscale, and return a base64 data URI (JPEG)."""
    img = Image.open(path).convert("RGB")
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((int(img.width * scale), int(img.height * scale)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class DefectClient:
    def __init__(self, base_url: str, model: str, prompt: str, max_side: int = 1024,
                 max_tokens: int = 96, timeout: float = 120.0):
        self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout)
        self.model = model
        self.prompt = prompt
        self.max_side = max_side
        self.max_tokens = max_tokens

    def predict(self, image_path: Path) -> Prediction:
        try:
            data_uri = encode_image(image_path, self.max_side)
        except Exception as e:  # unreadable / corrupt image
            return Prediction(image=image_path.name, ok=False, latency_s=0.0,
                              error=f"image-encode: {e}")

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": self.prompt},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        }]

        t0 = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.0,
                max_tokens=self.max_tokens,
                extra_body={"guided_json": GUIDED_JSON_SCHEMA},
            )
        except Exception as e:
            return Prediction(image=image_path.name, ok=False,
                              latency_s=time.perf_counter() - t0, error=str(e))
        latency = time.perf_counter() - t0

        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        pt = getattr(usage, "prompt_tokens", 0) or 0
        ct = getattr(usage, "completion_tokens", 0) or 0
        try:
            result = DefectResult.model_validate_json(text)
            return Prediction(image=image_path.name, ok=True, latency_s=latency,
                              result=result, raw_text=text, prompt_tokens=pt,
                              completion_tokens=ct)
        except Exception as e:
            return Prediction(image=image_path.name, ok=False, latency_s=latency,
                              raw_text=text, error=f"json-parse: {e}",
                              prompt_tokens=pt, completion_tokens=ct)
