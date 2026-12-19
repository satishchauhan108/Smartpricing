 import re
 import os
 import html
 import time
 import string
 from typing import Optional, Iterable, Tuple

 import numpy as np
 import requests


 def safe_mkdir(path: str) -> None:
     if path and not os.path.exists(path):
         os.makedirs(path, exist_ok=True)


 def download_images(urls: Iterable[str], dest_dir: str, timeout: float = 10.0) -> Tuple[int, int]:
     safe_mkdir(dest_dir)
     success, failed = 0, 0
     headers = {"User-Agent": "smart-pricing-bot/1.0"}
     for idx, url in enumerate(urls):
         if not isinstance(url, str) or not url.strip():
             failed += 1
             continue
         try:
             resp = requests.get(url, headers=headers, timeout=timeout, stream=True)
             if resp.status_code != 200:
                 failed += 1
                 continue
             ext = ".jpg"
             ct = resp.headers.get("Content-Type", "").lower()
             if "png" in ct:
                 ext = ".png"
             elif "jpeg" in ct:
                 ext = ".jpg"
             fname = os.path.join(dest_dir, f"img_{idx}{ext}")
             with open(fname, "wb") as f:
                 for chunk in resp.iter_content(chunk_size=8192):
                     if chunk:
                         f.write(chunk)
             success += 1
             time.sleep(0.01)
         except Exception:
             failed += 1
     return success, failed


 _IPQ_REGEX = re.compile(r"\b(\d+)\s*(pack|pk|pcs|pieces|ct|count)\b", re.IGNORECASE)


 def extract_ipq(text: Optional[str]) -> Optional[int]:
     if not text:
         return None
     m = _IPQ_REGEX.search(text)
     if m:
         try:
             return int(m.group(1))
         except Exception:
             return None
     return None


 _HTML_TAG = re.compile(r"<[^>]+>")
 _PUNCT_TABLE = str.maketrans("", "", string.punctuation)


 def text_cleaner(text: Optional[str]) -> str:
     if text is None:
         return ""
     text = html.unescape(str(text))
     text = _HTML_TAG.sub(" ", text)
     text = text.translate(_PUNCT_TABLE)
     text = re.sub(r"\s+", " ", text).strip().lower()
     return text


 def smape(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
     y_true, y_pred = np.array(y_true, dtype=float), np.array(y_pred, dtype=float)
     denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
     denom[denom == 0] = 1e-8
     return float(np.mean(np.abs(y_pred - y_true) / denom))



