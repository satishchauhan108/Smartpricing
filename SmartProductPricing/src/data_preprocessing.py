 from __future__ import annotations

 import os
 import re
 from typing import Tuple, Optional, List

 import numpy as np
 import pandas as pd

 from .utils import text_cleaner, extract_ipq


 def _count_caps(s: str) -> int:
     return sum(1 for ch in s if ch.isupper())


 def _count_digits(s: str) -> int:
     return sum(1 for ch in s if ch.isdigit())


 def _has_brand(s: str) -> int:
     # Heuristic: contains a registered trademark or TM symbol or words like "brand"
     if re.search(r"\bbrand\b", s, re.IGNORECASE):
         return 1
     if "®" in s or "™" in s:
         return 1
     return 0


 def build_text_columns(df: pd.DataFrame, title_col: str, desc_col: str, ipq_col: str = "IPQ") -> pd.Series:
     title = df.get(title_col, pd.Series([""] * len(df)))
     desc = df.get(desc_col, pd.Series([""] * len(df)))
     ipq = df.get(ipq_col, pd.Series(["" for _ in range(len(df))]))
     text = title.fillna("").astype(str) + " " + desc.fillna("").astype(str) + " " + ipq.fillna("").astype(str)
     return text.apply(text_cleaner)


 def preprocess_dataframe(
     df: pd.DataFrame,
     title_col: str = "title",
     desc_col: str = "description",
     image_col: str = "image_link",
 ) -> pd.DataFrame:
     d = df.copy()

     # Clean and derive IPQ from title/description
     d["title"] = d.get(title_col, "").fillna("").astype(str)
     d["description"] = d.get(desc_col, "").fillna("").astype(str)

     # Extract IPQ: prefer explicit column if present, else regex from text
     if "IPQ" not in d.columns:
         d["IPQ"] = d["title"].fillna("").astype(str) + " " + d["description"].fillna("").astype(str)
         d["IPQ"] = d["IPQ"].apply(extract_ipq)

     # Text cleaning columns
     d["title_clean"] = d["title"].apply(text_cleaner)
     d["description_clean"] = d["description"].apply(text_cleaner)

     # Extra features
     d["title_length"] = d["title_clean"].apply(lambda s: len(s))
     d["num_caps"] = d["title"].apply(_count_caps)
     d["num_digits"] = d["title"].apply(_count_digits)
     d["has_brand"] = d["title"].apply(_has_brand)

     # Handle missing values
     num_cols = ["title_length", "num_caps", "num_digits", "has_brand"]
     for c in num_cols:
         d[c] = d[c].fillna(0)
     # IPQ numeric
     d["IPQ"] = pd.to_numeric(d["IPQ"], errors="coerce").fillna(0).astype(int)

     # Image link presence
     d["image_link"] = d.get(image_col, "").fillna("").astype(str)
     d["has_image"] = (d["image_link"].str.len() > 0).astype(int)

     return d


 if __name__ == "__main__":
     # Simple smoke test if run directly
     sample = pd.DataFrame(
         {
             "title": ["ACME Brand Toothbrush Pack of 3", "Deluxe Soap™ 2 count"],
             "description": ["<p>Soft bristles.</p>", "Gentle on skin."],
             "image_link": ["", ""],
         }
     )
     out = preprocess_dataframe(sample)
     print(out.head())



