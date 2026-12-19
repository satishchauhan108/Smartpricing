 from __future__ import annotations

 import os
 from dataclasses import dataclass
 from typing import Optional, List, Dict, Any, Tuple

 import numpy as np
 import pandas as pd
 from joblib import dump, load

 from sklearn.feature_extraction.text import TfidfVectorizer
 from sklearn.decomposition import TruncatedSVD
 from sklearn.pipeline import Pipeline
 from sklearn.preprocessing import StandardScaler
 from scipy.sparse import hstack, csr_matrix

 import torch
 from transformers import CLIPProcessor, CLIPModel
 from PIL import Image
 import requests
 from io import BytesIO


 @dataclass
 class TextConfig:
     use_sentence_transformer: bool = False
     sentence_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
     tfidf_max_features: int = 50000
     tfidf_ngram_min: int = 1
     tfidf_ngram_max: int = 2
     svd_components: int = 256


 @dataclass
 class ImageConfig:
     enable: bool = True
     model_name: str = "openai/clip-vit-base-patch32"
     image_size: int = 224
     batch_size: int = 16
     num_workers: int = 0


 class MultimodalPreprocessor:
     def __init__(self, text_cfg: TextConfig, image_cfg: ImageConfig):
         self.text_cfg = text_cfg
         self.image_cfg = image_cfg
         self.text_pipe: Optional[Pipeline] = None
         self.scaler: Optional[StandardScaler] = None
         self.clip_model: Optional[CLIPModel] = None
         self.clip_processor: Optional[CLIPProcessor] = None

     def _ensure_text_pipeline(self):
         if self.text_pipe is None:
             tfidf = TfidfVectorizer(
                 max_features=self.text_cfg.tfidf_max_features,
                 ngram_range=(self.text_cfg.tfidf_ngram_min, self.text_cfg.tfidf_ngram_max),
                 min_df=2,
             )
             svd = TruncatedSVD(n_components=self.text_cfg.svd_components, random_state=42)
             self.text_pipe = Pipeline([("tfidf", tfidf), ("svd", svd)])

     def _ensure_clip(self):
         if not self.image_cfg.enable:
             return
         if self.clip_model is None or self.clip_processor is None:
             self.clip_model = CLIPModel.from_pretrained(self.image_cfg.model_name)
             self.clip_processor = CLIPProcessor.from_pretrained(self.image_cfg.model_name)
             self.clip_model.eval()

     def fit(self, df: pd.DataFrame) -> "MultimodalPreprocessor":
         self._ensure_text_pipeline()
         texts = (df["title_clean"].astype(str) + " " + df["description_clean"].astype(str) + " " + df["IPQ"].astype(str)).tolist()
         _ = self.text_pipe.fit_transform(texts)

         # Fit scaler on numeric features
         num_cols = ["title_length", "num_caps", "num_digits", "has_brand", "IPQ", "has_image"]
         self.scaler = StandardScaler()
         self.scaler.fit(df[num_cols].astype(float))
         return self

     def _embed_images(self, urls: List[str]) -> np.ndarray:
         if not self.image_cfg.enable:
             return np.zeros((len(urls), 1), dtype=np.float32)
         self._ensure_clip()
         embs: List[np.ndarray] = []
         for url in urls:
             if isinstance(url, str) and url.strip():
                 try:
                     img = Image.open(BytesIO(requests.get(url, timeout=10).content)).convert("RGB")
                 except Exception:
                     img = Image.new("RGB", (self.image_cfg.image_size, self.image_cfg.image_size), color=(0, 0, 0))
             else:
                 img = Image.new("RGB", (self.image_cfg.image_size, self.image_cfg.image_size), color=(0, 0, 0))
             inputs = self.clip_processor(images=img, return_tensors="pt")
             with torch.no_grad():
                 image_features = self.clip_model.get_image_features(**inputs)
                 v = image_features.cpu().numpy().astype(np.float32)
                 embs.append(v)
         if len(embs) == 0:
             return np.zeros((0, 512), dtype=np.float32)
         return np.vstack(embs)

     def transform(self, df: pd.DataFrame) -> Tuple[csr_matrix, np.ndarray, np.ndarray]:
         self._ensure_text_pipeline()
         texts = (df["title_clean"].astype(str) + " " + df["description_clean"].astype(str) + " " + df["IPQ"].astype(str)).tolist()
         X_text = self.text_pipe.transform(texts)

         num_cols = ["title_length", "num_caps", "num_digits", "has_brand", "IPQ", "has_image"]
         X_num = self.scaler.transform(df[num_cols].astype(float)) if self.scaler is not None else df[num_cols].astype(float).values

         X_img = self._embed_images(df["image_link"].astype(str).tolist())

         # Combine sparse/dense
         X = hstack([X_text, csr_matrix(X_num), csr_matrix(X_img)])
         return X, X_num, X_img

     def save(self, path: str) -> None:
         os.makedirs(os.path.dirname(path), exist_ok=True)
         dump({
             "text_pipe": self.text_pipe,
             "scaler": self.scaler,
             "text_cfg": self.text_cfg,
             "image_cfg": self.image_cfg,
         }, path)

     @staticmethod
     def load(path: str) -> "MultimodalPreprocessor":
         obj = load(path)
         prep = MultimodalPreprocessor(text_cfg=obj["text_cfg"], image_cfg=obj["image_cfg"])
         prep.text_pipe = obj["text_pipe"]
         prep.scaler = obj["scaler"]
         return prep



