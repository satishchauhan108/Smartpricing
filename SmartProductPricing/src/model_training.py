from __future__ import annotations

import os
import sys
import argparse
import json
from typing import Tuple

 import numpy as np
 import pandas as pd
 from joblib import dump

 from sklearn.model_selection import train_test_split
 from sklearn.metrics import make_scorer
 from sklearn.ensemble import ExtraTreesRegressor
 import lightgbm as lgb

 import torch
 from torch import nn
 from torch.utils.data import TensorDataset, DataLoader

# Allow running as script or module
if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from .data_preprocessing import preprocess_dataframe
    from .feature_engineering import MultimodalPreprocessor, TextConfig, ImageConfig
    from .utils import smape
except ImportError:
    from data_preprocessing import preprocess_dataframe
    from feature_engineering import MultimodalPreprocessor, TextConfig, ImageConfig
    from utils import smape


 def read_yaml(path: str) -> dict:
     import yaml
     with open(path, "r", encoding="utf-8") as f:
         return yaml.safe_load(f)


 class MLP(nn.Module):
     def __init__(self, in_dim: int, hidden: Tuple[int, ...] = (512, 256), dropout: float = 0.2):
         super().__init__()
         layers = []
         last = in_dim
         for h in hidden:
             layers += [nn.Linear(last, h), nn.ReLU(), nn.Dropout(dropout)]
             last = h
         layers += [nn.Linear(last, 1)]
         self.net = nn.Sequential(*layers)

     def forward(self, x):
         return self.net(x).squeeze(-1)


 def train_mlp(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, epochs: int = 10, batch_size: int = 128, lr: float = 1e-3) -> Tuple[MLP, float]:
     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
     model = MLP(X_train.shape[1]).to(device)
     opt = torch.optim.Adam(model.parameters(), lr=lr)
     loss_fn = nn.MSELoss()

     ds_train = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
     ds_val = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32))
     dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True)
     dl_val = DataLoader(ds_val, batch_size=batch_size)

     best_smape = 1e9
     for epoch in range(epochs):
         model.train()
         for xb, yb in dl_train:
             xb, yb = xb.to(device), yb.to(device)
             opt.zero_grad()
             pred = model(xb)
             loss = loss_fn(pred, yb)
             loss.backward()
             opt.step()
         # val
         model.eval()
         with torch.no_grad():
             preds = []
             trues = []
             for xb, yb in dl_val:
                 xb = xb.to(device)
                 p = model(xb).detach().cpu().numpy()
                 preds.append(p)
                 trues.append(yb.numpy())
             preds = np.concatenate(preds)
             trues = np.concatenate(trues)
             s = smape(np.expm1(trues), np.expm1(preds))
             if s < best_smape:
                 best_smape = s
     return model, float(best_smape)


 def main(config_path: str):
     cfg = read_yaml(config_path)
     data_cfg = cfg["data"]
     out_cfg = cfg["outputs"]
     prep_cfg = cfg["preprocessing"]
     img_cfg = cfg["images"]
     train_cfg = cfg["training"]

     os.makedirs(out_cfg["models_dir"], exist_ok=True)

     # Load
     train_df = pd.read_csv(data_cfg["train_csv"])
     id_col = data_cfg.get("id_column", "sample_id")
     target_col = data_cfg.get("target_column", "price")

     # Preprocess
     train_df = preprocess_dataframe(train_df, title_col=data_cfg.get("title_column", "title"), desc_col=data_cfg.get("description_column", "description"), image_col=data_cfg.get("image_url_column", "image_link"))

     # Split
     y = np.log1p(train_df[target_col].astype(float).values)
     X_df = train_df
     trn_idx, val_idx = train_test_split(np.arange(len(X_df)), test_size=train_cfg["valid_size"], random_state=cfg.get("seed", 42))
     df_trn = X_df.iloc[trn_idx].reset_index(drop=True)
     df_val = X_df.iloc[val_idx].reset_index(drop=True)
     y_trn, y_val = y[trn_idx], y[val_idx]

     # Preprocessor
     text_cfg = TextConfig(
         use_sentence_transformer=prep_cfg.get("use_sentence_transformer", False),
         sentence_model_name=prep_cfg.get("sentence_model_name", "sentence-transformers/all-MiniLM-L6-v2"),
         tfidf_max_features=prep_cfg.get("tfidf", {}).get("max_features", 50000),
         tfidf_ngram_min=prep_cfg.get("tfidf", {}).get("ngram_range", [1, 2])[0],
         tfidf_ngram_max=prep_cfg.get("tfidf", {}).get("ngram_range", [1, 2])[1],
         svd_components=prep_cfg.get("svd", {}).get("n_components", 256),
     )
     image_cfg = ImageConfig(
         enable=img_cfg.get("enable", True),
         model_name=img_cfg.get("model", "openai/clip-vit-base-patch32"),
         image_size=img_cfg.get("image_size", 224),
         batch_size=img_cfg.get("batch_size", 16),
         num_workers=img_cfg.get("num_workers", 0),
     )
     preprocessor = MultimodalPreprocessor(text_cfg, image_cfg)
     preprocessor.fit(df_trn)

     from scipy.sparse import csr_matrix
     X_trn_sparse, X_trn_num, X_trn_img = preprocessor.transform(df_trn)
     X_val_sparse, X_val_num, X_val_img = preprocessor.transform(df_val)

     # LightGBM
     lgb_train = lgb.Dataset(X_trn_sparse, label=y_trn)
     lgb_val = lgb.Dataset(X_val_sparse, label=y_val, reference=lgb_train)
     lgbm_params = {
         "objective": "regression",
         "metric": "rmse",
         "learning_rate": train_cfg.get("learning_rate", 0.05),
         "num_leaves": train_cfg.get("lgbm", {}).get("num_leaves", 64),
         "max_depth": train_cfg.get("lgbm", {}).get("max_depth", -1),
         "feature_pre_filter": False,
     }
     lgb_model = lgb.train(
         lgbm_params,
         lgb_train,
         num_boost_round=train_cfg.get("n_estimators", 2000),
         valid_sets=[lgb_train, lgb_val],
         valid_names=["train", "valid"],
         callbacks=[lgb.early_stopping(train_cfg.get("early_stopping_rounds", 100), verbose=False)],
     )

     pred_val_lgb = lgb_model.predict(X_val_sparse, num_iteration=lgb_model.best_iteration)
     smape_lgb = smape(np.expm1(y_val), np.expm1(pred_val_lgb))

     # MLP on dense arrays (convert from sparse)
     X_trn_dense = X_trn_sparse.toarray()
     X_val_dense = X_val_sparse.toarray()
     mlp_model, smape_mlp = train_mlp(
         X_trn_dense,
         y_trn,
         X_val_dense,
         y_val,
         epochs=train_cfg.get("mlp", {}).get("epochs", 10),
         batch_size=train_cfg.get("mlp", {}).get("batch_size", 128),
         lr=train_cfg.get("mlp", {}).get("lr", 1e-3),
     )

     # Save artifacts
     preprocessor.save(out_cfg["preprocessor_path"])
     dump({"type": "tfidf_svd", "path": out_cfg["preprocessor_path"]}, out_cfg["text_model_path"])  # reference metadata
     dump({"type": "clip", "model": image_cfg.model_name}, out_cfg["image_model_path"])  # reference metadata
     lgb_model.save_model(out_cfg["lgb_model_path"])
     torch.save(mlp_model.state_dict(), out_cfg["mlp_model_path"])
     dump({"ensemble": "mean", "weights": [0.5, 0.5]}, out_cfg["ensemble_model_path"])  # metadata

     print(json.dumps({
         "smape_lgb": smape_lgb,
         "smape_mlp": smape_mlp,
     }, indent=2))


 if __name__ == "__main__":
     parser = argparse.ArgumentParser()
     parser.add_argument("--config", type=str, default=os.path.join(os.path.dirname(__file__), "..", "configs", "base.yaml"))
     args = parser.parse_args()
     main(args.config)


