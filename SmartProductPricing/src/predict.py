from __future__ import annotations

import os
import sys
import json
import numpy as np
import pandas as pd

import lightgbm as lgb
import torch

from joblib import load

# Allow running as script or module
if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from .data_preprocessing import preprocess_dataframe
    from .feature_engineering import MultimodalPreprocessor
except ImportError:
    from data_preprocessing import preprocess_dataframe
    from feature_engineering import MultimodalPreprocessor


 def read_yaml(path: str) -> dict:
     import yaml
     with open(path, "r", encoding="utf-8") as f:
         return yaml.safe_load(f)


 def predict_main(config_path: str):
     cfg = read_yaml(config_path)
     data_cfg = cfg["data"]
     out_cfg = cfg["outputs"]

     test_df = pd.read_csv(data_cfg["test_csv"])
     id_col = data_cfg.get("id_column", "sample_id")

     test_df = preprocess_dataframe(
         test_df,
         title_col=data_cfg.get("title_column", "title"),
         desc_col=data_cfg.get("description_column", "description"),
         image_col=data_cfg.get("image_url_column", "image_link"),
     )

     # Load artifacts
     preprocessor = MultimodalPreprocessor.load(out_cfg["preprocessor_path"])
     X_sparse, _, _ = preprocessor.transform(test_df)
     X_dense = X_sparse.toarray()

     # Load models
     lgb_model = lgb.Booster(model_file=out_cfg["lgb_model_path"])
    try:
        from .model_training import MLP  # reuse definition
    except ImportError:
        from model_training import MLP
     mlp_state = torch.load(out_cfg["mlp_model_path"], map_location="cpu")
     mlp = MLP(in_dim=X_dense.shape[1])
     mlp.load_state_dict(mlp_state)
     mlp.eval()

     # Predict
     pred_lgb = lgb_model.predict(X_sparse, num_iteration=lgb_model.best_iteration)
     with torch.no_grad():
         pred_mlp = mlp(torch.tensor(X_dense, dtype=torch.float32)).numpy()

     pred_log = 0.5 * pred_lgb + 0.5 * pred_mlp
     pred = np.expm1(pred_log)
     pred = np.clip(pred, 1e-6, None)

     out = pd.DataFrame({id_col: test_df[id_col].values, "price": pred.astype(float)})
     os.makedirs(os.path.dirname(out_cfg["predictions_csv"]), exist_ok=True)
     out.to_csv(out_cfg["predictions_csv"], index=False)
     print(f"Saved predictions to {out_cfg['predictions_csv']}")


 if __name__ == "__main__":
     config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "base.yaml")
     predict_main(config_path)


