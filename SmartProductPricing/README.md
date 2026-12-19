 Smart Product Pricing ML Challenge

 Overview
 Predict product price using multimodal signals (text + images + numeric features). Implements preprocessing, feature engineering, training (LightGBM + MLP), and inference with SMAPE evaluation.

 Project Structure
 - dataset/: train.csv, test.csv, sample_test_out.csv
 - src/: core Python modules
 - notebooks/: EDA and training walkthroughs
 - models/: saved models and preprocessors
 - configs/: YAML configs for training

 Quickstart
 1) Install deps:
    pip install -r requirements.txt

 2) Place data:
    SmartProductPricing/dataset/train.csv
    SmartProductPricing/dataset/test.csv

 3) Train models:
    python src/model_training.py --config configs/base.yaml

 4) Predict on test:
    python src/predict.py

 Output is saved to dataset/test_out.csv

 Notes
 - Target is log1p(price); predictions are expm1-activated and clipped to >0.
 - Ensemble = (LightGBM + MLP) / 2.
 - Images are embedded via CLIP (transformers). Text uses TF-IDF + SVD (default) or SentenceTransformer if configured.


