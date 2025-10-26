
# Stock Price Prediction (LSTM + Linear Regression)
**What is included (ready for submission):**
- `download_data.py` : download historical stock data using yfinance (if internet available).
- `preprocess.py` : feature engineering and train/test split.
- `train_lr.py` : train and save a Linear Regression baseline.
- `train_lstm.py` : train and save an LSTM model (uses TensorFlow/Keras).
- `evaluate.py` : evaluate saved models and plot results.
- `predict.py` : example script to predict next-day close price using saved models.
- `visualize.py` : convenience plotting script (saves `results.png`).
- `sample_data.csv` : small sample historical dataset (AAPL-like) to run the project offline.
- `requirements.txt` : Python dependencies.

**How to run (Windows / VS Code terminal):**
1. Create and activate a Python 3.11 virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. If you have internet, download real data (example):
   ```bash
   python download_data.py AAPL --start 2015-01-01 --out data.csv
   ```
   Otherwise the included `sample_data.csv` can be used. Rename it to `data.csv`:
   ```bash
   copy sample_data.csv data.csv
   ```
4. Preprocess data:
   ```bash
   python preprocess.py
   ```
5. Train baseline (Linear Regression):
   ```bash
   python train_lr.py
   ```
6. (Optional) Train LSTM (slower):
   ```bash
   python train_lstm.py
   ```
7. Evaluate and visualize:
   ```bash
   python evaluate.py
   ```
8. Predict next-day price:
   ```bash
   python predict.py
   ```

**Notes for submission:**
- Use `data.csv` (either downloaded or the included `sample_data.csv`).
- If TensorFlow import fails on Windows, ensure you installed the Microsoft C++ Redistributable and are using Python 3.11 (64-bit).
- The code is commented and simple to follow for grading. Good luck!
