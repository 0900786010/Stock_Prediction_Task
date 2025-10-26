# predict.py
import pickle, joblib
from tensorflow.keras.models import load_model
from preprocess import load_data, create_features
def predict_next_lr(lr_path='lr_model.pkl', scaler_path='scaler.save'):
    with open(lr_path,'rb') as f:
        obj = pickle.load(f)
    model = obj['model']
    features = obj['features']
    scaler = joblib.load(scaler_path)
    df = load_data('data.csv')
    df2 = create_features(df)
    last_row = df2.iloc[-1]
    X_last = last_row[features].values.reshape(1,-1)
    X_scaled = scaler.transform(X_last)
    pred = model.predict(X_scaled)[0]
    print('LR predicted next-day close:', pred)
def predict_next_lstm(lstm_path='lstm_model', scaler_path='scaler.save', seq_len=20):
    scaler = joblib.load(scaler_path)
    df = load_data('data.csv')
    df2 = create_features(df)
    features = ['Open','High','Low','Close','Volume','HL_PCT','PCT_change']
    X_all = scaler.transform(df2[features])
    X_seq = X_all[-seq_len:].reshape(1, seq_len, X_all.shape[1])
    model = load_model(lstm_path)
    pred = model.predict(X_seq).flatten()[0]
    print('LSTM predicted next-day close:', pred)
if __name__ == '__main__':
    predict_next_lr()
    predict_next_lstm()
