# train_lstm.py
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from preprocess import load_data, create_features, split_and_scale
def make_sequences(X, y, seq_len=20):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:(i+seq_len)])
        ys.append(y[i+seq_len])
    return np.array(Xs), np.array(ys)
def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(64, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(LSTM(32))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model
def train(seq_len=20, epochs=20, batch_size=16, out_model='lstm_model'):
    df = load_data('data.csv')
    df2 = create_features(df)
    X_train, X_test, y_train, y_test, features, _, _ = split_and_scale(df2)
    X_train_seq, y_train_seq = make_sequences(X_train, y_train, seq_len)
    combined_X = np.vstack([X_train, X_test])
    combined_y = np.concatenate([y_train, y_test])
    start = len(X_train) - seq_len
    X_comb_seq, y_comb_seq = make_sequences(combined_X, combined_y, seq_len)
    test_mask = np.arange(len(X_comb_seq)) >= start
    X_test_seq = X_comb_seq[test_mask]
    y_test_seq = y_comb_seq[test_mask]
    print('Train seq shape:', X_train_seq.shape, 'Test seq shape:', X_test_seq.shape)
    model = build_model((seq_len, X_train.shape[1]))
    es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model.fit(X_train_seq, y_train_seq, validation_data=(X_test_seq, y_test_seq), epochs=epochs, batch_size=batch_size, callbacks=[es], verbose=2)
    model.save(out_model)
    print(f'Saved LSTM model to {out_model}')
if __name__ == '__main__':
    train()
