# evaluate.py
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import load_model
from preprocess import load_data, create_features, split_and_scale
def eval_lr(lr_path='lr_model.pkl'):
    with open(lr_path,'rb') as f:
        obj = pickle.load(f)
    model = obj['model']
    df = load_data('data.csv')
    df2 = create_features(df)
    _, X_test, _, y_test, _, _, test_index = split_and_scale(df2)
    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds, squared=False)
    print(f"LR RMSE: {rmse:.4f}")
    return y_test, preds, test_index
def eval_lstm(lstm_path='lstm_model'):
    df = load_data('data.csv')
    df2 = create_features(df)
    X_train, X_test, y_train, y_test, _, train_index, test_index = split_and_scale(df2)
    seq_len = 20
    def make_seq(X,y,seq_len):
        Xs, ys = [], []
        for i in range(len(X)-seq_len):
            Xs.append(X[i:(i+seq_len)])
            ys.append(y[i+seq_len])
        return np.array(Xs), np.array(ys)
    combined_X = np.vstack([X_train, X_test])
    combined_y = np.concatenate([y_train, y_test])
    start = len(X_train) - seq_len
    X_comb_seq, y_comb_seq = make_seq(combined_X, combined_y, seq_len)
    test_mask = np.arange(len(X_comb_seq)) >= start
    X_test_seq = X_comb_seq[test_mask]
    y_test_seq = y_comb_seq[test_mask]
    model = load_model(lstm_path)
    preds = model.predict(X_test_seq).flatten()
    rmse = mean_squared_error(y_test_seq, preds, squared=False)
    print(f"LSTM RMSE: {rmse:.4f}")
    return y_test_seq, preds, test_index[seq_len:]
if __name__ == '__main__':
    y_lr, p_lr, idx_lr = eval_lr()
    y_lstm, p_lstm, idx_lstm = eval_lstm()
    plt.figure(figsize=(12,6))
    plt.plot(idx_lr, y_lr, label='Actual')
    plt.plot(idx_lr, p_lr, label='LR Pred')
    plt.plot(idx_lstm, p_lstm, label='LSTM Pred')
    plt.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()
