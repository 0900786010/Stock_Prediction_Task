# visualize.py
import matplotlib.pyplot as plt
from evaluate import eval_lr, eval_lstm
if __name__ == '__main__':
    y_lr, p_lr, idx_lr = eval_lr()
    y_lstm, p_lstm, idx_lstm = eval_lstm()
    plt.figure(figsize=(14,6))
    plt.plot(idx_lr, y_lr, label='Actual')
    plt.plot(idx_lr, p_lr, label='LR Pred')
    plt.plot(idx_lstm, p_lstm, label='LSTM Pred')
    plt.title('Actual vs Predictions')
    plt.xlabel('Date')
    plt.ylabel('Close Price')
    plt.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig('results.png')
    print('Saved results.png')
