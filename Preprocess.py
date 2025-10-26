# preprocess.py
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
def load_data(path='data.csv'):
    df = pd.read_csv(path, parse_dates=['Date'], index_col='Date')
    df = df[['Open','High','Low','Close','Volume']].dropna()
    return df
def create_features(df):
    df2 = df.copy()
    df2['HL_PCT'] = (df['High'] - df['Low']) / df['Low']
    df2['PCT_change'] = (df['Close'] - df['Open']) / df['Open']
    df2['Target'] = df2['Close'].shift(-1)
    df2.dropna(inplace=True)
    return df2
def split_and_scale(df, test_size=0.2, scaler_out='scaler.save'):
    split_index = int(len(df) * (1 - test_size))
    train = df.iloc[:split_index]
    test = df.iloc[split_index:]
    features = ['Open','High','Low','Close','Volume','HL_PCT','PCT_change']
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(train[features])
    X_test = scaler.transform(test[features])
    y_train = train['Target'].values
    y_test = test['Target'].values
    joblib.dump(scaler, scaler_out)
    print(f"Saved scaler to {scaler_out}")
    return X_train, X_test, y_train, y_test, features, train.index, test.index
if __name__ == '__main__':
    df = load_data('data.csv')
    df2 = create_features(df)
    X_train, X_test, y_train, y_test, features, _, _ = split_and_scale(df2)
    print('Preprocessing done. Shapes:', X_train.shape, X_test.shape)
