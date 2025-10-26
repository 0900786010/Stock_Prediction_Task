# train_lr.py
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from preprocess import load_data, create_features, split_and_scale
def train_and_save(out_model='lr_model.pkl'):
    df = load_data('data.csv')
    df2 = create_features(df)
    X_train, X_test, y_train, y_test, features, _, _ = split_and_scale(df2)
    model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds, squared=False)
    mae = mean_absolute_error(y_test, preds)
    print(f"LR RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    with open(out_model,'wb') as f:
        pickle.dump({'model':model,'features':features}, f)
if __name__ == '__main__':
    train_and_save()
