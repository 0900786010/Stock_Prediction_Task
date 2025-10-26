# download_data.py
import yfinance as yf
import argparse
def download(ticker='AAPL', start='2015-01-01', end=None, out_csv='data.csv'):
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        raise SystemExit("No data fetched — check ticker/dates or internet connection.")
    df.to_csv(out_csv)
    print(f"Saved {len(df)} rows to {out_csv}")
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('ticker', nargs='?', default='AAPL')
    p.add_argument('--start', default='2015-01-01')
    p.add_argument('--end', default=None)
    p.add_argument('--out', default='data.csv')
    args = p.parse_args()
    download(args.ticker, args.start, args.end, args.out)
