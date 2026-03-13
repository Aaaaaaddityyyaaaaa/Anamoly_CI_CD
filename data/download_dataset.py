import os
import requests
import argparse

def download(out_path) :

  os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

  url = "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/nyc_taxi.csv"

  r = requests.get(url)

  with open(out_path , "wb") as f :
    f.write(r.content)
  
  print("downloaded" , out_path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/nyc_taxi.csv")
    args = p.parse_args()
    download(args.out)