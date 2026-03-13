import torch 
import yaml
import os 
import argparse
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import json
import numpy as np 
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch import nn , optim
from torch.utils.data import DataLoader ,Dataset
from src.model_arch import LSTMautoencoder


log = logging.getLogger("train")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


class window_dataset(Dataset) :
  def __init__(self , series ,seq):
    self.data = series
    self.seq = seq
    
  def __len__(self) :
    return len(self.data) - self.seq+1
  
  def __getitem__(self,i) :
    series = self.data[i:i+self.seq]
    return torch.tensor(series , dtype=torch.float32).unsqueeze(-1) 

def extract_series(path ,value) :
  df = pd.read_csv(path)
  series=df[value]
  return series

def train(cfg) :
  ds_cfg = cfg["dataset"]
  training_cfg = cfg["training"]
  model_cfg = cfg["model"]
  output_cfg = cfg["output"]
  threshold_cfg = cfg.get("threshold", {})
  Path(output_cfg["model_dir"]).mkdir(parents=True, exist_ok=True)

  path = ds_cfg["path"]
  value = ds_cfg['value']
  series = extract_series(path,value)
  scaler = StandardScaler()
  series = scaler.fit_transform(series.values.reshape(-1,1)).flatten()
  x_train , x_test = train_test_split(series , test_size=training_cfg["val_split"] , shuffle=False)
  dataset_train  = window_dataset(x_train ,training_cfg["window_size"] )
  dataset_test  = window_dataset(x_test ,training_cfg["window_size"] )
  train_loader = DataLoader(dataset_train , training_cfg["batch_size"] , shuffle=True,drop_last=True )
  test_loader = DataLoader(dataset_test , training_cfg["batch_size"] , shuffle=False,drop_last=False )

  model = LSTMautoencoder(model_cfg["latent_size"],model_cfg["hidden_size"],model_cfg["num_layers"])
  optimizer = optim.Adam(model.parameters(),lr=float(training_cfg["lr"]))
  criterion = nn.MSELoss()
  best_val = float("inf")
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  model.to(device)

  for epoch in range(training_cfg["epochs"]) :
    model.train()
    total_loss = 0
    for batch in train_loader :
      batch = batch.to(device)
      recon = model(batch)
      loss = criterion(recon , batch)
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()
      total_loss += loss.item()*batch.size(0)
    model.eval()
    avg_train = total_loss / (len(train_loader.dataset) or 1)
    val_loss = 0.0 
    with torch.no_grad() :
      for batch in test_loader :
        batch = batch.to(device)
        recon = model(batch)
        loss = criterion(recon , batch)
        val_loss += loss.item()*batch.size(0)
    avg_val = val_loss / (len(test_loader.dataset) or 1)
    log.info("Epoch %d train_loss=%.6f val_loss=%.6f", epoch, avg_train, avg_val)
    if(avg_val<best_val) :
      best_val = avg_val 
      torch.save(model.state_dict() , os.path.join(output_cfg["model_dir"],output_cfg["model_name"]) )
      np.savez_compressed(os.path.join(output_cfg["model_dir"], output_cfg["scaler_name"]), mean=scaler.mean_, scale=scaler.scale_)
      log.info("Saved best model, val_loss=%.6f", best_val)

  model.load_state_dict(torch.load(os.path.join(output_cfg["model_dir"], output_cfg["model_name"]), map_location=device))
  model.to(device)
  model.eval()
  errors = []
  with torch.no_grad() :
    for batch in train_loader :
      batch = batch.to(device)
      recon = model(batch)
      err = ((recon - batch)**2).mean(dim=(1,2)).cpu().numpy()
      errors.extend(err.tolist())
  errors = np.array(errors)
  perc = threshold_cfg.get("percentile", 99.0)
  threshold = float(np.percentile(errors, perc))
  with open(os.path.join(output_cfg["model_dir"], "threshold.txt"), "w") as f:
    f.write(str(threshold))
  log.info("Threshold (percentile=%.2f) = %.6f", perc, threshold)


  meta = {
        "window_size": int(training_cfg["window_size"]),
        "model": {
            "hidden_size": int(model_cfg["hidden_size"]),
            "latent_size": int(model_cfg["latent_size"]),
            "num_layers": int(model_cfg["num_layers"]),
        },
        "threshold": {"percentile": float(perc), "value": float(threshold)},
        "dataset": {"path": ds_cfg.get("path"), "value_column": ds_cfg.get("value_column", "value")},
        "training": {"epochs": int(training_cfg["epochs"]), "lr": float(training_cfg["lr"]), "val_split": float(training_cfg["val_split"])},
    }
  with open(os.path.join(output_cfg["model_dir"], "model_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
  log.info("Saved model metadata to %s", os.path.join(output_cfg["model_dir"], "model_meta.json"))

if(__name__ == "__main__") :
  p = argparse.ArgumentParser()
  p.add_argument("--config", default="train/config.yaml")
  args = p.parse_args()
  cfg = yaml.safe_load(open(args.config))
  train(cfg)