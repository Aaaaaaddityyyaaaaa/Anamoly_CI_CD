import torch 
import os
from pathlib import Path
import numpy as np
import json
from sklearn.preprocessing import StandardScaler
from src.model_arch import LSTMautoencoder
import yaml
from typing import Dict ,Optional

class ModelWrapper() :
  def __init__(self  , model_dir , model_name , scaler_name , threshhold_name , device=None) :
    self.model_dir = Path(model_dir)
    self.model_path = self.model_dir/model_name
    self.scaler_path = self.model_dir/scaler_name
    self.threshold_path = self.model_dir/threshhold_name
    self.device = device or(torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    self.model: Optional[torch.nn.Module] = None
    self.scaler: Optional[StandardScaler] = None
    self.threshold: Optional[float] = None
    self.meta:Dict = {}
    self.loadall()
    
  def loadall(self) :
    if not self.model_path.exists()  :
      return 
    meta_path = self.model_dir/"model_meta.json"
    if meta_path.exists() :
      try :
        self.meta = json.loads(meta_path.read_text())
      except Exception :
        self.meta = {}
    if self.scaler_path.exists():
      data = np.load(self.scaler_path)
      scaler = StandardScaler()
      scaler.mean_ = data["mean"]
      scaler.scale_ = data["scale"]
      scaler.n_features_in_ = 1
      self.scaler = scaler

    m= (self.meta.get("model") or {})
    hidden_size = int(m.get("hidden_size" , 64) )
    latent_size = int(m.get("latent_size" , 8 ) )
    num_layers = int(m.get("num_layers" ,1))

    model = LSTMautoencoder(latent_size ,hidden_size ,   num_layers)
    model.load_state_dict(torch.load(self.model_path, map_location=self.device))
    model.to(self.device)
    model.eval()
    self.model = model
    if self.threshold_path.exists():
      self.threshold = float(open(self.threshold_path).read().strip())
  

  def isLoaded(self)->bool :
    return self.model is not None and self.threshold is not None and self.scaler is not None
  

  def default_window(self) :
    return self.meta.get("window_size",30)
  

  def score_window(self ,x :np.ndarray) :
    if(not self.isLoaded()) :
      raise(RuntimeError)
    w = np.asarray(x,dtype=float).reshape(-1,1)
    w_scaled = self.scaler.transform(w).astype(np.float32)
    batch = torch.tensor(w_scaled[None, ...], dtype=torch.float32).to(self.device)  
    with torch.no_grad():
      recon = self.model(batch)
      err = ((recon - batch) ** 2).mean(dim=(1, 2)).cpu().numpy()[0]
    return float(err)

  def score_series(self , x :np.ndarray) :
    if(not self.isLoaded()) :
      raise(RuntimeError)
    window = self.default_window()
    if(len(x)<window) :
      return np.array([]), np.array([]), np.array([])
    x = np.asarray(x , dtype=float).ravel()
    x_scaled = self.scaler.transform(x.reshape(-1,1)).ravel()
    x_scaled = x_scaled.astype(np.float32)
    windowed_x = np.lib.stride_tricks.sliding_window_view(x_scaled , window_shape=window)
    batch = torch.tensor(windowed_x, dtype=torch.float32).unsqueeze(-1).to(self.device)
    with torch.no_grad():
      recon = self.model(batch)
      errors = ((recon - batch) ** 2).mean(dim=(1, 2)).cpu().numpy()
    flags = (errors >= float(self.threshold)).astype(int)
    end_idx = np.arange(window - 1, window - 1 + len(errors))
    return errors, flags, end_idx

    
    
