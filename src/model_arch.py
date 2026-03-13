import torch
import torch.nn as nn

class LSTMautoencoder(nn.Module) :
  def __init__(self  , latent , hidden ,num_layers):
    super().__init__()
    self.inputs = 1
    self.hidden = hidden
    self.latent = latent
    self.numlayers = num_layers
    self.encoder = nn.LSTM(self.inputs , hidden , num_layers=self.numlayers , batch_first=True)
    self.latent_encoder = nn.Linear(hidden , latent )
    self.latent_decoder = nn.Linear(latent , hidden)
    self.decoder = nn.LSTM(hidden , self.inputs , num_layers=self.numlayers , batch_first=True)
    

  def forward(self , x) :

    _ ,(hn,_) = self.encoder(x) 
    hidden = hn[-1]
    latent = self.latent_encoder(hidden)
    dec_in = self.latent_decoder(latent).unsqueeze(1).repeat(1,x.size(1),1) 
    decoded, _ = self.decoder(dec_in)
    
    return decoded

  
    
