import numpy as np
import torch

def array(x):
    return x.detach().cpu().contiguous().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
