import os
import torch
import numpy as np
import itertools
import time
import pandas as pd
import copy
import wwkan.MultKAN
import wwkan.utils
from wwkan import *
from wwkan.MultKAN import *
func = 2
config = 2
core = 1
device = torch.device("cpu")
# device = torch.device("cuda")
R = 20
sd = np.sqrt(0.1)
lrs = [0.005, 0.01, 0.05, 0.1]
steps = 3000
n_test = 10000

torch.use_deterministic_algorithms(True)  

def metrics(dataset_train, dataset_test, self, model_name):
  with torch.no_grad():
    res = pd.DataFrame({f'error_L2_train_{model_name}': [torch.mean(torch.abs(self.forward(dataset_train['train_input'], update_ecdf = False) - dataset_train['train_label'])**2).item()],
           f'error_L3_train_{model_name}': [torch.mean(torch.abs(self.forward(dataset_train['train_input'], update_ecdf = False) - dataset_train['train_label'])**3).item()],
           f'error_L4_train_{model_name}': [torch.mean(torch.abs(self.forward(dataset_train['train_input'], update_ecdf = False) - dataset_train['train_label'])**4).item()],
           f'error_L2_val_{model_name}': [torch.mean(torch.abs(self.forward(dataset_train['test_input'], update_ecdf = False) - dataset_train['test_label'])**2).item()],
           f'error_L3_val_{model_name}': [torch.mean(torch.abs(self.forward(dataset_train['test_input'], update_ecdf = False) - dataset_train['test_label'])**3).item()],
           f'error_L4_val_{model_name}': [torch.mean(torch.abs(self.forward(dataset_train['test_input'], update_ecdf = False) - dataset_train['test_label'])**4).item()],
           f'error_L2_test_{model_name}': [torch.mean(torch.abs(self.forward(dataset_test['test_input'], update_ecdf = False) - dataset_test['test_label'])**2).item()],
           f'error_L3_test_{model_name}': [torch.mean(torch.abs(self.forward(dataset_test['test_input'], update_ecdf = False) - dataset_test['test_label'])**3).item()],
           f'error_L4_test_{model_name}': [torch.mean(torch.abs(self.forward(dataset_test['test_input'], update_ecdf = False) - dataset_test['test_label'])**4).item()]})
    return res
for lr in lrs:
    for r in range(R):
      for n in [50, 100, 200, 500, 1000]:
        fname = "Resultado_db2_func"+str(func)+"_config"+str(config)+"lr_"+str(lr)+"_n_"+str(n)+".csv"
        try:
            results = pd.read_csv(fname)
        except:
          results = pd.DataFrame({
              "r": range(R),
              "error_L2_train_db2_right": np.zeros(R, dtype=float),
              "error_L2_val_db2_right": np.zeros(R, dtype=float),
              "error_L2_test_db2_right": np.zeros(R, dtype=float),
              "error_L3_train_db2_right": np.zeros(R, dtype=float),
              "error_L3_val_db2_right": np.zeros(R, dtype=float),
              "error_L3_test_db2_right": np.zeros(R, dtype=float),
              "error_L4_train_db2_right": np.zeros(R, dtype=float),
              "error_L4_val_db2_right": np.zeros(R, dtype=float),
              "error_L4_test_db2_right": np.zeros(R, dtype=float),
              "time_db2_right": np.zeros(R, dtype=float),
              "error_L2_train_db2_gen": np.zeros(R, dtype=float),
              "error_L2_val_db2_gen": np.zeros(R, dtype=float),
              "error_L2_test_db2_gen": np.zeros(R, dtype=float),
              "error_L3_train_db2_gen": np.zeros(R, dtype=float),
              "error_L3_val_db2_gen": np.zeros(R, dtype=float),
              "error_L3_test_db2_gen": np.zeros(R, dtype=float),
              "error_L4_train_db2_gen": np.zeros(R, dtype=float),
              "error_L4_val_db2_gen": np.zeros(R, dtype=float),
              "error_L4_test_db2_gen": np.zeros(R, dtype=float),
              "time_db2_gen": np.zeros(R, dtype=float)
              })
        if results.iloc[r, 5] != 0:
            continue
        print(r, n)
        seed = (R+1)*n + r 
        torch.manual_seed(seed)
        
        a = lambda x: torch.sin(10 * torch.pi * x[:, [0]]) + torch.exp(x[:, [1]] / 2) * torch.sin(5 * torch.pi * x[:, [1]])
        g = lambda x: torch.where(a(x) < 1, a(x)**2, 2 * torch.log(torch.clamp(a(x), min=1.0)) + 1)
        f = lambda x: g(x) + torch.randn(x.shape[0], 1) * sd
        dataset_train = create_dataset(f, n_var=2, device=device, train_num=n, test_num=n)
        dataset_test = create_dataset(g, n_var=2, device=device, train_num=n, test_num=n_test)
        
        J = int(np.round(np.log2(np.sqrt(n/np.log(n)))))
        J0 = 2
        
        #WWKAN db2, right shape
        db2_right_start = time.time()
        model_db2_right = KAN(width = [2,1,1], grid = J, wavelet_name = "db2", J0 = J0, affine_trainable = True,
                              basis = "warped_wavelet", seed = seed, device=device, auto_save = False)
        res_opt_db2_right = model_db2_right.fit(dataset_train, opt="Adam", steps = steps,
                            thr_it = steps+1, lr = lr)
        res_opt_db2_right = model_db2_right.fit(dataset_train, opt="Adam", steps = 1,
                            thr_it = 1, threshold_method = "warped",
                            hard_threshold = True, lr = 0)
        res_db2_right = metrics(dataset_train, dataset_test, model_db2_right, "db2_right")
    
        db2_right_end = time.time()
        db2_right_time = db2_right_end - db2_right_start
    
        #WWKAN db2, general shape
        db2_gen_start = time.time()
        model_db2_gen = KAN(width = [2,5,1], grid = J, wavelet_name = "db2", J0 = J0,
                              basis = "warped_wavelet", seed = seed, device=device, auto_save = False)
        res_opt_db2_gen = model_db2_gen.fit(dataset_train, opt="Adam", steps = steps,
                            thr_it = steps+1, lr = lr/10)
        res_opt_db2_gen = model_db2_gen.fit(dataset_train, opt="Adam", steps = 1,
                            thr_it = 1, threshold_method = "warped",
                            hard_threshold = True, lr = 0)
        res_db2_gen = metrics(dataset_train, dataset_test, model_db2_gen, "db2_gen")
    
        db2_gen_end = time.time()
        db2_gen_time = db2_gen_end - db2_gen_start
    
        results.loc[results["r"] == r, res_db2_right.columns.values] = res_db2_right.values
        results.at[r, "time_db2_right"] = db2_right_time
        results.loc[results["r"] == r, res_db2_gen.columns.values] = res_db2_gen.values
        results.at[r, "time_db2_gen"] = db2_gen_time
    
        results.to_csv(fname, index=False)
      
