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
R = 20
sd = np.sqrt(0.1)
lrs = [0.005, 0.01, 0.05, 0.1]
lambs = [0.0001, 0.001]
thr_it = 100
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
    for lamb in lambs:
        for r in range(R):
          for n in [50, 100, 200, 500, 1000]:
            fname = "Resultado_splines_func"+str(func)+"lr_"+str(lr)+"_lamb"+str(lamb)+"_config"+str(config)+"_n_"+str(n)+".csv"
            try:
                results = pd.read_csv(fname)
            except:
                results = pd.DataFrame({
                  "r": range(R),
                  "error_L2_train_spl_right": np.zeros(R, dtype=float),
                  "error_L2_val_spl_right": np.zeros(R, dtype=float),
                  "error_L2_test_spl_right": np.zeros(R, dtype=float),
                  "error_L3_train_spl_right": np.zeros(R, dtype=float),
                  "error_L3_val_spl_right": np.zeros(R, dtype=float),
                  "error_L3_test_spl_right": np.zeros(R, dtype=float),
                  "error_L4_train_spl_right": np.zeros(R, dtype=float),
                  "error_L4_val_spl_right": np.zeros(R, dtype=float),
                  "error_L4_test_spl_right": np.zeros(R, dtype=float),
                  "time_spl_right": np.zeros(R, dtype=float),
                  "error_L2_train_spl_gen": np.zeros(R, dtype=float),
                  "error_L2_val_spl_gen": np.zeros(R, dtype=float),
                  "error_L2_test_spl_gen": np.zeros(R, dtype=float),
                  "error_L3_train_spl_gen": np.zeros(R, dtype=float),
                  "error_L3_val_spl_gen": np.zeros(R, dtype=float),
                  "error_L3_test_spl_gen": np.zeros(R, dtype=float),
                  "error_L4_train_spl_gen": np.zeros(R, dtype=float),
                  "error_L4_val_spl_gen": np.zeros(R, dtype=float),
                  "error_L4_test_spl_gen": np.zeros(R, dtype=float),
                  "time_spl_gen": np.zeros(R, dtype=float),
                  })
            if results.iloc[r, 5] != 0.0:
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
            
            #KAN splines, right shape
            spl_right_start = time.time()
            model_spl_right = KAN(width = [2,1,1], grid = 2**J, k=3, affine_trainable = True,
                basis = "spline", seed = seed, device=device, auto_save = False) 
            try:
                res_opt_spl_right = model_spl_right.fit(dataset_train, opt="Adam", steps = steps, 
                    grid_update_num = 20, lamb = lamb, lr = lr)
            except:
                pass
            res_spl_right = metrics(dataset_train, dataset_test, model_spl_right, "spl_right")
                
            spl_right_end = time.time()
            spl_right_time = spl_right_end - spl_right_start
            
            #KAN splines, general shape
            spl_gen_start = time.time()
            model_spl_gen = KAN(width = [2,5,1], grid = 2**J, k=3, affine_trainable = True, 
                basis = "spline", seed = seed, device=device, auto_save = False) 
            try:
                res_opt_spl_gen = model_spl_gen.fit(dataset_train, opt="Adam", steps = steps, 
                    grid_update_num = 20, lamb = lamb, lr = lr)
            except:
                pass
            res_spl_gen = metrics(dataset_train, dataset_test, model_spl_gen, "spl_gen")
                
            spl_gen_end = time.time()
            spl_gen_time = spl_gen_end - spl_gen_start
            
            results.loc[results["r"] == r, res_spl_right.columns.values] = res_spl_right.values
            results.at[r, "time_spl_right"] = spl_right_time
            results.loc[results["r"] == r, res_spl_gen.columns.values] = res_spl_gen.values
            results.at[r, "time_spl_gen"] = spl_gen_time
            
            results.to_csv(fname, index=False)
