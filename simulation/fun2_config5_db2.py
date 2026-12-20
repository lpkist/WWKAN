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
config = 5
core = 1
device = torch.device("cpu")
# device = torch.device("cuda")
R = 500
sd = np.sqrt(0.1)
steps = 3000
n_test = 10000

torch.use_deterministic_algorithms(True)  

def create_dataset_normal(f,
                   n_var=2, 
                   f_mode = 'col',
                   ranges = [-1,1],
                   train_num=1000, 
                   test_num=1000,
                   normalize_input=False,
                   normalize_label=False,
                   device='cpu',
                   seed=0):
    #adapted from pykan
    np.random.seed(seed)
    torch.manual_seed(seed)

    if len(np.array(ranges).shape) == 1:
        ranges = np.array(ranges * n_var).reshape(n_var,2)
    else:
        ranges = np.array(ranges)
        
    
    train_input = torch.zeros(train_num, n_var)
    test_input = torch.zeros(test_num, n_var)
    
    def trunc_norm(n, a, b):
        a = torch.as_tensor(a)
        b = torch.as_tensor(b)
        sample = torch.zeros(n)
        ok = 0
        normal = torch.distributions.Normal(0, 1)
        while ok < n:
            prop = normal.sample((1,))[0]
            if prop > a and prop < b:
                sample[ok] = prop
                ok += 1
        return sample
      
    for i in range(n_var):
        train_input[:,i] = trunc_norm(train_num, ranges[i,0], ranges[i,1])
        test_input[:,i] = trunc_norm(test_num, ranges[i,0], ranges[i,1])
                
    if f_mode == 'col':
        train_label = f(train_input)
        test_label = f(test_input)
    elif f_mode == 'row':
        train_label = f(train_input.T)
        test_label = f(test_input.T)
    else:
        print(f'f_mode {f_mode} not recognized')
        
    # if has only 1 dimension
    if len(train_label.shape) == 1:
        train_label = train_label.unsqueeze(dim=1)
        test_label = test_label.unsqueeze(dim=1)
        
    def normalize(data, mean, std):
            return (data-mean)/std
            
    if normalize_input == True:
        mean_input = torch.mean(train_input, dim=0, keepdim=True)
        std_input = torch.std(train_input, dim=0, keepdim=True)
        train_input = normalize(train_input, mean_input, std_input)
        test_input = normalize(test_input, mean_input, std_input)
        
    if normalize_label == True:
        mean_label = torch.mean(train_label, dim=0, keepdim=True)
        std_label = torch.std(train_label, dim=0, keepdim=True)
        train_label = normalize(train_label, mean_label, std_label)
        test_label = normalize(test_label, mean_label, std_label)

    dataset = {}
    dataset['train_input'] = train_input.to(device)
    dataset['test_input'] = test_input.to(device)

    dataset['train_label'] = train_label.to(device)
    dataset['test_label'] = test_label.to(device)

    return dataset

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

for r in range(R):
  for n in [50, 100, 200, 500, 1000]:
    fname = "Resultado_db2_func"+str(func)+"_config"+str(config)+"_n_"+str(n)+".csv"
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
    dataset_train = create_dataset_normal(f, n_var=2, device=device, train_num=n, test_num=n)
    dataset_test = create_dataset_normal(g, n_var=2, device=device, train_num=n, test_num=n_test)
    
    J = int(np.round(np.log2(np.sqrt(n/np.log(n)))))
    J0 = 2
    
    #WWKAN db2, right shape
    db2_right_start = time.time()
    model_db2_right = KAN(width = [2,1,1], grid = J, wavelet_name = "db2", J0 = J0, affine_trainable = True,
                          basis = "warped_wavelet", seed = seed, device=device, auto_save = False)
    res_opt_db2_right = model_db2_right.fit(dataset_train, opt="Adam", steps = steps,
                        thr_it = steps+1, lr = 0.01)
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
                        thr_it = steps+1, lr = 0.005)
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
  
