import torch
import torch.nn as nn
import numpy as np
from .spline import *
from .utils import sparse_mask
from .wavelet import * #added some imports
import gc
import os
import psutil

#added documentation for new args
class KANLayer(nn.Module):
    """
    KANLayer class
        
    Attributes:
    -----------
        in_dim: int
            input dimension
        out_dim: int
            output dimension
        num: int
            the number of grid intervals
        k: int
            the piecewise polynomial order of splines
        J0: int 
            approximation level for wavelets
        basis: str
            which basis is used to approximate the functions. Must be one of ['spline', 'wavelet', 'warped_wavelet']
        noise_scale: float
            spline scale at initialization
        coef: 2D torch.tensor
            coefficients of B-spline bases
        scale_base_mu: float
            magnitude of the residual function b(x) is drawn from N(mu, sigma^2), mu = sigma_base_mu
        scale_base_sigma: float
            magnitude of the residual function b(x) is drawn from N(mu, sigma^2), mu = sigma_base_sigma
        scale_sp: float
            mangitude of the spline function spline(x)
        base_fun: fun
            residual function b(x)
        mask: 1D torch.float
            mask of spline functions. setting some element of the mask to zero means setting the corresponding activation to zero function.
        grid_eps: float in [0,1]
            a hyperparameter used in update_grid_from_samples. When grid_eps = 1, the grid is uniform; when grid_eps = 0, the grid is partitioned using percentiles of samples. 0 < grid_eps < 1 interpolates between the two extremes.
            the id of activation functions that are locked
        wavelet_name: str
            the name of the wavelet family. Must be either cspline m for a cardinal spline of order m
            or a wavelet in pywt.wavelist(kind='discrete')
        wavelet_level: int
            related to the number of points in which the wavelets are sampled. 2**wavelet_level points are 
            max(2**wavelet_level, 1024) points are used for csplines and 2**wavelet_level are used for each 
            unitary interval for the others.
        update_grid: bool
            whether the position and scales of the scaling and wavelet functions are being estimated (True)
            or are fixed (warped wavelets are being used)
        ecdf_interp: str
            whether the ECDF is piecewise constant ('piecewise') or linearly interpolated ('linear')
        device: str
            torch.device
    """
    
    def __init__(self, in_dim=3, out_dim=2, num=5, k=3, J0=0, basis="spline", noise_scale=0.5, scale_base_mu=0.0,
        scale_base_sigma=1.0, scale_sp=1.0, base_fun=torch.nn.SiLU(), grid_eps=0.02, grid_range=[-1, 1], sp_trainable=True,
        sb_trainable=True, save_plot_data=True, device='cpu', sparse_init=False, wavelet_name='db4', wavelet_level=10,
        update_grid=True, ecdf_interp = "piecewise", cpu_chunked=False):
        """
        initialize a KANLayer
        
        Args:
        -----
            in_dim : int
                input dimension. Default: 2.
            out_dim : int
                output dimension. Default: 3.
            num : int
                the number of grid intervals = G. Default: 5.
            k : int
                the order of piecewise polynomial. Default: 3.
             J0: int 
                approximation level for wavelets
            basis: str
                which basis is used to approximate the functions. Must be one of ['spline', 'wavelet', 'warped_wavelet']
            noise_scale : float
                the scale of noise injected at initialization. Default: 0.1.
            scale_base_mu : float
                the scale of the residual function b(x) is intialized to be N(scale_base_mu, scale_base_sigma^2).
            scale_base_sigma : float
                the scale of the residual function b(x) is intialized to be N(scale_base_mu, scale_base_sigma^2).
            scale_sp : float
                the scale of the base function spline(x).
            base_fun : function
                residual function b(x). Default: torch.nn.SiLU()
            grid_eps : float
                When grid_eps = 1, the grid is uniform; when grid_eps = 0, the grid is partitioned using percentiles of samples. 0 < grid_eps < 1 interpolates between the two extremes.
            grid_range : list/np.array of shape (2,)
                setting the range of grids. Default: [-1,1].
            sp_trainable : bool
                If true, scale_sp is trainable
            sb_trainable : bool
                If true, scale_base is trainable
            device : str
                torch.device
            sparse_init : bool
                if sparse_init = True, sparse initialization is applied.
            wavelet_name: str
                the name of the wavelet family. Must be either cspline m for a cardinal spline of order m
                or a wavelet in pywt.wavelist(kind='discrete')
            wavelet_level: int
                related to the number of points in which the wavelets are sampled. 2**wavelet_level points are 
                max(2**wavelet_level, 1024) points are used for csplines and 2**wavelet_level are used for each 
                unitary interval for the others.
            update_grid: bool
                whether the position and scales of the scaling and wavelet functions are being estimated (True)
                or are fixed (warped wavelets are being used)
            ecdf_interp: str
                whether the ECDF is piecewise constant ('piecewise') or linearly interpolated ('linear')
            device: str
                torch.device
            
        Returns:
        --------
            self
            
        Example
        -------
        >>> from kan.KANLayer import *
        >>> model = KANLayer(in_dim=3, out_dim=5)
        >>> (model.in_dim, model.out_dim)
        """
        super(KANLayer, self).__init__()

        #save basic attrs
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)
        self.basis = basis
        self.wavelet_name = wavelet_name
        self.wavelet_level = wavelet_level
        self.method = None
        self.hard = None
        self.noise_level = None
        self.update_grid = update_grid
        self.J0 = J0
        self.J = None
        self.ecdf_interp = ecdf_interp
        self.cpu_chunked = cpu_chunked

        #store scales and base function
        self.scale_base_mu = scale_base_mu
        self.scale_base_sigma = scale_base_sigma
        if num is None:
                raise ValueError("`num` must be provided.")
        self.num = int(num)
        #grid handling
        if self.basis == "spline":
            self.k = int(k) 
            #grid: shape (in_dim, num+1) but extend with k on both sides via spline_extend_grid
            grid = torch.linspace(grid_range[0], grid_range[1], steps=self.num + 1)[None, :].expand(self.in_dim, self.num + 1)
            grid = spline_extend_grid(grid, k_extend=self.k)
            #keep grid as non-trainble parameter
            self.grid = torch.nn.Parameter(grid).requires_grad_(False)
        elif self.basis == "wavelet":
            #for wavelet, num is the number of wavelet coefficients (details)
            #no approximation is used
            #translation and scales are trainable
            self.k = None #k not used for wavelets
            self.grid_translation = nn.Parameter(
                torch.zeros(in_dim, out_dim, self.num, device=device)
            )
            self.grid_scale = nn.Parameter(
                torch.ones(in_dim, out_dim, self.num, device=device)
            )
            self.register_buffer(
                'grid_norm', None
            )
        elif self.basis == "warped_wavelet":
            #for warped_wavelet, num represents the finest level of details J and J0 the approximation level
            #translation and scales are fixed
            assert self.wavelet_name == "haar" or self.wavelet_name[0:2] == "db", "only 'haar' or 'dbN', N=1,...,8 supported"
            print("For basis == 'warped_wavelet', num = J")
            self.J  = self.num
            assert self.J0 <= self.J , "J0 must be less or equal than J"
            self.J0 = int(J0)
            D = calculate_max_domain(self.wavelet_name) #2N-1 for dbN (Daubechies N)
            
            #number of coefficients self.num from J, J0, and wavelet_name
            self.num = 2 ** (self.J + 1)
            #build scales, translations, norms
            
            def build_cdv_grid_params(J0, J, wavelet_name):
                if wavelet_name == "haar":
                    N = 1
                else: 
                    N = int(wavelet_name[2:])
                n_side = N
            
                def level_params(level):
                    size = 2 ** level
                    if size < 2 * n_side:
                        raise ValueError(
                            f"level {level} too small for N={N}: need 2^{level} >= {2 * n_side} for left/right CDV boundary functions not to overlap."
                        )
                    scales, translations, norms = [], [], []
                    for k in range(size):
                        if k < n_side:
                            scales.append(2.0 ** (-level))
                            translations.append(0.0)
                        elif k >= size - n_side:
                            scales.append(-(2.0 ** (-level)))
                            translations.append(1.0)
                        else:
                            scales.append(2.0 ** (-level))
                            translations.append(k / size)
                        norms.append(2.0 ** (level / 2))
                    return scales, translations, norms
            
                #scaling functions phi_{J0,k}: same left/interior/right split at J0
                scales, translations, norms = level_params(J0)
            
                #wavelet functions psi_{j,k}: j = J0 .. J
                for j in range(J0, J + 1):
                    s, t, n = level_params(j)
                    scales += s
                    translations += t
                    norms += n
            
                return scales, translations, norms
            
            scales, translations, norms = build_cdv_grid_params(self.J0, self.J, self.wavelet_name)
            
            assert len(scales) == self.num, f"Expected {self.num} basis functions, got {len(scales)}"
            
            #register buffers
            def _to_buf(lst):
                t = torch.tensor(lst, dtype=torch.float32, device=device)
                return t.view(1, 1, -1).expand(self.in_dim, self.out_dim, -1).clone()
            
            self.register_buffer('grid_scale', _to_buf(scales))
            self.register_buffer('grid_translation', _to_buf(translations))
            self.register_buffer('grid_norm', _to_buf(norms))
            
        #initialize coefficients depending on basis
        if self.basis == "spline":
            x_positions = self.grid[:, self.k:-self.k].permute(1, 0) #(num_intervals, in_dim)
            noises = (torch.rand(self.num + 1, self.in_dim, self.out_dim, dtype=torch.get_default_dtype()) - 0.5) * noise_scale / max(1, self.num)
            self.coef = torch.nn.Parameter(
                spline_curve2coef(x_positions, noises, self.grid, self.k)
            )
            self.ecdfs = None
            
        elif self.basis == "wavelet":
           #shape: (in_dim, out_dim, num_coefficients)
           self.coef = torch.nn.Parameter(
                (torch.randn(self.in_dim, self.out_dim, self.num, dtype=torch.get_default_dtype(), device=device) - 0.5) * 
                noise_scale / np.sqrt(self.num) 
            )
           self.ecdfs = None
        elif self.basis == "warped_wavelet":
           #shape: (in_dim, out_dim, num_coefficients)
           self.coef = torch.nn.Parameter(
                (torch.randn(self.in_dim, self.out_dim, self.num, dtype=torch.get_default_dtype(), device=device) - 0.5) * 
                noise_scale / np.sqrt(self.num) 
            )
           self.ecdfs = None
           if self.update_grid == True:
             print("basis warped_wavelet implies update_grid = False")
           self.update_grid = False
           
        else:
            raise ValueError(f"Unknown basis: {self.basis}")
        #mask (not trainable)
        if sparse_init:
            self.mask = torch.nn.Parameter(sparse_mask(self.in_dim, self.out_dim)).requires_grad_(False)
        else:
            self.mask = torch.nn.Parameter(torch.ones(self.in_dim, self.out_dim, dtype=torch.get_default_dtype())).requires_grad_(False)

        self.scale_base = torch.nn.Parameter(
            scale_base_mu * 1.0 / np.sqrt(max(1, self.in_dim)) +
            scale_base_sigma * (torch.rand(self.in_dim, self.out_dim, dtype=torch.get_default_dtype()) * 2 - 1) * 1.0 / np.sqrt(max(1, self.in_dim))
        ).requires_grad_(sb_trainable)

        self.scale_sp = torch.nn.Parameter(
            torch.ones(self.in_dim, self.out_dim, dtype=torch.get_default_dtype()) * scale_sp * 1.0 / np.sqrt(max(1, self.in_dim)) * self.mask
        ).requires_grad_(sp_trainable)

        self.base_fun = base_fun
        self.grid_eps = grid_eps

        #device
        self.to(device)

    def to(self, device):
        super(KANLayer, self).to(device)
        self.device = device
        return self
    
    @torch.no_grad()
    def initialize_wavelet_grid_from_data(self, x):
        """
        Initialize wavelet translation and scale parameters using Zhang & Benveniste (1992)
        
        Args:
        --------        
          x: input tensor of shape (batch, in_dim)
        
        Returns:
        --------
            None
        """
        batch, in_dim = x.shape
        
        #min and max per input dimension
        N = x.min(dim=0).values #(in_dim,)
        M = x.max(dim=0).values #(in_dim,)
        
        #Zhang & Benveniste initialization - base values
        translation_base = 0.5 * (M + N) #(in_dim,)
        scale_base = 0.2 * (M - N) #(in_dim,)
        
        #add some variation across coefficients
        for i in range(in_dim):
            for j in range(self.out_dim):
                #create variation across coefficients
                coeff_variation = torch.linspace(-0.5, 0.5, self.num, device=x.device)
                
                #set translation: base + some variation
                self.grid_translation.data[i, j, :] = translation_base[i] + coeff_variation * scale_base[i]
                
                #set scale: base scale with some variation
        self.grid_scale.data[i, j, :] = scale_base[i] * (0.8 + 0.4 * torch.rand(self.num, device=x.device))
        
        #ensure scale is positive
        self.grid_scale.data = self.grid_scale.data.clamp_min(1e-6)
      
    def threshold_coefs(self, method, hard, noise_level):
        """
        Thresholds coefficients of each function in the layer
        
        Args:
        --------
            method: str
                method used to compute the threshold. Must be one of ['universal', 'visushrink', 'universal2', 'warped', 'sureshrink', 'bayesshrink', 'minimax']
            hard: bool
                whether to apply hard (True) or soft (False) threshold
            noise_level: int
                how many levels, starting from the end, are assumed to be noisy
                -1 means all levels
    
        Returns:
        --------
            None
        """

        with torch.no_grad():
            for d in range(self.in_dim):
                for n in range(self.out_dim):
                    threshold = calculate_wavelet_threshold(
                        self.coef[d][n], self.J, method, None, noise_level,
                        J0=self.J0, wavelet_name=self.wavelet_name,
                        update_grid=self.update_grid
                    )
                    self.coef.data[d][n] = apply_wavelet_threshold(
                        self.coef[d][n], threshold, hard, noise_level,
                        J=self.J, J0=self.J0,
                        wavelet_name=self.wavelet_name,
                        update_grid=self.update_grid
                      )
                      
    def apply_ecdf(self, x):
        """
        Applies per‑edge the empirical cumulative distribution functions (ECDFs) to input x
        
        Args:
        --------
            x: torch.tensor of dimension (batch, in_dim) 
                observed data points 
        
        Returns:
        --------
            torch.tensor of dimension (batch, in_dim) with warped values for each edge.
        """
        batch, in_dim = x.shape
        assert in_dim == self.in_dim, f"Expected in_dim {self.in_dim}, got {in_dim}"
    
        #if ECDFs are not initialised, initialise them
        if self.ecdfs is None:
            self.update_ecdfs(x)
    
        #output tensor: (batch, in_dim)
        x_warped = torch.zeros(batch, self.in_dim, device=x.device)
    
        for i in range(self.in_dim):
            x_warped[:, i] = self.ecdfs[i](x[:, i])
    
        return x_warped
    
    
    def update_ecdfs(self, x):
        """
        Update ECDFs for every edge using the current batch x and store them as callables (from calculate_ecdf)
        
        Args:
        --------
            x: torch.tensor of dimension (batch, in_dim)
                observed data points
                
        Returns:
        --------
            None 
        """
        batch, in_dim = x.shape
        assert in_dim == self.in_dim
            
        x_detached = x.detach()
    
        #initialise the list of ecdfs if not already present
        if self.ecdfs is None:
            self.ecdfs = [None] * in_dim
        self.ecdf_data = [None] * in_dim
    
        for i in range(in_dim):
            xi = x_detached[:, i]
            
            ecdf_fn, unique_vals, probs, vals, pts = calculate_ecdf(xi, ecdf_interp=self.ecdf_interp)
            self.ecdfs[i] = ecdf_fn
        
            self.ecdf_data[i] = (self.ecdf_interp, unique_vals, probs, vals, pts)
            
    def forward(self, x, update_ecdf=True):
        """
        KANLayer forward given input x
        
        Args:
        -----
            x : 2D torch.float
                inputs, shape (number of samples, input dimension)
            update_ecdf: bool
                whether the ECDFs should be updated
            
        Returns:
        --------
            y : 2D torch.float
                outputs, shape (number of samples, output dimension)
            preacts : 3D torch.float
                fan out x into activations, shape (number of sampels, output dimension, input dimension)
            postacts : 3D torch.float
                the outputs of activation functions with preacts as inputs
            postspline : 3D torch.float
                the outputs of spline functions with preacts as inputs
        
        Example
        -------
        >>> from kan.KANLayer import *
        >>> model = KANLayer(in_dim=3, out_dim=5)
        >>> x = torch.normal(0,1,size=(100,3))
        >>> y, preacts, postacts, postspline = model(x)
        >>> y.shape, preacts.shape, postacts.shape, postspline.shape
        """
        batch = x.shape[0]
        
        #preacts: expand x to (batch, out_dim, in_dim)
        preacts = x[:, None, :].expand(batch, self.out_dim, self.in_dim).clone()
    
        #base function applied on inputs: base: (batch, in_dim)
        base = self.base_fun(x)
    
        #evaluate spline or wavelet basis functions at x
        if self.basis == "spline":
            y = spline_coef2curve(x, self.grid, self.coef, self.k, self.device)
            postspline = y.clone().permute(0,2,1)
  
        elif self.basis == "wavelet" or self.basis == "warped_wavelet":
            #wavelet_coef2eval to evaluate wavelets
            if self.update_grid == False and update_ecdf: #warped_wavelets and shoukd update ecdfs
                 self.update_ecdfs(x)
            if self.device == "cpu":
                if self.cpu_chunked:
                    def find_chunk_size_eval(self, x, update_grid):
                        with torch.no_grad():
                            test_size = min(64, x.shape[0])
                            process = psutil.Process(os.getpid())
            
                            gc.collect()
                            mem_before = process.memory_info().rss
                            if self.update_grid: #wavelets
                                x_w = x[:test_size].unsqueeze(-1).unsqueeze(-1)
                                x_w = (x_w - self.grid_translation) / self.grid_scale
                            else:
                                #warps and corrects scale for design tensor
                                x_w = self.apply_ecdf(x[:test_size])
                                x_w = x_w.unsqueeze(-1).unsqueeze(-1)
                                x_w = (x_w - self.grid_translation) / self.grid_scale
                            _ = wavelet_coef2eval(x_w, self.coef, wavelet_name=self.wavelet_name,
                                    wavelet_level=self.wavelet_level, update_grid=self.update_grid,
                                    J0=self.J0, grid_norm=self.grid_norm, device = self.device)
                            mem_after = process.memory_info().rss
                            mem_per_sample = max(mem_after - mem_before, 0) / test_size
            
                            safe_free = psutil.virtual_memory().available * 0.5
                            chunk_size = int(safe_free / max(mem_per_sample, 1))
            
                            return max(1, min(chunk_size, x.shape[0]))
                
                    chunk_size = min(50000, find_chunk_size_eval(self, x, self.update_grid))
                    postspline = torch.empty(x.shape[0], self.out_dim, self.in_dim,
                                             device=x.device, dtype=x.dtype)
                    
                    for i in range(0, x.shape[0], chunk_size):
                        end = min(i + chunk_size, x.shape[0])
                        if self.update_grid:
                            x_chunk = x[i:end].unsqueeze(-1).unsqueeze(-1)
                        else:
                            x_chunk = self.apply_ecdf(x[i:end]).unsqueeze(-1).unsqueeze(-1)
                        x_chunk = (x_chunk - self.grid_translation) / self.grid_scale
                        out = wavelet_coef2eval(x_chunk, self.coef,
                                                wavelet_name=self.wavelet_name,
                                                wavelet_level=self.wavelet_level,
                                                update_grid=self.update_grid,
                                                J0=self.J0,
                                                grid_norm=self.grid_norm,
                                                device=self.device)
                        postspline[i:end] = out.permute(0, 2, 1)
                else:
                    postspline = torch.empty(x.shape[0], self.out_dim, self.in_dim,
                                             device=x.device, dtype=x.dtype)
                    if self.update_grid:
                        x_chunk = x.unsqueeze(-1).unsqueeze(-1)
                    else:
                        x_chunk = self.apply_ecdf(x).unsqueeze(-1).unsqueeze(-1)
                    x_chunk = (x_chunk - self.grid_translation) / self.grid_scale
                    out = wavelet_coef2eval(x_chunk, self.coef,
                                            wavelet_name=self.wavelet_name,
                                            wavelet_level=self.wavelet_level,
                                            update_grid=self.update_grid,
                                            J0=self.J0,
                                            grid_norm=self.grid_norm,
                                            device=self.device)
                    postspline = out.permute(0, 2, 1)
                    
            else:
                try:
                    postspline = torch.empty(x.shape[0], self.out_dim, self.in_dim,
                                             device=x.device, dtype=x.dtype)
                    if self.update_grid:
                        x_chunk = x.unsqueeze(-1).unsqueeze(-1)
                    else:
                        x_chunk = self.apply_ecdf(x).unsqueeze(-1).unsqueeze(-1)
                    x_chunk = (x_chunk - self.grid_translation) / self.grid_scale
                    out = wavelet_coef2eval(x_chunk, self.coef,
                                            wavelet_name=self.wavelet_name,
                                            wavelet_level=self.wavelet_level,
                                            update_grid=self.update_grid,
                                            J0=self.J0,
                                            grid_norm=self.grid_norm,
                                            device=self.device)
                    postspline = out.permute(0, 2, 1)
                    
                except torch.cuda.OutOfMemoryError:    
                    def find_chunk_size_eval(self, x, update_grid):
                        with torch.no_grad():
                            free_memory, total_memory = torch.cuda.mem_get_info()
                            torch.cuda.reset_peak_memory_stats()
                            test_size = min(64, x.shape[0])
                            if self.update_grid: #wavelets
                                x_w = x[:test_size].unsqueeze(-1).unsqueeze(-1)
                                x_w = (x_w - self.grid_translation) / self.grid_scale
                            else:
                                #warps and corrects scale for design tensor
                                x_w = self.apply_ecdf(x[:test_size])
                                x_w = x_w.unsqueeze(-1).unsqueeze(-1)
                                x_w = (x_w - self.grid_translation) / self.grid_scale
                            _ = wavelet_coef2eval(x_w, self.coef, wavelet_name=self.wavelet_name,
                                    wavelet_level=self.wavelet_level, update_grid=self.update_grid,
                                    J0=self.J0, grid_norm=self.grid_norm, device = self.device)
                            torch.cuda.synchronize()
                            peak = torch.cuda.max_memory_allocated()  
                            current = torch.cuda.memory_allocated()   
                            mem_per_sample = (peak - current) / test_size
                            
                            safe_free = free_memory * 0.8
                            chunk_size = int(safe_free / max(mem_per_sample, 1))
                            
                            return max(1, min(chunk_size, x.shape[0]))
                
                    chunk_size = find_chunk_size_eval(self, x, self.update_grid)   
        
                    postspline = torch.empty(x.shape[0], self.out_dim, self.in_dim,
                                             device=x.device, dtype=x.dtype)
                    
                    for i in range(0, x.shape[0], chunk_size):
                        end = min(i + chunk_size, x.shape[0])
                        try:
                            if self.update_grid:
                                x_chunk = x[i:end].unsqueeze(-1).unsqueeze(-1)
                            else:
                                x_chunk = self.apply_ecdf(x[i:end]).unsqueeze(-1).unsqueeze(-1)
                            x_chunk = (x_chunk - self.grid_translation) / self.grid_scale
                            out = wavelet_coef2eval(x_chunk, self.coef,
                                                    wavelet_name=self.wavelet_name,
                                                    wavelet_level=self.wavelet_level,
                                                    update_grid=self.update_grid,
                                                    J0=self.J0,
                                                    grid_norm=self.grid_norm,
                                                    device=self.device)
                            postspline[i:end] = out.permute(0, 2, 1)
                            del x_chunk, out
                    
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            #print(f"OOM at chunk {i // chunk_size}, falling back to CPU")
                    
                            cpu = torch.device('cpu')
                            if self.update_grid:
                                x_chunk = x[i:end].cpu().unsqueeze(-1).unsqueeze(-1)
                            else:
                                x_chunk = self.apply_ecdf(x[i:end].cpu()).unsqueeze(-1).unsqueeze(-1)
                    
                            x_chunk = (x_chunk - self.grid_translation.cpu()) / self.grid_scale.cpu()
                            grid_norm_cpu = self.grid_norm.cpu() if self.grid_norm is not None else None
                    
                            out = wavelet_coef2eval(x_chunk, self.coef.cpu(),
                                                    wavelet_name=self.wavelet_name,
                                                    wavelet_level=self.wavelet_level,
                                                    update_grid=self.update_grid,
                                                    J0=self.J0,
                                                    grid_norm=grid_norm_cpu,
                                                    device=cpu)
                    
                            postspline[i:end] = out.permute(0, 2, 1).to(postspline.device)
                            del x_chunk, out, grid_norm_cpu
                            torch.cuda.empty_cache()
                
        else:
            raise ValueError(f"Unknown basis: {self.basis}")
  
        a = torch.cuda.memory_allocated() / 1e6
        r = torch.cuda.memory_reserved() / 1e6
        base_exp = base.unsqueeze(1)  #shape: (batch, 1, in_dim)

        y_scaled = self.scale_base.unsqueeze(0) * base_exp.permute(0, 2, 1) + self.scale_sp.unsqueeze(0) * postspline.permute(0, 2, 1)
        y_scaled = self.mask.unsqueeze(0) * y_scaled

        y_out = torch.sum(y_scaled, dim=1) #shape: (batch, out_dim)
        
        return y_out, preacts, y_scaled.permute(0, 2, 1), postspline
      
    def update_grid_from_samples(self, x, mode='sample'):
        """
        update grid from samples for splines
        
        Args:
        -----
            x : 2D torch.float
                inputs, shape (number of samples, input dimension)
            
        Returns:
        --------
            None
        
        Example
        -------
        >>> model = KANLayer(in_dim=1, out_dim=1, num=5, k=3)
        >>> print(model.grid.data)
        >>> x = torch.linspace(-3,3,steps=100)[:,None]
        >>> model.update_grid_from_samples(x)
        >>> print(model.grid.data)
        """
        batch = x.shape[0]
        x_pos = torch.sort(x, dim=0)[0]
        #spline-specific operations:
        if self.basis != "spline":
            return

        #evaluate current spline on x_pos
        y_eval = spline_coef2curve(x_pos, self.grid, self.coef, self.k)
        num_interval = self.grid.shape[1] - 1 - 2 * self.k

        def get_grid(num_interval):
            ids = [int(batch / num_interval * i) for i in range(num_interval)] + [-1]
            grid_adaptive = x_pos[ids, :].permute(1, 0)
            margin = 0.00
            h = (grid_adaptive[:, [-1]] - grid_adaptive[:, [0]] + 2 * margin) / num_interval
            grid_uniform = grid_adaptive[:, [0]] - margin + h * torch.arange(num_interval + 1)[None, :].to(x.device)
            grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
            return grid

        grid = get_grid(num_interval)

        if mode == 'grid':
            sample_grid = get_grid(2 * num_interval)
            x_pos = sample_grid.permute(1, 0)
            y_eval = spline_coef2curve(x_pos, self.grid, self.coef, self.k)

        self.grid.data = spline_extend_grid(grid, k_extend=self.k)
        self.coef.data = spline_curve2coef(x_pos, y_eval, self.grid, self.k)

    def initialize_grid_from_parent(self, parent, x, mode='sample'):
        """
        update grid from a parent KANLayer & samples for splines
        
        Args:
        -----
            parent : KANLayer
                a parent KANLayer (whose grid is usually coarser than the current model)
            x : 2D torch.float
                inputs, shape (number of samples, input dimension)
            
        Returns:
        --------
            None
          
        Example
        -------
        >>> batch = 100
        >>> parent_model = KANLayer(in_dim=1, out_dim=1, num=5, k=3)
        >>> print(parent_model.grid.data)
        >>> model = KANLayer(in_dim=1, out_dim=1, num=10, k=3)
        >>> x = torch.normal(0,1,size=(batch, 1))
        >>> model.initialize_grid_from_parent(parent_model, x)
        >>> print(model.grid.data)
        """
        batch = x.shape[0]
        if self.basis != "spline":
            return

        x_pos = torch.sort(x, dim=0)[0]
        y_eval = spline_coef2curve(x_pos, parent.grid, parent.coef, parent.k)
        num_interval = self.grid.shape[1] - 1 - 2 * self.k

        def get_grid(num_interval):
            x_pos_local = parent.grid[:, parent.k:-parent.k]
            sp2 = KANLayer(in_dim=1, out_dim=self.in_dim, k=1, num=x_pos_local.shape[1] - 1, scale_base_mu=0.0, scale_base_sigma=0.0).to(x.device)
            sp2_coef = spline_curve2coef(sp2.grid[:, sp2.k:-sp2.k].permute(1, 0).expand(-1, self.in_dim), x_pos_local.permute(1, 0).unsqueeze(dim=2), sp2.grid[:, :], k=1).permute(1, 0, 2)
            sp2.coef.data = sp2_coef
            percentile = torch.linspace(-1, 1, self.num + 1).to(self.device)
            grid_out = sp2(percentile.unsqueeze(dim=1))[0].permute(1, 0)
            return grid_out

        grid = get_grid(num_interval)

        if mode == 'grid':
            sample_grid = get_grid(2 * num_interval)
            x_pos = sample_grid.permute(1, 0)
            y_eval = spline_coef2curve(x_pos, parent.grid, parent.coef, parent.k)

        grid = spline_extend_grid(grid, k_extend=self.k)
        self.grid.data = grid
        self.coef.data = spline_curve2coef(x_pos, y_eval, self.grid, self.k)

    def get_subset(self, in_id, out_id):
        """
        get a smaller KANLayer from a larger KANLayer (used for pruning)
        
        Args:
        -----
            in_id : list
                id of selected input neurons
            out_id : list
                id of selected output neurons
            
        Returns:
        --------
            spb : KANLayer
            
        Example
        -------
        >>> kanlayer_large = KANLayer(in_dim=10, out_dim=10, num=5, k=3)
        >>> kanlayer_small = kanlayer_large.get_subset([0,9],[1,2,3])
        >>> kanlayer_small.in_dim, kanlayer_small.out_dim
        (2, 3)
        """
        #was not updated for wavelets
        spb = KANLayer(
            in_dim=len(in_id),
            out_dim=len(out_id),
            num=self.num,
            k=self.k,
            basis=self.basis,
            base_fun=self.base_fun,
            device=self.device,
            sp_trainable=self.scale_sp.requires_grad,
            sb_trainable=self.scale_base.requires_grad,
            sparse_init=False,
            wavelet_name=self.wavelet_name)
        
        spb.grid.data = self.grid[in_id]
        spb.coef.data = self.coef[in_id][:, out_id].clone()
        spb.scale_base.data = self.scale_base[in_id][:, out_id].clone()
        spb.scale_sp.data = self.scale_sp[in_id][:, out_id].clone()
        spb.mask.data = self.mask[in_id][:, out_id].clone()

        spb.in_dim = len(in_id)
        spb.out_dim = len(out_id)
        return spb

    def swap(self, i1, i2, mode='in'):
        """
        swap the i1 neuron with the i2 neuron in input (if mode == 'in') or output (if mode == 'out') 
        
        Args:
        -----
            i1 : int
            i2 : int
            mode : str
                mode = 'in' or 'out'
            
        Returns:
        --------
            None
            
        Example
        -------
        >>> from kan.KANLayer import *
        >>> model = KANLayer(in_dim=2, out_dim=2, num=5, k=3)
        >>> print(model.coef)
        >>> model.swap(0,1,mode='in')
        >>> print(model.coef)
        """
        #was not updated for wavelets

        with torch.no_grad():
            def swap_(data, i1_, i2_, mode_='in'):
                if mode_ == 'in':
                    data[i1_], data[i2_] = data[i2_].clone(), data[i1_].clone()
                elif mode_ == 'out':
                    data[:, i1_], data[:, i2_] = data[:, i2_].clone(), data[:, i1_].clone()

            if mode == 'in':
                swap_(self.grid.data, i1, i2, mode='in')
            swap_(self.coef.data, i1, i2, mode=mode)
            swap_(self.scale_base.data, i1, i2, mode=mode)
            swap_(self.scale_sp.data, i1, i2, mode=mode)
            swap_(self.mask.data, i1, i2, mode=mode)
