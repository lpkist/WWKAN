import torch
import gc #added imports
import os
import psutil

def B_batch(x, grid, k=0, extend=True, device='cpu'):
    '''
    evaluate x on B-spline bases
    
    Args:
    -----
        x : 2D torch.tensor
            inputs, shape (number of splines, number of samples)
        grid : 2D torch.tensor
            grids, shape (number of splines, number of grid points)
        k : int
            the piecewise polynomial order of splines.
        extend : bool
            If True, k points are extended on both ends. If False, no extension (zero boundary condition). Default: True
        device : str
            devicde
    
    Returns:
    --------
        spline values : 3D torch.tensor
            shape (batch, in_dim, G+k). G: the number of grid intervals, k: spline order.
      
    Example
    -------
    >>> from kan.spline import B_batch
    >>> x = torch.rand(100,2)
    >>> grid = torch.linspace(-1,1,steps=11)[None, :].expand(2, 11)
    >>> B_batch(x, grid, k=3).shape
    '''
    
    x = x.unsqueeze(dim=2)
    grid = grid.unsqueeze(dim=0)
    
    if k == 0:
        value = (x >= grid[:, :, :-1]) * (x < grid[:, :, 1:])
    else:
        B_km1 = B_batch(x[:,:,0], grid=grid[0], k=k - 1)
        
        value = (x - grid[:, :, :-(k + 1)]) / (grid[:, :, k:-1] - grid[:, :, :-(k + 1)]) * B_km1[:, :, :-1] + (
                    grid[:, :, k + 1:] - x) / (grid[:, :, k + 1:] - grid[:, :, 1:(-k)]) * B_km1[:, :, 1:]
    
    # in case grid is degenerate
    value = torch.nan_to_num(value)
    return value


#renamed the function and changed argument device
def spline_coef2curve(x_eval, grid, coef, k, device=torch.device("cpu")):
    '''
    converting B-spline coefficients to B-spline curves. Evaluate x on B-spline curves (summing up B_batch results over B-spline basis).
    
    Args:
    -----
        x_eval : 2D torch.tensor
            shape (batch, in_dim)
        grid : 2D torch.tensor
            shape (in_dim, G+2k). G: the number of grid intervals; k: spline order.
        coef : 3D torch.tensor
            shape (in_dim, out_dim, G+k)
        k : int
            the piecewise polynomial order of splines.
        device : str
            device
        
    Returns:
    --------
        y_eval : 3D torch.tensor
            shape (batch, in_dim, out_dim)
        
    '''
    #added this to handle OOM error
    if device == 'cpu':
        try:
            b_splines = B_batch(x_eval, grid, k=k)
        except RuntimeError as e:
            oom_markers = ("out of memory", "not enough memory", "bad_alloc", "can't allocate memory")
            if not any(m in str(e).lower() for m in oom_markers):
                raise

            def find_chunk_size(x_eval, grid, k):
                test_size = min(64, x_eval.shape[0])
                process = psutil.Process(os.getpid())

                gc.collect()
                mem_before = process.memory_info().rss

                _ = B_batch(x_eval[:test_size], grid, k=k)

                mem_after = process.memory_info().rss
                mem_per_sample = max(mem_after - mem_before, 0) / test_size

                safe_free = psutil.virtual_memory().available * 0.5
                chunk_size = int(safe_free / max(mem_per_sample, 1))

                return max(1, min(chunk_size, x_eval.shape[0]))
            
            chunk_size = find_chunk_size(x_eval, grid, k)
            for i in range(0, x_eval.shape[0], chunk_size):
                end = min(i + chunk_size, x_eval.shape[0])
                x_chunk = x_eval[i:end]
                b_splines[i:end] = B_batch(x_chunk, grid, k=k)
    else:
        b_splines = torch.empty(x_eval.shape[0], x_eval.shape[1], coef.shape[2],
                                     device=x_eval.device, dtype=x_eval.dtype)
        try:
            b_splines = B_batch(x_eval, grid, k=k)

        except torch.cuda.OutOfMemoryError:
            def find_chunk_size(x_eval, grid, k):
                free_memory, total_memory = torch.cuda.mem_get_info()
                test_size = min(64, x_eval.shape[0])
                
                torch.cuda.reset_peak_memory_stats()
                _ = B_batch(x_eval[:test_size], grid, k=k)
                torch.cuda.synchronize()
                
                peak = torch.cuda.max_memory_allocated()
                current = torch.cuda.memory_allocated() 
                mem_per_sample = (peak - current) / test_size
                
                safe_free = free_memory * 0.8
                chunk_size = int(safe_free / max(mem_per_sample, 1))
                
                return max(1, min(chunk_size, x_eval.shape[0]))
    
            chunk_size = find_chunk_size(x_eval, grid, k)
            for i in range(0, x_eval.shape[0], chunk_size):
                end = min(i + chunk_size, x_eval.shape[0])
                x_chunk = x_eval[i:end]
                try:
                    b_splines[i:end] = B_batch(x_chunk, grid, k=k)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    b_splines[i:end] = B_batch(x_chunk.cpu(), grid.cpu(), k=k).to(x_eval.device)
    
    y_eval = torch.einsum('ijk,jlk->ijl', b_splines, coef.to(b_splines.device))
    
    return y_eval

#changed the name
def spline_curve2coef(x_eval, y_eval, grid, k):
    '''
    converting B-spline curves to B-spline coefficients using least squares.
    
    Args:
    -----
        x_eval : 2D torch.tensor
            shape (batch, in_dim)
        y_eval : 3D torch.tensor
            shape (batch, in_dim, out_dim)
        grid : 2D torch.tensor
            shape (in_dim, grid+2*k)
        k : int
            spline order
            
    Returns:
    --------
        coef : 3D torch.tensor
            shape (in_dim, out_dim, G+k)
    '''
    batch = x_eval.shape[0]
    in_dim = x_eval.shape[1]
    out_dim = y_eval.shape[2]
    n_coef = grid.shape[1] - k - 1
    mat = B_batch(x_eval, grid, k)
    mat = mat.permute(1,0,2)[:,None,:,:].expand(in_dim, out_dim, batch, n_coef)
    y_eval = y_eval.permute(1,2,0).unsqueeze(dim=3)
    device = mat.device
    
    if device == 'cpu':
        try:
            coef = torch.linalg.lstsq(mat, y_eval).solution[:,:,:,0]
        except:
            print('lstsq failed')
    else:
        try:
            coef = torch.linalg.lstsq(mat, y_eval).solution[:,:,:,0]
        except:
            try: 
                coef = torch.linalg.lstsq(mat.to(device), y_eval.to(device)).solution[:,:,:,0]
                coef = coef.to(device)
            except:
                print('lstsq failed')
    return coef

#changed the name
def spline_extend_grid(grid, k_extend=0):
    '''
    extend grid
    '''
    h = (grid[:, [-1]] - grid[:, [0]]) / (grid.shape[1] - 1)

    for i in range(k_extend):
        grid = torch.cat([grid[:, [0]] - h, grid], dim=1)
        grid = torch.cat([grid, grid[:, [-1]] + h], dim=1)

    return grid
