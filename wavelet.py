import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import pywt
import numpy as np
from scipy.interpolate import BSpline, interp1d
from statsmodels.distributions.empirical_distribution import ECDF
from functools import lru_cache
from .cdv_data import DATA as _RAW_DATA

def cardinal_bspline(m):
    '''generates a cardinal B-spline of order m'''
    k = m - 1
    t = np.arange(m + 1, dtype=float)
    spline = BSpline.basis_element(t, extrapolate=False)
    
    #zero outside the domain
    class ZeroOutsideBSpline(BSpline):
        def __call__(self, x):
            y = super().__call__(x)
            return np.nan_to_num(y, nan=0.0)

    return ZeroOutsideBSpline(spline.t, spline.c, spline.k, extrapolate=False)

@lru_cache(maxsize=32)
def _get_wavelet_grids(wavelet_name, wavelet_level):
    '''
    precomputes dense 1D grids for wavelets on CPU, handling all pywt families
    
    Args:
    -----
        wavelet_name: str
            the name of the wavelet family. Must be either cspline m for a cardinal spline of order m
            or a wavelet in pywt.wavelist(kind='discrete')
        wavelet_level: int
            related to the number of points in which the wavelets are sampled. 2**wavelet_level points are 
            max(2**wavelet_level, 1024) points are used for csplines and 2**wavelet_level are used for each 
            unitary interval for the others
    
    Returns:
    --------
        a tuple with x values and phi and psi evaluated on them as torch.tensor
    '''
    #cardinal splines of order m are called csplinem
    if "cspline" in wavelet_name:
        m = int(wavelet_name.replace("cspline", ""))
        phi_func = cardinal_bspline(m)
        
        qs = {"m2": np.array([1, -6, 10, -6, 1]),
              "m3": np.array([1, -29, 147, -303, 303, -147, 29, -1]),
              "m4": np.array([1, -124, 1677, -7904, 18482, -24264, 18482, -7904, 1677, -124, 1])}
        q = qs[f"m{m}"] / (2**(m-1) * math.factorial(2*m - 1))
        j = np.arange(len(q))
        
        def psi_func(x):
            x = np.asarray(x)
            X = 2 * x[:, None] - j[None, :]
            vals = phi_func(X)                  
            return vals @ q 
            
        x_min = 0.0
        x_max = (m + len(q) - 1) / 2.0
        num_points = max(2**wavelet_level, 1024) 
        x_np = np.linspace(x_min, x_max, num_points)
        
        phi_np = phi_func(x_np)
        psi_np = psi_func(x_np)
        
    else:
        #check pywt lists to handle Orthogonal wavelets
        discrete_wavelets = pywt.wavelist(kind='discrete')
        
        if wavelet_name in discrete_wavelets:
            wave_data = pywt.Wavelet(wavelet_name).wavefun(level=wavelet_level)
            assert len(wave_data) == 3, f"This is not a orthogonal wavelet"
            #orthogonal: returns phi, psi, x
            phi_np, psi_np, x_np = wave_data
        else:
            raise ValueError(f"Wavelet '{wavelet_name}' is not recognized by pywt.")
            
    return (torch.tensor(x_np, dtype=torch.float32), 
            torch.tensor(phi_np, dtype=torch.float32), 
            torch.tensor(psi_np, dtype=torch.float32))

@lru_cache(maxsize=32)

def _torch_interpolate(x_tensor, x_grid, y_grid):
    '''
    differentiable 1D linear interpolation in pytorch
    
    Args:
    -----
        x_tensor: torch.tensor
            tensor in which the function will be evaluated
        x_grid: torch.tensor
            tensor in which the function was sampled
        y_grid: torch.tensor
            tensor of the values of the function on each sampled point
        
    Returns:
    --------
        interpolated values of the function in the points of x_tensor
    '''
    #xlims and grid size
    x_min, x_max = x_grid[0], x_grid[-1]
    grid_size = len(x_grid)
    
    mask = (x_tensor >= x_min) & (x_tensor <= x_max)
    #normalize the inputs in the x_grid scale
    scale = (grid_size - 1) / (x_max - x_min)
    idx_float = (x_tensor.clamp(x_min, x_max) - x_min) * scale
    
    #indexes of the neighbors of each value in x_tensor and respective y values
    idx_lo = idx_float.long().clamp(max=grid_size - 2)
    idx_hi = idx_lo + 1
    
    #linear interpolation
    weight = idx_float - idx_lo
    y_interp = torch.lerp(y_grid[idx_lo], y_grid[idx_hi], weight)
    
    #interpolated between, zero outside
    return torch.where(mask, y_interp, 0.0)

def wavelet_interp(wavelet_name, wavelet_level, device):
    '''
    Calculates differentiable pytorch closures for phi and psi
    
    Args:
    -----
        wavelet_name: str
            the name of the wavelet family. Must be either cspline m for a cardinal spline of order m
            or a wavelet in pywt.wavelist(kind='discrete')
        wavelet_level: int
            related to the number of points in which the wavelets are sampled. 2**wavelet_level points are 
            max(2**wavelet_level, 1024) points are used for csplines and 2**wavelet_level are used for each 
            unitary interval for the others.
    
    Returns:
    --------
        phi and psi closures interpolated in a differentiable way
    '''
    x_grid, phi_grid, psi_grid = _get_wavelet_grids(wavelet_name, wavelet_level)
    x_grid = x_grid.to(device)
    phi_grid = phi_grid.to(device)
    psi_grid = psi_grid.to(device)
    
    def phi_interp(tensor):
        return _torch_interpolate(tensor, x_grid, phi_grid)

    def psi_interp(tensor):
        return _torch_interpolate(tensor, x_grid, psi_grid)
        
    return phi_interp, psi_interp

DATA = {}
for _N, _d in _RAW_DATA.items():
    DATA[_N] = dict(
        interior=np.array(_d["interior"]),
        interior_needs_rescale=_d["interior_needs_rescale"],
        left=_d["left"],
        right=_d["right"],
    )

_interior_cache = {}

def cascade_interior(h, n_start, n_iter):
    """
    Standard scalar cascade for the interior scaling function.
    phi(x) = sqrt(2) * sum_n h[n] * phi(2x - n)
    Returns array sampled at spacing 2^-n_iter over [n_start, n_start+len(h)-1].
    Computed via pywt's cascade algorithm.
    """
    key = (tuple(np.round(h, 15)), n_start, n_iter)
    cached = _interior_cache.get(key)
    if cached is not None:
        return cached

    rec_lo = list(h)
    L = len(rec_lo)
    dec_lo = rec_lo[::-1]
    rec_hi = [((-1) ** k) * rec_lo[L - 1 - k] for k in range(L)]
    dec_hi = rec_hi[::-1]
    w = pywt.Wavelet(name="cdv_tmp", filter_bank=[dec_lo, dec_hi, rec_lo, rec_hi])
    _, _, phi_r, _, x = w.wavefun(level=n_iter)
    result = (phi_r, n_start)
    _interior_cache[key] = result
    return result


def cascade_edge(h_int, n_start_int, table, N, n_iter):
    """
    Vector cascade for the N edge scaling functions phi_left_k,
    k=0,...,N-1, each on [0, N+k].
    """
    phi_int_fine, int_lo = cascade_interior(h_int, n_start_int, n_iter)
    L_int = len(phi_int_fine)

    grids = {k: np.zeros((N + k) + 1) for k in range(N)}
    for k in range(N):
        grids[k][len(grids[k]) // 2] = 1.0  #arbitrary seed

    for level in range(1, n_iter + 1):
        new_grids = {}
        for k in range(N):
            length = (N + k) * (2 ** level) + 1
            i = np.arange(length)
            val = np.zeros(length)
            entries = table[k]
            for j, (coef, _) in enumerate(entries):
                if j < N:
                    l = j
                    src = grids[l]
                    upto = min(length, len(src))
                    val[:upto] += coef * src[:upto]
                else:
                    m = j  #m runs N,...,N+2k contiguously with j
                    #idx_fine = (2*x - m - int_lo) * 2^n_iter, with x=i/2^level, evaluated at the n_iter interior resolution
                    idx_fine = (2 * i * (2 ** (n_iter - level))
                                - (m + int_lo) * (2 ** n_iter))
                    valid = (idx_fine >= 0) & (idx_fine < L_int)
                    val[valid] += coef * phi_int_fine[idx_fine[valid]]
            new_grids[k] = np.sqrt(2.0) * val
        grids = new_grids
    return grids, phi_int_fine, int_lo


def cascade_edge_wavelets(h_int, n_start_int, table, N, n_iter, phi_left_grids):
    """
    Vectorized companion to cascade_edge
    """
    phi_int_fine, int_lo = cascade_interior(h_int, n_start_int, n_iter + 1)
    L_int = len(phi_int_fine)

    psis = {}
    for k in range(N):
        entries = table[k]
        length = (N + k) * (2 ** n_iter) + 1
        i = np.arange(length)
        val = np.zeros(length)
        for j, (_, gcoef) in enumerate(entries):
            if j < N:
                l = j
                src = phi_left_grids[l]
                idx2 = 2 * i
                valid = idx2 < len(src)
                val[valid] += gcoef * src[idx2[valid]]
            else:
                m = j
                idx_fine = (2 * i * (2 ** ((n_iter + 1) - n_iter))
                            - (m + int_lo) * (2 ** (n_iter + 1)))
                valid = (idx_fine >= 0) & (idx_fine < L_int)
                val[valid] += gcoef * phi_int_fine[idx_fine[valid]]
        psis[k] = np.sqrt(2.0) * val
    return psis


def make_boundary_patcher(h_filter, n_start, table, N,
                           threshold=0.05, base_n_iter=12,
                           interior_n_iter=14, max_levels=90):
    """
    Computes phi_left_k(x) (in local coordinates, support [0,N+k]).
    """
    H = np.zeros((N, N))
    edge_terms = {k: [] for k in range(N)}
    for k in range(N):
        entries = table[k]
        for l in range(N):
            H[k, l] = entries[l][0]
        for j in range(N, len(entries)):
            edge_terms[k].append((j, entries[j][0]))

    phi_int_fine, int_lo = cascade_interior(h_filter, n_start, interior_n_iter)

    def interior_at(x):
        idx = round((x - int_lo) * (2 ** interior_n_iter))
        if 0 <= idx < len(phi_int_fine):
            return phi_int_fine[idx]
        return 0.0

    base_grids, _, _ = cascade_edge(h_filter, n_start, table, N, base_n_iter)

    def base_at(k, x):
        L = len(base_grids[k])
        idx = round(x * (2 ** base_n_iter))
        idx = min(max(idx, 0), L - 1)
        return base_grids[k][idx]

    def phi_near_zero(k, x):
        if x <= 0:
            levels, y0 = max_levels, threshold
        else:
            levels = max(int(np.ceil(np.log2(threshold / x))), 0)
            y0 = x * (2 ** levels)
        v = np.array([base_at(l, y0) for l in range(N)])
        y = y0
        for _ in range(levels):
            y_next = y / 2
            newv = np.zeros(N)
            for kk in range(N):
                s = sum(H[kk, l] * v[l] for l in range(N))
                for (m, hc) in edge_terms[kk]:
                    s += hc * interior_at(2 * y_next - m)
                newv[kk] = np.sqrt(2.0) * s
            v = newv
            y = y_next
        return v[k]

    def patch(grids, n_iter):
        patched = {k: grids[k].copy() for k in range(N)}
        n_patch = int(np.ceil(threshold * (2 ** n_iter)))
        for k in range(N):
            n_patch_k = min(n_patch, len(patched[k]))
            for i in range(n_patch_k):
                x = i / (2 ** n_iter)
                patched[k][i] = phi_near_zero(k, x)
        return patched

    return patch, phi_near_zero


def build_all(N, n_iter):
    d = DATA[N]
    h_int = d["interior"] / (np.sqrt(2.0) if d["interior_needs_rescale"] else 1.0)
    n_start_int = -N + 1

    phi_left, phi_int_fine, int_lo = cascade_edge(h_int, n_start_int, d["left"], N, n_iter)

    h_int_rev = h_int[::-1]
    n_start_rev = n_start_int
    phi_right, _, _ = cascade_edge(h_int_rev, n_start_rev, d["right"], N, n_iter)
    
    #patch boundaries
    patch_left, _ = make_boundary_patcher(h_int, n_start_int, d["left"], N)
    phi_left = patch_left(phi_left, n_iter)
    patch_right, _ = make_boundary_patcher(h_int_rev, n_start_rev, d["right"], N)
    phi_right = patch_right(phi_right, n_iter)

    psi_left = cascade_edge_wavelets(h_int, n_start_int, d["left"], N, n_iter, phi_left)
    psi_right = cascade_edge_wavelets(h_int_rev, n_start_rev, d["right"], N, n_iter, phi_right)

    return phi_left, psi_left, phi_right, psi_right

def get_cdv_boundary_functions(wavelet_name, wavelet_level):
    """
    Produces the four raw (numpy) boundary/interior dicts, keyed k=0,...,N-1.
    """
    N = int(wavelet_name[2:])
    if N not in DATA:
        raise ValueError(f"No CDV boundary tables available for N={N} "
                          f"(available: {sorted(DATA.keys())})")

    phi_left, psi_left, phi_right, psi_right = build_all(N, n_iter=wavelet_level)
    return phi_left, psi_left, phi_right, psi_right


@lru_cache(maxsize=32)
def _get_cdv_boundary_grids(wavelet_name, wavelet_level):
    if wavelet_name == "haar":
        N = 1
    else: 
        N = int(wavelet_name[2:])
    if N == 1:
        #Haar: no boundary correction needed, so every inner dict is empty.
        empty = {}
        return {
            "phi_left": empty, "psi_left": empty,
            "phi_right": empty, "psi_right": empty,
        }

    phi_left, psi_left, phi_right, psi_right = get_cdv_boundary_functions(wavelet_name, wavelet_level)

    def to_grids(func_dict, flip=False):
        grids = {}
        for k in range(N):
            y_np = np.asarray(func_dict[k])
            if flip:
                y_np = y_np[::-1].copy() #.copy() avoids negative-stride tensor error
            L_k = len(y_np)
            x = torch.linspace(0, N + k, L_k, dtype=torch.float32)
            y = torch.as_tensor(y_np, dtype=torch.float32)
            grids[k] = (x, y)
        return grids

    return {
        "phi_left":  to_grids(phi_left,  flip=False),
        "psi_left":  to_grids(psi_left,  flip=False),
        "phi_right": to_grids(phi_right, flip=True), 
        "psi_right": to_grids(psi_right, flip=True), 
    }

def cdv_wavelet_interp(wavelet_name, wavelet_level, device):
    phi_interior_interp, psi_interior_interp = wavelet_interp(wavelet_name, wavelet_level, device)

    boundary_grids = _get_cdv_boundary_grids(wavelet_name, wavelet_level)

    def _make_boundary_interp(grids):
        device_grids = {
              k: (x.to(device), y.to(device)) 
              for k, (x, y) in grids.items()
          }
        def interp(k, tensor):
            x_grid_k, y_grid_k = device_grids[k]
            return _torch_interpolate(tensor, x_grid_k, y_grid_k)
        return interp

    phi_left_interp  = _make_boundary_interp(boundary_grids['phi_left'])
    psi_left_interp  = _make_boundary_interp(boundary_grids['psi_left'])
    phi_right_interp = _make_boundary_interp(boundary_grids['phi_right'])
    psi_right_interp = _make_boundary_interp(boundary_grids['psi_right'])

    return (phi_interior_interp, psi_interior_interp,
            phi_left_interp, psi_left_interp,
            phi_right_interp, psi_right_interp)

def get_level_slices(J, J0, wavelet_name):
    '''
    Computes a dict {level_label: (start, end)} for the wavelet basis structure.

    Args:
    -----
        J: int 
            finest level of detail in the wavelet decomposition
        J0: int
            approximation level in the wavelet decomposition
        wavelet_name: str
            the name of the wavelet family. Must be either cspline m for a cardinal spline of order m
            or a wavelet in pywt.wavelist(kind='discrete')
            
    Returns:
    --------
        dict {level_label: (start, end)} for the new basis structure
        level_label: 'phi_J0' for scaling, j=J0,...,J for details

    '''
    slices = {}
    cursor = 0

    #scaling functions at J0 (approximation)
    n = 2 ** J0
    slices[f'phi_{J0}'] = (cursor, cursor + n)
    cursor += n

    #wavelet functions at each level j = J0,...,J (details)
    for j in range(J0, J + 1):
        n = 2 ** j
        slices[f'psi_{j}'] = (cursor, cursor + n)
        cursor += n

    return slices


def estimate_noise_sigma(coeffs, J, J0=0, wavelet_name=None,
                         noise_level=1, update_grid=True):
    '''
    Estimates the standard-deviation sigma of the noise

    Args:
    -----
        coeffs: torch.tensor
            coefficients (approximation and details)
        J: int 
            finest level of detail in the wavelet decomposition
        J0: int
            approximation level in the wavelet decomposition
        wavelet_name: str
            the name of the wavelet family. Must be either cspline m for a cardinal spline of order m
            or a wavelet in pywt.wavelist(kind='discrete')
        noise_level: int
            how many levels, starting from the end, are assumed to be noisy
            -1 means all levels
        update_grid: bool
            whether the position and scales of the scaling and wavelet functions are being estimated (True)
            or are fixed (warped wavelets are being used)
            
    Returns:
    --------
        float with the noise estimate

    '''
    if update_grid:
        #gets the details and append all in detail_coeffs_list
        num_coeffs = coeffs.shape[-1]
        J_ = num_coeffs.bit_length() - 1
        detail_coeffs_list = []
        if noise_level == -1:
            detail_coeffs_list.append(coeffs.reshape(-1))
        else:
            for lvl in range(1, noise_level + 1):
                j = J_ - lvl
                start = 1 + (2**j - 1)
                end = min(start + 2**j, num_coeffs)
                if start >= end:
                    continue
                detail_coeffs_list.append(coeffs[..., start:end].reshape(-1))

    else:
        #warped wavelet
        #get start and end of each level of approximation and detail
        slices = get_level_slices(J, J0, wavelet_name)
        detail_coeffs_list = []

        if noise_level == -1:
            #use all detail levels (skip scaling)
            for j in range(J0, J + 1):
                s, e = slices[f'psi_{j}']
                detail_coeffs_list.append(coeffs[..., s:e].reshape(-1))
        else:
            #use only finest noise_level detail levels in the estimate
            finest_levels = list(range(J, max(J0, J - noise_level + 1) - 1, -1))
            for j in finest_levels:
                s, e = slices[f'psi_{j}']
                detail_coeffs_list.append(coeffs[..., s:e].reshape(-1))

    if len(detail_coeffs_list) == 0:
        return 1.0

    detail_coeffs = torch.cat(detail_coeffs_list)
    sigma = torch.median(torch.abs(detail_coeffs)).item() / 0.6745 #MAD to estimate sigma, corrected by the gaussian factor
    return max(sigma, 1e-8)


def calculate_wavelet_threshold(coeffs, J=0, method='visushrink', batch_size=None,
                                noise_level=1, J0=0, wavelet_name=None,
                                update_grid=True):
    '''
    Calculates the threshold value to be used in the shrinkage procedure

    Args:
    -----
        coeffs: torch.tensor
            coefficients (approximation and details)
        J: int 
            finest level of detail in the wavelet decomposition
        method: str
            method used to compute the threshold. Must be one of ['universal', 'visushrink', 'universal2', 'warped', 'sureshrink', 'bayesshrink', 'minimax']
        batch_size: int
            number of observations in each batch
        noise_level: int
            how many levels, starting from the end, are assumed to be noisy
            -1 means all levels
        J0: int
            approximation level in the wavelet decomposition
        wavelet_name: str
            the name of the wavelet family. Must be either cspline m for a cardinal spline of order m
            or a wavelet in pywt.wavelist(kind='discrete')
        update_grid: bool
            whether the position and scales of the scaling and wavelet functions are being estimated (True)
            or are fixed (warped wavelets are being used)
            
    Returns:
    --------
        float with the threshold value

    '''
                                    
    sigma = estimate_noise_sigma(coeffs, J, J0, wavelet_name,
                                 noise_level, update_grid)

    if update_grid:
        n_total_details = len(coeffs) - 1

        if method in ['universal', 'visushrink']:
            N = batch_size if batch_size is not None else n_total_details
            return float(sigma * math.sqrt(2 * np.log(N)))

        elif method in ['universal2', 'warped']:
            N = batch_size if batch_size is not None else n_total
            return float(sigma * math.sqrt(2 * np.log(N) / N))

        elif method == 'sureshrink':
            all_details = coeffs[1:]
            d = all_details.abs().sort().values
            n = d.numel()
            d_sq_cumsum = torch.cumsum(d ** 2, dim=0)
            i = torch.arange(n, device=d.device, dtype=d.dtype)
            risks = 2 * i - n + d_sq_cumsum + (n - i) * d ** 2
            return float(d[risks.argmin()])

        elif method == 'bayesshrink':
            all_details = coeffs[1:]
            sigma_y_sq = torch.mean(all_details**2).item()
            sigma_x_sq = max(sigma_y_sq - sigma**2, 0)
            sigma_x = math.sqrt(sigma_x_sq)
            return float(sigma**2 / sigma_x) if sigma_x > 0 \
                   else float(torch.max(torch.abs(all_details)).item())

        elif method == 'minimax':
            if n_total_details <= 4:  return 0.0
            if n_total_details <= 32: return float(sigma * 1.34)
            return float(sigma * (0.3936 + 0.1829 * np.log2(n_total_details)))

    else:
        #warped wavelet
        slices = get_level_slices(J, J0, wavelet_name)

        #all wavelet coefficients (exclude approximation)
        all_psi = torch.cat([
            coeffs[..., s:e].reshape(-1)
            for j in range(J0, J + 1)
            for s, e in [slices[f'psi_{j}']]
        ])
        n_total = len(all_psi)

        if method in ['universal', 'visushrink']:
            N = batch_size if batch_size is not None else n_total
            return float(sigma * math.sqrt(2 * np.log(N)))

        elif method in ['universal2', 'warped']:
            N = batch_size if batch_size is not None else n_total
            return float(sigma * math.sqrt(2 * np.log(N) / N))

        elif method == 'sureshrink':
            d = all_psi.abs().sort().values
            n = d.numel()
            d_sq_cumsum = torch.cumsum(d ** 2, dim=0)
            i = torch.arange(n, device=d.device, dtype=d.dtype)
            risks = 2 * i - n + d_sq_cumsum + (n - i) * d ** 2
            return float(d[risks.argmin()])

        elif method == 'bayesshrink':
            sigma_y_sq = torch.mean(all_psi**2).item()
            sigma_x_sq = max(sigma_y_sq - sigma**2, 0)
            sigma_x = math.sqrt(sigma_x_sq)
            return float(sigma**2 / sigma_x) if sigma_x > 0 \
                   else float(torch.max(torch.abs(all_psi)).item())

        elif method == 'minimax':
            if n_total <= 4:  return 0.0
            if n_total <= 32: return float(sigma * 1.34)
            return float(sigma * (0.3936 + 0.1829 * np.log2(n_total)))

    raise ValueError(f"Unknown method: {method}")


def apply_wavelet_threshold(coeffs, threshold, hard=True, noise_level=1,
                            J=None, J0=0, wavelet_name=None, update_grid=True):
    '''
    Applies the threshold to the detail coefficients

    Args:
    -----
        coeffs: torch.tensor
            coefficients (approximation and details)
        threshold: float
            threshold value
        hard: bool
            whether to apply hard (True) or soft (False) threshold
        noise_level: int
            how many levels, starting from the end, are to be thresholded
            -1 means all levels
        J: int 
            finest level of detail in the wavelet decomposition
        J0: int
            approximation level in the wavelet decomposition
        wavelet_name: str
            the name of the wavelet family. Must be either cspline m for a cardinal spline of order m
            or a wavelet in pywt.wavelist(kind='discrete')
        update_grid: bool
            whether the position and scales of the scaling and wavelet functions are being estimated (True)
            or are fixed (warped wavelets are being used)
            
    Returns:
    --------
        torch.tensor with the thresholded coefficients

    '''
    coeffs = coeffs.clone()

    if update_grid: 
        num_coeffs = coeffs.shape[-1]
        J_ = int(torch.log2(torch.tensor(num_coeffs)).item())

        if noise_level == -1:
            if hard:
                coeffs = coeffs * (torch.abs(coeffs) > threshold).float()
            else:
                coeffs = torch.sign(coeffs) * torch.clamp(
                    torch.abs(coeffs) - threshold, min=1e-12)
            return coeffs

        for j in range(max(J_ - noise_level, 0), J_):
            start = 1 + (2**j - 1)
            end = min(start + 2**j, num_coeffs)
            if start >= end: continue
            _apply_thresh(coeffs, start, end, threshold, hard)

        return coeffs

    else:
        #warped wavelet
        slices = get_level_slices(J, J0, wavelet_name)

        if noise_level == -1:
            #threshold all detail levels
            finest_levels = list(range(J0, J + 1))
        else:
            #threshold only finest noise_level wavelet levels
            finest_levels = list(range(J, max(J0, J - noise_level) - 1, -1))

        for j in finest_levels:
            s, e = slices[f'psi_{j}']
            _apply_thresh(coeffs, s, e, threshold, hard)

        #approximation coefficients always kept unchanged
        return coeffs


def _apply_thresh(coeffs, start, end, threshold, hard):
    '''
    Auxiliar function to apply threshold to coeffs[..., start:end]
    
    Args:
    -----
        coeffs: torch.tensor
            coefficients (approximation and details)
        start: int
            start of the slice of coefficients to be thresholded
        end: int
            end of the slice of coefficients to be thresholded            
        threshold: float
            threshold value
        hard: bool
            whether to apply hard (True) or soft (False) threshold
            
    Returns:
    --------
        torch.tensor with the thresholded coefficients
    
    '''
    if hard:
        coeffs[..., start:end] = coeffs[..., start:end] * \
            (torch.abs(coeffs[..., start:end]) > threshold).float()
    else:
        coeffs[..., start:end] = torch.sign(coeffs[..., start:end]) * \
            torch.clamp(torch.abs(coeffs[..., start:end]) - threshold, min=1e-12)
            
def calculate_max_domain(wavelet_name):
    '''
    Calculates the maximum of the domain of a compactly supported wavelet
    
    Args:
    -----
        wavelet_name: str
            the name of the wavelet family. Must be either cspline m for a cardinal spline of order m
            or a wavelet in pywt.wavelist(kind='discrete')
            
    Returns:
    --------
        int with the maximum of the boundede domain (the minimum is always zero)
    
    '''
    if "cspline" in wavelet_name:
        m = int(wavelet_name.replace("cspline", ""))
        return m
    else:
        return int(_get_wavelet_grids(wavelet_name, 1)[0][-1])
    
def calculate_ecdf(ref_data, ecdf_interp="piecewise"):
    '''
    Calculates the empirical cumulative distribution function (ECDF) of the ref_data
    
    Args:
    -----
        ref_data: torch.tensor
            data used to calculate the ECDF
        ecdf_interp: str
            whether the ECDF is piecewise constant ('piecewise') or linearly interpolated ('linear')
            
    Returns:
    --------
        closure with the estimated ECDF
    
    '''
    unique_vals, counts = torch.unique(ref_data.detach(), sorted=True, return_counts=True)
    probs = torch.cumsum(counts, dim=0).float() / ref_data.shape[0]
    
    vals, pts = None, None

    if ecdf_interp == "linear":
        #a margin before the min and after the max to still be linear between them
        #so every point in the data range interpolates smoothly
        margin = (unique_vals[-1] - unique_vals[0]) * 1e-4 if unique_vals.numel() > 1 else 1e-4
        vals = torch.cat([unique_vals[:1] - margin, unique_vals, unique_vals[-1:] + margin])
        
        device = probs.device
        zero_one = torch.tensor([0.0, 1.0], device=device)
        pts = torch.cat([zero_one[:1], probs, zero_one[1:]])

    if ecdf_interp == "piecewise": #ecdf is piecewise constant
        n_probs = len(probs)
        def ecdf_map(z):
            z_flat = z.reshape(-1).contiguous()
            idx = torch.searchsorted(unique_vals, z_flat, right=False)
            idx = torch.clamp(idx - 1, 0, n_probs - 1)
            out = torch.where(z_flat < unique_vals[0],
                              torch.zeros_like(z_flat),
                              probs[idx])
            return out.view(z.shape)

    elif ecdf_interp == "linear":
        n_vals = len(vals)
        def ecdf_map(z):
            z_flat = z.reshape(-1).contiguous()
            z_clamped = torch.clamp(z_flat, vals[0], vals[-1])
            idx = torch.searchsorted(vals, z_clamped, right=True)
            idx = torch.clamp(idx, 1, n_vals - 1)
            v_l, v_r = vals[idx - 1], vals[idx]
            p_l, p_r = pts[idx - 1], pts[idx]
            slope = (p_r - p_l) / (v_r - v_l + 1e-9)
            out = p_l + (z_clamped - v_l) * slope
            return torch.clamp(out, 0.0, 1.0).view(z.shape)

    else:
        raise ValueError(f"ecdf_interp must be 'piecewise' or 'linear', got '{ecdf_interp}'")

    return ecdf_map, unique_vals, probs, vals, pts

def rebuild_ecdf_map(unique_vals, probs, ecdf_interp, vals=None, pts=None):
    '''
    Rebuild the ecdf_map closure from the saved summary tensors
    This function is important for loading the fitted models
    
    Args:
    -----
        unique_vals: torch.tensor
            unique values in the data (only piecewise)
        probs: torch.tensor
            value of the ecdf in each value (only piecewise)
        ecdf_interp: str
            whether the ECDF is piecewise constant ('piecewise') or linearly interpolated ('linear')
        vals: torch.tensor
            all the values in the original data (only linear)
        pts: torch.tensor 
            value of the ecdf in each value (only linear)
            
    Returns:
    --------
        closure with the estimated ECDF
    '''
    if ecdf_interp == "piecewise":
        def ecdf_map(z):
            orig_shape = z.shape
            z_flat = z.flatten().contiguous()
            idx = torch.searchsorted(unique_vals, z_flat, right=False)
            idx = torch.clamp(idx - 1, 0, len(probs) - 1)
            out = torch.where(z_flat < unique_vals[0],
                              torch.zeros_like(z_flat),
                              probs[idx])
            return out.view(orig_shape)
        return ecdf_map

    elif ecdf_interp == "linear":
        def ecdf_map(z):
            orig_shape = z.shape
            z_flat = z.flatten().contiguous()
            z_clamped = torch.clamp(z_flat, vals[0], vals[-1])
            idx = torch.searchsorted(vals, z_clamped, right=True)
            idx = torch.clamp(idx, 1, len(vals) - 1)
            v_l, v_r = vals[idx - 1], vals[idx]
            p_l, p_r = pts[idx - 1], pts[idx]
            slope = (p_r - p_l) / (v_r - v_l + 1e-9)
            out = p_l + (z_clamped - v_l) * slope
            return torch.clamp(out, 0.0, 1.0).view(orig_shape)
        return ecdf_map

    else:
        raise ValueError(f"Unsupported ecdf_interp: {ecdf_interp}")
      
def create_design_tensor(x_eval, num_coeffs, wavelet_name='db4', wavelet_level=10,
    update_grid = False, J0=0, grid_norm=None, device='cpu'):
    '''
    Calculates the design tensor for wavelets (generaliztion of design matrix)

    Args:
    -----
        x_eval: torch.tensor
            points with the sample points in which the functions will be evaluated
        num_coeffs: int
            number of coefficients in the model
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
        J0: int
            approximation level in the wavelet decomposition
        grid_norm: torch.tensor
            the normalization needed for both psi_{j,k} and phi_{j,k} from the wavelet theory
        device: str
            torch.device
    Returns:
    --------
        torch.tensor with the wavelet design tensor with dimension (batch, in_dim, num_coeffs)

    '''
    #get the interpolation closures of phi and psi
    phi_interp, psi_interp = wavelet_interp(wavelet_name, wavelet_level, device)
    device = torch.device(device) if isinstance(device, str) else device
    
    if update_grid:
        x_eval = x_eval.to(device) #moves to device
        if x_eval.dim() != 4:
            raise ValueError(f"When update_grid=True, x_eval should have 4 dimensions, got {x_eval.dim()}")
        
        batch, in_dim, out_dim, num = x_eval.shape
        
        if num != num_coeffs:
            raise ValueError(f"x_eval last dimension ({num}) must equal num_coeffs ({num_coeffs})")
        
        design_tensor = psi_interp(x_eval) #only has details
        return design_tensor
    
    else: #warped wavelets
        #x_eval: (batch, in_dim, out_dim, num_coeffs)
        #each [..., i] is already (2^j * x - k) for basis i
        if wavelet_name == "haar":
            N = 1
        else: 
            N = int(wavelet_name[2:])
        if N == 1:
            n_side = 0 
        else :
            n_side = N
    
        if x_eval.dim() != 4:
            raise ValueError(f"Expected 4D x_eval, got {x_eval.dim()}D")
        batch, in_dim, out_dim, num = x_eval.shape
        if num != num_coeffs:
            raise ValueError(f"x_eval last dim ({num}) != num_coeffs ({num_coeffs})")
        x_eval = x_eval.to(device)
    
        J = int(math.log2(num_coeffs)) - 1
        if 2 ** (J + 1) != num_coeffs:
            raise ValueError(f"num_coeffs ({num_coeffs}) must be a power of 2 (2^(J+1)).")
    
        if 2 ** J0 < 2 * n_side:
            raise ValueError(
                f"J0 too small for N={N}: need 2^J0 >= {2 * {n_side}} so left/right CDV boundary functionsdon't overlap."
            )
    
        (phi_interior_interp, psi_interior_interp,
         phi_left_interp, psi_left_interp,
         phi_right_interp, psi_right_interp) = cdv_wavelet_interp(wavelet_name, wavelet_level, device)
    
        num_scaling = 2 ** J0
        design_tensor = torch.empty(batch, in_dim, out_dim, num_coeffs, device=device)
    
        def _fill_level_block(x_block, out_block, level, interior_interp, left_interp, right_interp):
            size = 2 ** level
            n_interior = size - 2 * n_side
    
            for k in range(n_side):
                out_block[..., k] = left_interp(k, x_block[..., k])
    
            if n_interior > 0:
                out_block[..., n_side:n_side + n_interior] = interior_interp(x_block[..., n_side:n_side + n_interior])
    
            for k in range(n_side):
                out_block[..., n_side + n_interior + k] = right_interp(k, x_block[..., n_side + n_interior + k])
    
        _fill_level_block(
            x_eval[..., :num_scaling], design_tensor[..., :num_scaling], J0,
            phi_interior_interp, phi_left_interp, phi_right_interp
        )
    
        offset = num_scaling
        for j in range(J0, J + 1):
            size = 2 ** j
            _fill_level_block(
                x_eval[..., offset:offset + size], design_tensor[..., offset:offset + size], j,
                psi_interior_interp, psi_left_interp, psi_right_interp
            )
            offset += size
    
        if grid_norm is not None:
            design_tensor = design_tensor * grid_norm.unsqueeze(0).to(design_tensor.device)
    
        return design_tensor

def wavelet_curve2coef(x_input, y_eval, layer,  wavelet_name='db4', wavelet_level=10, update_grid=True, J0=0, grid_norm=None, device='cpu'):
    '''
    Computes wavelet coefficients from the observed values using warped_wavelet basis.

    Args:
    --------
        x_input: torch.tensor of dimension (batch, in_dim) 
            original sampled points
        y_eval: torch.tensor of dimension (batch, in_dim, out_dim)
            observed values
        layer: KANLayer 
            provides all buffers/metadata
        wavelet_level: int
            related to the number of points in which the wavelets are sampled. 2**wavelet_level points are 
            max(2**wavelet_level, 1024) points are used for csplines and 2**wavelet_level are used for each 
            unitary interval for the others.

    Returns:
    --------
        coef: torch.tensor of dimension (in_dim, out_dim, num) with estimated wavelet coefficients
    '''
    if update_grid:
        #getting some parameters
        device = x_input.device
        batch, in_dim = x_input.shape
        out_dim = y_eval.shape[2]
        num = layer.num
        wavelet_name = layer.wavelet_name
        J0 = layer.J0
    
        #applying ECDF warping so x domain becomes [0,1]
        x = layer.apply_ecdf(x_input)
    
        #warp to basis functions phi_{j,k} and psi_{j,k}
        trans = layer.grid_translation[:, 0, :].unsqueeze(0)
        scale = layer.grid_scale[:, 0, :].unsqueeze(0)
        x_w = (x.unsqueeze(-1) - trans) / scale
    
        #build design tensor (batch, in_dim, num)
        phi_interp, psi_interp = wavelet_interp(wavelet_name, wavelet_level, device)
        num_scaling = 2 ** J0
        design_tensor = torch.empty(x_w.shape[0], in_dim, num, device=device)
        design_tensor[..., :num_scaling] = phi_interp(x_w[..., :num_scaling])
        design_tensor[..., num_scaling:] = psi_interp(x_w[..., num_scaling:])
    
        if layer.grid_norm is not None:
            norm = layer.grid_norm[:, 0, :].unsqueeze(0)
            design_tensor = design_tensor * norm
    
        coef = torch.zeros(in_dim, out_dim, num, device=device)
        lam = 1e-10
        AtA = torch.einsum('bin,bim->inm', design_tensor, design_tensor)
        AtA = AtA + lam * torch.eye(num, device=device).unsqueeze(0) #(1, num, num) broadcast
        AtY = torch.einsum('bin,bio->ino', design_tensor, y_eval)
    
        #torch.linalg.solve supports batched inputs: (in_dim, num, num) x (in_dim, num, out_dim)
        C = torch.linalg.solve(AtA, AtY) #(in_dim, num, out_dim)
        coef = C.permute(0, 2, 1) #(in_dim, out_dim, num)
    
        return coef
    else:
        batch, in_dim, out_dim, num_coeffs = x_eval.shape
        design_tensor = create_design_tensor(x_input, num_coeffs, wavelet_name,
                                             wavelet_level, update_grid,
                                             J0=J0, grid_norm=grid_norm,
                                             device=device)
        assert y_eval.shape == design_tensor.shape[:3]
        A = design_tensor.permute(1, 2, 0, 3)
        b = y_eval.permute(1, 2, 0).unsqueeze(-1)
        solution = torch.linalg.lstsq(A, b, rcond=rcond)
        coef = solution.solution.squeeze(-1)
        return coef
        
def wavelet_coef2eval(x_eval, coef, wavelet_name='db4', wavelet_level=10, update_grid=True, J0=0, grid_norm=None, device='cpu'):
    '''
    Evaluates wavelet reconstruction at points x_eval using wavelet coefficients
    in a vectorized way.
    
    Args:
    --------
        x_eval: torch.tensor of dimension (batch, in_dim, out_dim, num_coeffs) 
            data points for evaluation
        coef: torch.tensor of dimension (in_dim, out_dim, num_coeffs) 
            coefficients of the model (approximations and details)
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
        J0: int
            approximation level in the wavelet decomposition
        grid_norm: torch.tensor
            the normalization needed for both psi_{j,k} and phi_{j,k} from the wavelet theory
        device: str
            torch.device
        
    Returns:
    --------
        y_eval: (batch, in_dim, out_dim) - reconstructed values
    '''
    if update_grid:
        #x_eval shape: (batch, in_dim, out_dim, num_coeffs)
        batch, in_dim, out_dim, _ = x_eval.shape
        _, out_dim2, num_coeffs = coef.shape
        
        if out_dim != out_dim2:
            raise ValueError(f"Output dimension mismatch: x_eval has out_dim={out_dim}, coef has out_dim={out_dim2}")
        design_tensor = create_design_tensor(x_eval, num_coeffs, wavelet_name,
                                                wavelet_level, update_grid, device)
            
        #contract over the coefficient dimension: (batch, in_dim, out_dim, num_coeffs) x (in_dim, out_dim, num_coeffs)
        y_eval = torch.einsum('ijdk,jdk->ijd', design_tensor, coef)
    else:
        batch, in_dim, out_dim, _ = x_eval.shape
        _, out_dim2, num_coeffs = coef.shape

        if out_dim != out_dim2:
            raise ValueError(f"Output dimension mismatch: x_eval has out_dim={out_dim}, coef has out_dim={out_dim2}")
        
        design_tensor = create_design_tensor(x_eval, num_coeffs, wavelet_name,
                                             wavelet_level, update_grid,
                                             J0=J0, grid_norm=grid_norm,
                                             device=device)
        y_eval = torch.einsum('ijdk,jdk->ijd', design_tensor, coef.to(design_tensor.device))
        
    return y_eval
