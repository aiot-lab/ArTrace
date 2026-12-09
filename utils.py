import torch

def normalize(v):
    """
    Normalizes ``v`` to unit norm

    Input
    ------
    v : [...,3], torch.float
        Vector

    Output
    -------
    : [...,3], torch.float
        Normalized vector

    : [...], torch.float
        Norm of the unnormalized vector
    """
    norm = torch.norm(v, dim=-1, keepdim=True)
    n_v = torch.where(norm == 0, torch.zeros_like(v), v / norm)
    norm = norm.squeeze(-1)
    return n_v, norm

def theta_phi_from_unit_vec(v):
    r"""
    Computes zenith and azimuth angles (:math:`\theta,\varphi`)
    from unit-norm vectors as described in :eq:`theta_phi`

    Input
    ------
    v : [...,3], torch.float
        Tensor with unit-norm vectors in the last dimension

    Output
    -------
    theta : [...], torch.float
        Zenith angles :math:`\theta`

    phi : [...], torch.float
        Azimuth angles :math:`\varphi`
    """
    
    x = v[..., 0]
    y = v[..., 1]
    z = v[..., 2]

    # If v = z, then x = 0 and y = 0. In this case, atan2 is not differentiable,
    # leading to NaN when computing the gradients.
    # The following lines force x to one in this case.
    zero = torch.zeros_like(x)
    is_unit_z = (x == 0) & (y == 0)
    is_unit_z = is_unit_z.to(x.dtype)
    x = x + is_unit_z

    theta = torch.acos(torch.clamp(z, -1.0, 1.0))
    phi = torch.atan2(y, x)
    return theta, phi

def interp1d(x, y, kind="linear", bounds_error=False, fill_value="extrapolate"):
    """
    1D linear interpolation using torch tensors.

    Parameters
    ----------
    x : torch.Tensor
        1D tensor of x-coordinates of the data points, must be increasing.
    y : torch.Tensor
        1D tensor of y-coordinates of the data points.
    kind : str, optional
        Only 'linear' is supported.
    bounds_error : bool, optional
        If True, raise an error when interpolating outside the range.
        If False, use fill_value for out-of-bounds.
    fill_value : float or str, optional
        Value to use for out-of-bounds. If 'extrapolate', extrapolate linearly.

    Returns
    -------
    interp_func : Callable
        A function that takes a tensor of new x values and returns interpolated y values.
    """
    if kind != "linear":
        raise NotImplementedError("Only linear interpolation is supported.")

    x = x.detach()
    y = y.detach()
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1D tensors.")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same length.")
    if not torch.all(x[1:] >= x[:-1]):
        raise ValueError("x must be sorted in ascending order.")

    def interp_func(x_new):
        # x_new: tensor of points to interpolate at
        x_new = x_new.to(x.dtype)
        # Find indices in x for each x_new
        idxs = torch.searchsorted(x, x_new, right=True)
        # Clamp indices for edge cases
        idxs0 = torch.clamp(idxs - 1, 0, x.shape[0] - 2)
        idxs1 = torch.clamp(idxs, 1, x.shape[0] - 1)

        x0 = x[idxs0]
        x1 = x[idxs1]
        y0 = y[idxs0]
        y1 = y[idxs1]

        denom = x1 - x0
        denom = torch.where(denom == 0, torch.ones_like(denom), denom)  # avoid division by zero

        slope = (y1 - y0) / denom
        y_interp = y0 + slope * (x_new - x0)

        # Handle out-of-bounds
        below = x_new < x[0]
        above = x_new > x[-1]

        if bounds_error:
            if torch.any(below) or torch.any(above):
                raise ValueError("A value in x_new is outside the interpolation range.")
        else:
            if fill_value == "extrapolate":
                # Already extrapolated by linear formula
                pass
            else:
                y_interp = torch.where(below, torch.tensor(fill_value, dtype=y.dtype, device=y.device), y_interp)
                y_interp = torch.where(above, torch.tensor(fill_value, dtype=y.dtype, device=y.device), y_interp)

        return y_interp

    return interp_func