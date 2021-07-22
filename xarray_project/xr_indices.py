import numpy as np
import xarray as xr
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin


def _check_W_range(X: xr.DataArray, *wavelengths, ordered = False):
    W = X.coords['W']
    Wmin = float(min(W))
    Wmax = float(max(W))
    assert all([Wmin <= w <= Wmax for w in wavelengths])
    if ordered:
        wdiff = np.ediff1d(wavelengths)
        assert (wdiff > 0).all()


class SpectralIndex(BaseEstimator, TransformerMixin):
    pass


class NDI(SpectralIndex):
    def __init__(self, w1: float, w2: float):
        self.w1 = w1
        self.w2 = w2

    def fit(self, X, y = None, **fit_params):
        _check_W_range(X, self.w1, self.w2)
        return self

    def transform(self, X: xr.DataArray):
        R1 = X.sel(W=self.w1, method='nearest')
        R2 = X.sel(W=self.w2, method='nearest')
        out = (R1 - R2) / (R1 + R2)
        # out = out.expand_dims('specindex', axis=1)
        out.name = str(self)
        return out.clip(1e-8)


class PeakHeight(SpectralIndex):

    def __init__(self, w1: float, w2: float):
        self.w1 = w1
        self.w2 = w2

    def fit(self, X, y = None, **fit_params):
        _check_W_range(X, self.w1, self.w2, ordered=True)
        return self

    def transform(self, X):
        peak = X.sel(W=slice(self.w1, self.w2))
        out: xr.DataArray = peak.max('W')
        out.name = str(self)
        return out


class AUC(SpectralIndex):
    """
    Area-under curve
    """

    def __init__(self, w1: float, w2: float):
        self.w1 = w1
        self.w2 = w2

    def fit(self, X: xr.DataArray, y = None, **fit_params):
        _check_W_range(X, self.w1, self.w2, ordered=True)
        return self

    def transform(self, X: xr.DataArray):
        Apeak = X.sel(W=slice(self.w1, self.w2))
        out: xr.DataArray = Apeak.integrate('W')
        out.name = str(self)
        return out


class AUCNB(AUC):

    def transform(self, X: xr.DataArray):
        Apeak = X.sel(W=slice(self.w1, self.w2))
        out = Apeak.integrate('W') / Apeak.max('W')
        out.name = str(self)
        return out


class PeakAbsorb(SpectralIndex):

    def __init__(self, w1: float, w2: float):
        self.w1 = w1
        self.w2 = w2

    def fit(self, X, y = None, **fit_params):
        _check_W_range(X, self.w1, self.w2, ordered=True)
        return self

    def transform(self, X: xr.DataArray):
        peak = X.sel(W=slice(self.w1, self.w2))
        endpoints = peak.isel(W=[0, -1])
        continuum = endpoints.interp_like(peak, method='linear')
        crs = (peak / continuum).clip(1e-8, 1)

        # crs.plot.line(x='W', add_legend=False)
        # import matplotlib.pyplot as plt
        # plt.tight_layout()
        # plt.savefig('CRS.png')
        # plt.close()
        # A = -np.log10(crs)
        # A.plot.line(x='W', add_legend=False)
        # plt.tight_layout()
        # plt.savefig('ABS.png')
        # plt.close('all')

        out = -np.log10(crs).integrate('W')
        out.name = str(self)
        return out

class MPBI(SpectralIndex):

    def __init__(self, wcen:float, w1: float, w2: float):
        self.wcen = wcen
        self.w1 = w1
        self.w2 = w2

    def fit(self, X, y = None, **fit_params):
        _check_W_range(X, self.w1, self.wcen, self.w2, ordered=True)
        return self

    def transform(self, X: xr.DataArray):
        peak = X.sel(W=slice(self.w1, self.w2))
        endpoints = peak.isel(W=[0, -1])
        continuum = endpoints.interp_like(peak, method='linear')
        crs = (peak / continuum).clip(1e-8, 1)
        absorb = -np.log10(crs)
        out = absorb.sel(W=self.wcen, method='nearest')
        out.name = str(self)
        return out


class Derivative(SpectralIndex):

    def __init__(self, w: float, derivative: int,
                 polyorder = None, window = 10):
        self.w = w
        self.derivative = derivative
        self.polyorder = polyorder
        self.window = window

    def fit(self, X, y = None, **fit_params):
        _check_W_range(X, self.w)
        if self.polyorder is None:
            self.polyorder = self.derivative + 1
        assert self.polyorder > self.derivative

        if self.window % 2 == 0:
            self.window += 1

        return self

    def transform(self, X: xr.DataArray):
        """
        Take 3*window sections on either side of w
        Find the smooothed derivative
        """
        Xsel = X.sel(
            W=slice(self.w - 3 * self.window, self.w + 3 * self.window))
        axis = X.get_axis_num('W')
        out = xr.apply_ufunc(savgol_filter,
                             Xsel,
                             # input_core_dims=[['W']],
                             kwargs=dict(
                                 window_length=self.window,
                                 polyorder=self.polyorder,
                                 deriv=self.derivative,
                                 axis=axis
                                 )
                             ).sel(W=self.w, method='nearest')
        out.name = str(self)
        return out
