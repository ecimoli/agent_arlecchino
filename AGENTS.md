# AGENTS.md - HSS (Harlequin Spectral Slapstick)

AI assistant guide for the HSS spectroscopy/imaging spectroscopy processing framework.

## Project Overview

**HSS** is a Python framework for end-to-end processing of multi/hyperspectral data:
- **Calibration** (`/calib`): Radiometric calibration for point sensors & imaging spectrometers
- **Data Import** (`/data_imp`): Multi-format ingestion (ENVI, HDF5, TriOS, Ocean Insight, SED, navigation data)
- **Core Processing** (`/modules`): Spectral functions, xarray-based filtering, visualization, utilities
- **Analysis Pipelines** (`/specidx`, `/regression`, `/diversity`, `/unsupervised`): Spectral indices, regression models, diversity metrics
- **Project Scripts** (`/project_scripts`): Application-specific workflows (UHI studies, satellite data, unmixing)

## Critical Architecture Patterns

### 1. Data Structure Conventions

**Three data representation paradigms** (NOT interchangeable—choose carefully):
- **3D NumPy arrays** (height, width, bands): Used in calibration and legacy scripts
  - Shape: `(spatial_y, spatial_x, num_bands)`
  - Access band via index: `array[:, :, band_idx]`
- **xarray DataArray**: Primary modern format with dimension labels & coordinates
  - Dimensions typically: `(spatial_x, spatial_y, wavelength)` or `(latitude, longitude, band)`
  - Enable lazy evaluation with `.chunk()` for Dask
  - Preserve metadata: `encoding`, `attrs`, CRS via `rioxarray`
- **Pandas DataFrames**: For tabular data (wavelengths as index, integration times as columns)
  - Example: Calibration coefficients where rows=wavelengths, cols=integration_times

**Wavelength handling**: Always kept as coordinate/index—use `.sel(wavelength=550, method='nearest')` instead of manual indexing.

### 2. Module Import Pattern

All project scripts use **relative imports from project root** (parent of `/modules`, `/calib`, etc.):
```python
from modules.spec_func import rad_irrad_ratio
from data_imp.numpy_imp import load_data
from specidx.multispec_idx_wrap import f_NDVI
from regression.regress_func import apply_linear_reg
from diversity.data_manager import prepare_datasets
```

**Critical**: The project root must be in `sys.path` before these imports work. Scripts like `UHI_processing.py` often run from their own directory—ensure parent directory is accessible.

### 3. Spectral Index Pattern

All spectral indices follow a wrapper/decorator model (see `specidx/multispec_idx_wrap.py`):
- **Function signature**: `f_INDEXNAME(spectral_array, w1, w2, w3, ...)`
- **Input**: xarray DataArray with `wavelength` dimension
- **Processing**: Use `.sel(wavelength=wavelength_value, method='nearest')` to extract bands
- **Formula**: Simple vectorized operations return scaled values
- Example: `NDVI = (NIR - RED) / (NIR + RED)` where NIR/RED are extracted via `.sel()`

**Important**: All index functions work element-wise on xarray—broadcasting handles multi-dimensional inputs automatically.

### 4. Dask Distributed Computing Integration

Framework uses **Dask for large-scale processing**:
- Client initialization: `from dask.distributed import Client, progress; client = Client()`
- xarray operations automatically parallelize when chunked
- CRS/encoding preservation required after compute: 
  ```python
  result.rio.write_crs(input_array.rio.crs, inplace=True)
  result.rio.update_encoding(input_array.encoding, inplace=True)
  ```

**Worker directory**: `dask-worker-space/` is auto-generated—do not commit to git.

### 5. Calibration Pipeline Architecture

Two-stage radiometric calibration workflow (see `calib/README_rad_calib_code_Terraluma.txt`):

**Stage 1 - Spectral Convolution** (`convolve_labsphere.py`):
- Resamples reference integrating sphere radiance to sensor wavelengths/FWHM
- Uses `calibration_functions.py`: gaussian kernels, error functions, band-to-band resampling
- **Key input**: Sensor metadata (wavelengths, FWHM) + reference spectrum CSV

**Stage 2 - Calibration Coefficients** (`rad_calib_point_sensors.py`):
- Converts raw sensor counts → radiance using dark current & sphere radiance
- Produces per-integration-time coefficients + averaged final coefficients
- **Key inputs**: Pandas DataFrames (rows=wavelengths, cols=integration_times)
  - Convolved sphere radiance
  - Dark reference measurements  
  - Raw sensor sphere measurements

### 6. Filtering & Signal Processing on xarray

Module `filters_xr.py` provides **1-D frequency filtering** for xarray objects:
- Functions: `frequency_filter()`, `bandpass_filter()`, etc.
- Key parameter: `dim` (required for multi-dimensional arrays) specifies which dimension to filter
- **Warning class**: `FilteringNaNWarning` always fires to identify problem signals
- Use `get_sampling_step()` from `utilities_xr.py` to validate evenly-spaced dimensions

### 7. Data Import Contracts

Each importer in `data_imp/` handles a specific format—**returns standardized outputs**:
- **`numpy_imp.load_data()`**: Returns `(array, (geotransform, gdal_dataset))` for GDAL-compatible files
- **`xarray_imp`**: Returns xarray DataArray with coordinate metadata
- **`ocean_insight_data_imp.py`**: Converts Ocean Insight binary to CSV with wavelengths as index
- **`TriOS_data_imp.py`, `sed_data_imp.py`**: Domain-specific format converters

**UHI workflow uses HDF5**: Expects structure: `['processed']['radiance']['dataCube']` for hyperspectral cubes.

## Developer Workflows

### Setting Up for Development

```powershell
# Clone and navigate
git clone <repo>
cd HSS

# Create Python environment (no requirements.txt provided—pin versions manually)
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install numpy pandas xarray rasterio rioxarray dask distributed scipy scikit-learn spectral pysptools matplotlib seaborn h5py geopandas gdal
```

### Running a Typical Processing Pipeline

1. **Import data**: Use appropriate importer from `data_imp/` (returns xarray or NumPy)
2. **Calibrate** (if raw): Apply calibration coefficients via `modules.spec_func.rad_irrad_ratio()`
3. **Apply spectral indices**: Call index functions from `specidx.multispec_idx_wrap` 
4. **Filter signals** (if needed): Use `modules.filters_xr.frequency_filter()` with dimension specified
5. **Analyze**: Regression (`regression.regress_func.apply_linear_reg()`) or diversity metrics (`diversity.div_algorithms`)
6. **Visualize**: Use `modules.visual` functions for image composites and histograms

### Key Files to Inspect First

When modifying a system:
- **New spectral indices?** → Check `specidx/multispec_idx_wrap.py` for pattern
- **Calibration issues?** → Inspect `calib/calibration_functions.py` for math (Gaussian convolution, error functions)
- **Data format problems?** → Review the relevant importer in `data_imp/` + data contracts
- **Processing chains?** → Study `UHI_ecotone/bio_optical_apply_ECOTONE.py` for pipeline example
- **Visualization?** → Reference `modules/visual.py` for spectral/spatial plotting patterns

## Integration Points & Dependencies

### External Libraries (Key)

- **xarray/rioxarray**: Multi-dimensional labeled arrays (primary data structure)
- **Dask**: Distributed computing backend
- **rasterio**: GIS raster I/O
- **gdal/osgeo**: Geospatial data access
- **spectral** (py3.8+): Hyperspectral visualization
- **pysptools**: Spectral unmixing utilities
- **h5py**: HDF5 file access
- **scikit-learn**: ML algorithms (PCA, KMeans, regression)
- **scipy.signal**: Filtering (Savitzky-Golay, IIR/FIR design)

### Cross-Component Communication

- **Modules → Data Importers**: Importer returns data; modules apply processing
- **Project Scripts → All subsystems**: Scripts orchestrate full workflows (see `UHI_processing.py`)
- **Calibration → Spectral Functions**: Calibration produces coefficients; `spec_func` applies them
- **Indices → Regression**: Calculated indices fed into regression models for predictive tasks

## Project-Specific Conventions

1. **Cell magic in scripts**: Many files use `# %% ##########` to denote Jupyter-style sections—preserved for IDE cell execution
2. **Hard-coded paths**: Legacy scripts contain absolute Windows paths (e.g., `C:\Users\ecimoli\...`)—update when running elsewhere
3. **Memory management**: Large HDF5 files loaded with explicit slicing (see `UHI_processing.py` line 57) to avoid OOM; typical limit ~10GB per directory
4. **Numpy reshaping**: 3D→2D conversions frequent: `array.reshape(-1, num_bands)` for spectral analytics
5. **Wavelength selection**: Always use `.sel()` for xarray, manual indexing for NumPy—never assume band order

## Common Pitfalls

- **Dimension mismatches**: xarray requires dimension names to match across operations
- **CRS loss**: `rioxarray` operations may drop CRS—explicitly preserve via `.rio.write_crs()`
- **Dask lazy evaluation**: `.compute()` required to materialize results before I/O
- **Mixing paradigms**: Don't pass NumPy arrays where xarray expected (or vice versa) without explicit conversion
- **Path issues**: Project scripts expect HSS root in sys.path—may fail if run from wrong directory

