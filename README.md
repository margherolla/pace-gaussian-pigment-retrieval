# PACE Gaussian-based phytoplankton pigment retrieval

A Python framework for retrieving phytoplankton Gaussian absorption amplitudes ($a_{\mathrm{GAUS}}$), total chlorophyll-a (TChla) and 13 diagnostic phytoplankton pigments from hyperspectral remote-sensing reflectance ($R_{rs}$) acquired by the Ocean Color Instrument (OCI) aboard NASA's PACE satellite.

The framework combines pre-trained Random Forest (RF) models, developed using paired in-line So-Rad reflectance and AC-S-derived phytoplankton absorption observations collected during the Tara Europa expedition, with previously developed Gaussian-based multiple linear regression (MLR) models.

The only required observational input is **original PACE OCI $R_{rs}$**. No empirical PACE-to-So-Rad radiometric adjustment, in situ absorption measurements, external chlorophyll-a product or model retraining is required.

## 1. Retrieval framework

```mermaid
flowchart TD
    A[Original PACE OCI Rrs: 400–588 nm] --> B[Spectral preprocessing]
    B --> C[Four pre-trained Random Forest models]
    C --> D[Gaussian amplitudes: 434, 496, 524, 676 nm]
    D --> E[TChla from G676]
    D --> F[MLR predictors]
    E --> G[But and Hex coefficient selection]
    F --> H[Pigment MLR models]
    G --> H
    H --> I[13 diagnostic pigment concentrations]
```

### Random Forest retrieval of Gaussian amplitudes

Four RF models estimate the amplitudes of diagnostically relevant Gaussian components of the phytoplankton absorption spectrum, centred at 434, 496, 524 and 676 nm. Each model uses 152 predictors derived from 76 PACE reflectance bands between 400 and 588 nm:

- Wavelength-wise standardized reflectance, using the means and standard deviations of the original So-Rad training dataset.
- First spectral derivative of the original reflectance after Savitzky–Golay smoothing (window length: 9 bands; polynomial order: 2), calculated with respect to the stored wavelength grid.

The wavelength grid, training standardization parameters and trained RF estimators are stored in the model packages. Standardization is not fitted again on the input PACE spectra. The retrieved Gaussian amplitudes are expressed in m⁻¹.

### Retrieval of TChla and diagnostic pigments

Let $G_{434}$, $G_{496}$, $G_{524}$ and $G_{676}$ denote the four retrieved Gaussian amplitudes. Total chlorophyll-a is estimated using the established log-linear relationship:

$$\log_{10}(\mathrm{TChla})=\alpha_0+\alpha_1\log_{10}(G_{676})$$

The MLR models combine the logarithm of the sum of the four Gaussian amplitudes with three relative Gaussian amplitudes:

$$S=G_{434}+G_{496}+G_{524}+G_{676},\qquad f_i=G_i/S$$

$$\log_{10}(P)=\beta_0+\beta_S\log_{10}(S)+\beta_{434}f_{434}+\beta_{496}f_{496}+\beta_{524}f_{524}$$

where $P$ is the pigment concentration (mg m⁻³). The fractions are not log-transformed. The full-precision coefficients are read from the CSV files in `coefficients/`.

For 19′-butanoyloxyfucoxanthin (But) and 19′-hexanoyloxyfucoxanthin (Hex), the operational coefficient selection is based on retrieved TChla:

| Retrieved TChla (mg m⁻³) | But | Hex | Other 11 diagnostic pigments |
| --- | --- | --- | --- |
| ≤ 0.387509 | LOW | LOW | GLOBAL |
| > 0.387509 | GLOBAL | GLOBAL | GLOBAL |

The MLR methodology was originally developed for Gaussian amplitudes obtained by decomposing phytoplankton absorption spectra. It is documented in the companion repository [aph-gaussian-pigment-retrieval](https://github.com/margherolla/aph-gaussian-pigment-retrieval). The relevant coefficient tables are included here to make the PACE-based implementation independent of that repository. No Gaussian decomposition of measured absorption spectra is performed by this script.

## 2. Repository structure

```text
pace-gaussian-pigment-retrieval/
├── README.md
├── requirements.txt
├── retrieve_pigments.py
├── download_models.py
├── models/                         # Download separately; not tracked by Git
├── coefficients/
│   ├── FINAL_MLR_coefficients.csv
│   └── FINAL_TChla_agaus676_model.csv
└── examples/
    ├── example_PACE_Rrs.csv
    ├── retrieved_agaus.csv
    ├── retrieved_pigments.csv
    └── figures/
        ├── input_rrs_spectra.png
        ├── retrieved_agaus.png
        └── retrieved_pigments.png
```

## 3. Installation

Download or clone this repository and open a terminal in its root directory. Python 3.10 (tested locally with Python 3.10.16) is recommended.

For example, using Conda:

```bash
conda create -n pace_pigments python=3.10.16
conda activate pace_pigments
python -m pip install -r requirements.txt
```

The required packages are NumPy, pandas, SciPy, scikit-learn, joblib and Matplotlib. Use the versions specified in `requirements.txt` to maintain compatibility with the serialized RF models.

### Pre-trained Random Forest models

The four pre-trained Random Forest models are distributed through Zenodo: [10.5281/zenodo.24898555](https://doi.org/10.5281/zenodo.24898555). The download will become available when the Zenodo record is published.

To automatically download and extract the models, run the following command from the repository root:

```bash
python download_models.py
```

Alternatively, download `PACE_RF_models_v1.0.zip` from Zenodo and extract its contents manually.

For either installation method, the `models/` directory should contain the following four files, retaining their original filenames:

```text
agaus_434_newpeaks_400_to_588nm_wl_std__DERIV_raw_d1_FINAL_RF.joblib
agaus_496_newpeaks_400_to_588nm_wl_std__DERIV_raw_d1_FINAL_RF.joblib
agaus_524_newpeaks_400_to_588nm_wl_std__DERIV_raw_d1_FINAL_RF.joblib
agaus_676_newpeaks_400_to_588nm_wl_std__DERIV_raw_d1_FINAL_RF.joblib
```

The model files are distributed separately because of their size. Only load trusted model packages from the official archive; joblib files can execute code when loaded.

## 4. Input data

The script accepts a CSV file containing one PACE reflectance spectrum per row, with reflectance in sr⁻¹. Use the original, unadjusted PACE OCI reflectance and the following column naming convention:

```text
sample_id,Rrs_400,Rrs_403,Rrs_405,Rrs_408,...,Rrs_588
```

`sample_id` is optional; identifiers are generated automatically if no recognized identifier column is present. The ellipsis above is illustrative: all 76 reflectance columns are required. The script selects the bands in the order stored in the RF packages. The recommended column names correspond to the integer wavelength labels used during model development.

<details>
<summary>Required wavelength grid (nm)</summary>

```text
400, 403, 405, 408, 410, 413, 415, 418, 420, 422, 425, 427, 430, 432,
435, 437, 440, 442, 445, 447, 450, 452, 455, 457, 460, 462, 465, 467,
470, 472, 475, 477, 480, 482, 485, 487, 490, 492, 495, 497, 500, 502,
505, 507, 510, 512, 515, 517, 520, 522, 525, 527, 530, 532, 535, 537,
540, 542, 545, 547, 550, 553, 555, 558, 560, 563, 565, 568, 570, 573,
575, 578, 580, 583, 586, 588
```

</details>

See [`examples/example_PACE_Rrs.csv`](examples/example_PACE_Rrs.csv) for a complete input file. PACE NetCDF products must be quality-screened and converted to the required CSV format before use. The script does not perform spectral interpolation or satellite quality-flag screening. Avoid mixing adjusted and original reflectance columns in the same input file.

## 5. Quick start

After installing the dependencies, run the following commands from the repository root:

```bash
python download_models.py
python retrieve_pigments.py examples/example_PACE_Rrs.csv
```

For your own data:

```bash
python retrieve_pigments.py my_PACE_Rrs.csv --output-dir my_results
```

By default, the script reads models from `models/` and coefficients from `coefficients/`, and saves results in `outputs/`. Alternative directories can be supplied using `--models-dir`, `--coefficients-dir` and `--output-dir`. Existing output files with the same names are overwritten; choose a different output directory to preserve previous runs.

## 6. Retrieved products

The script generates two CSV files and three PNG figures.

| File | Contents |
| --- | --- |
| `retrieved_agaus.csv` | Four Gaussian amplitudes (m⁻¹), sample identifiers and spectrum completeness flag |
| `retrieved_pigments.csv` | TChla and 13 diagnostic pigments (mg m⁻³), MLR predictors, But/Hex coefficient labels and retrieval validity flag |
| `input_rrs_spectra.png` | Input reflectance spectra |
| `retrieved_agaus.png` | Distribution of Gaussian amplitudes by wavelength |
| `retrieved_pigments.png` | Median pigment concentrations and interquartile ranges |

The diagnostic pigments are:

| Abbreviation | Pigment |
| --- | --- |
| Chlc3 | Chlorophyll c3 |
| Chlc2 | Chlorophyll c2 |
| Peri | Peridinin |
| But | 19′-Butanoyloxyfucoxanthin |
| Fuco | Fucoxanthin |
| Hex | 19′-Hexanoyloxyfucoxanthin |
| Pras | Prasinoxanthin |
| Neo | Neoxanthin |
| Viola | Violaxanthin |
| Lut | Lutein |
| Allo | Alloxanthin |
| Zea | Zeaxanthin |
| TChlb | Total chlorophyll-b |

## 7. Example application

The example contains 20 original PACE OCI spectra selected from the Tara Europa matchup dataset, with finite, non-negative reflectance across the required wavelength range.

### Input PACE reflectance spectra

![Input PACE reflectance spectra](examples/figures/input_rrs_spectra.png)

### Retrieved Gaussian amplitudes

![Distribution of retrieved Gaussian amplitudes](examples/figures/retrieved_agaus.png)

Boxes indicate the 25th–75th percentile range, horizontal lines the median, white diamonds the arithmetic mean, and whiskers the most extreme observations within 1.5 times the interquartile range beyond the box limits. Individual markers outside the whiskers indicate outliers.

### Retrieved TChla and diagnostic pigment concentrations

![Retrieved pigment concentrations](examples/figures/retrieved_pigments.png)

Bars represent median concentrations and error bars the 25th–75th percentile range. Concentrations are calculated in linear units and displayed on a logarithmic axis with tick labels in physical units (mg m⁻³).

The corresponding example output tables are included in `examples/`. Numerical reproducibility was checked against the original research implementation for these 20 spectra: all 80 Gaussian amplitudes and 280 pigment/TChla predictions agreed within floating-point numerical precision. Both But and Hex coefficient regimes were represented. This is a software reproducibility check, not an additional independent scientific validation.

## 8. Applicability and limitations

- The RF models were calibrated on paired in-line optical observations from the Tara Europa expedition. Application to other regions or optical conditions should consider the representativeness of the calibration and validation datasets.
- Use quality-screened PACE OCI spectra. Negative reflectance values should be screened before running the retrieval. The current implementation does not automatically reject negative finite reflectance values.
- Missing or non-finite required reflectance values prevent RF prediction for the affected row. The `valid_spectrum` flag indicates numerical completeness, not satellite product quality.
- The MLR retrieval requires four finite, strictly positive Gaussian amplitudes. TChla can be calculated separately when the 676 nm Gaussian amplitude is finite and positive. The `valid_retrieval` flag indicates mathematical suitability for the MLR model, not retrieval accuracy.
- The current implementation does not provide pixel-level uncertainty estimates or automatic extrapolation screening. RF and MLR outputs are estimates and should be interpreted in light of the validation results reported in the associated research. Global application does not by itself establish global validation.

## 9. References and related resources

If you use this framework, please cite both the PACE-based retrieval methodology and the original Gaussian-based pigment retrieval methodology.

- PACE-based RF and pigment retrieval publication: under review.
- Gaussian-based pigment retrieval publication: under review.
- Companion code repository: [aph-gaussian-pigment-retrieval](https://github.com/margherolla/aph-gaussian-pigment-retrieval).

- Pre-trained Random Forest model archive: [Zenodo – 10.5281/zenodo.24898555](https://doi.org/10.5281/zenodo.24898555).

## 10. Author and license

Margherita Costanzo

Contact information and license will be specified before the public release. The availability of this draft repository does not yet establish redistribution permissions for its code, models or example data.
