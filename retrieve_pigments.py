#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Standalone retrieval of Gaussian amplitudes and pigments from original PACE Rrs.

This script:
1. loads the four trained RF model packages stored in ./models
2. reads an input CSV containing PACE reflectance spectra
3. reproduces the RF preprocessing used in the saved model packages
4. predicts a_gaus(434, 496, 524, 676)
5. predicts TChla from a_gaus(676)
6. predicts 13 diagnostic pigments using the Shape–Magnitude MLR model
7. applies LOW coefficients for But/Hex when TChla <= threshold and GLOBAL when TChla > threshold
8. saves CSV outputs and simple summary figures

Expected repository structure:
    pace-gaussian-pigment-retrieval/
    ├── retrieve_pigments.py
    ├── models/
    ├── coefficients/
    └── examples/

Example usage:
    python retrieve_pigments.py examples/example_PACE_Rrs.csv
    python retrieve_pigments.py my_PACE_Rrs.csv --output-dir outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt

# ------------------------------
# Configuration
# ------------------------------
TCHLA_THRESHOLD = 0.387509  # mg m^-3
PIGMENTS = [
    'Chlc3', 'Chlc2', 'Peri', 'But', 'Fuco', 'Hex', 'Pras',
    'Neo', 'Viola', 'Lut', 'Allo', 'Zea', 'TChlb'
]
TARGETS = ['agaus_434', 'agaus_496', 'agaus_524', 'agaus_676']
MODEL_FILE_PATTERNS = {
    'agaus_434': '*434*FINAL_RF.joblib',
    'agaus_496': '*496*FINAL_RF.joblib',
    'agaus_524': '*524*FINAL_RF.joblib',
    'agaus_676': '*676*FINAL_RF.joblib',
}

# ------------------------------
# Helpers
# ------------------------------
def normalize(text: object) -> str:
    return ''.join(ch.lower() for ch in str(text) if ch.isalnum())


def find_sample_id_column(df: pd.DataFrame) -> str | None:
    preferred = ['sample_id', 'sampleid', 'id']
    norm_map = {normalize(c): c for c in df.columns}
    for key in preferred:
        if key in norm_map:
            return norm_map[key]
    return None


def resolve_rrs_columns(df: pd.DataFrame, wavelengths: np.ndarray) -> List[str]:
    """Resolve input Rrs column names for all required wavelengths.

    Accepted styles include for example:
        Rrs_400
        rrs_400
        original_pace_rrs_400
        pace_rrs_3x3median_400
    """
    resolved = []
    norm_map = {normalize(c): c for c in df.columns}
    for wl in wavelengths.astype(int):
        candidates = [
            f'Rrs_{wl}',
            f'rrs_{wl}',
            f'original_pace_rrs_{wl}',
            f'pace_rrs_3x3median_{wl}',
            f'pace_rrs_{wl}',
        ]
        found = None
        for cand in candidates:
            key = normalize(cand)
            if key in norm_map:
                found = norm_map[key]
                break
        if found is None:
            # fallback: any column ending with wavelength and containing rrs
            matches = [
                c for c in df.columns
                if 'rrs' in normalize(c) and normalize(c).endswith(str(wl))
            ]
            if len(matches) == 1:
                found = matches[0]
        if found is None:
            raise KeyError(
                f'Could not resolve the input reflectance column for {wl} nm.\n'
                f'Accepted styles include: Rrs_{wl}, original_pace_rrs_{wl}, pace_rrs_3x3median_{wl}.'
            )
        resolved.append(found)
    return resolved


def load_rf_packages(models_dir: Path) -> Dict[str, dict]:
    packages: Dict[str, dict] = {}
    for target, pattern in MODEL_FILE_PATTERNS.items():
        matches = sorted(models_dir.glob(pattern))
        if len(matches) != 1:
            raise FileNotFoundError(
                f'Expected exactly one model file in {models_dir} matching {pattern}; found {len(matches)}.'
            )
        packages[target] = joblib.load(matches[0])
    return packages


def validate_rf_packages(packages: Dict[str, dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    first_key = TARGETS[0]
    first = packages[first_key]
    required = ['model', 'wl_mean', 'wl_std', 'pace_wavelengths_nm', 'feature_mode']
    for target, pkg in packages.items():
        missing = [k for k in required if k not in pkg]
        if missing:
            raise KeyError(f'Model package for {target} is missing keys: {missing}')
    wavelengths = np.asarray(first['pace_wavelengths_nm'], dtype=float)
    wl_mean = np.asarray(first['wl_mean'], dtype=float)
    wl_std = np.asarray(first['wl_std'], dtype=float)
    if len(wavelengths) != len(wl_mean) or len(wavelengths) != len(wl_std):
        raise RuntimeError('The wavelength grid, wl_mean, and wl_std do not have the same length.')
    for target, pkg in packages.items():
        if str(pkg['feature_mode']) != 'wl_std__DERIV_raw_d1':
            raise RuntimeError(f'Unsupported feature_mode for {target}: {pkg["feature_mode"]}')
        if not np.allclose(np.asarray(pkg['pace_wavelengths_nm'], dtype=float), wavelengths):
            raise RuntimeError(f'The wavelength grid differs across model packages for {target}.')
    return wavelengths, wl_mean, wl_std


def build_rf_features(rrs: np.ndarray, wavelengths: np.ndarray, wl_mean: np.ndarray, wl_std: np.ndarray) -> np.ndarray:
    """Reproduce the RF feature set: wavelength-standardized Rrs + first derivative of smoothed raw Rrs."""
    rrs = np.asarray(rrs, dtype=float)
    if rrs.ndim != 2:
        raise ValueError('Rrs input array must be 2D [n_samples, n_wavelengths].')
    if rrs.shape[1] != len(wavelengths):
        raise ValueError('Rrs array does not match the required wavelength grid length.')

    wl_std_safe = wl_std.copy()
    wl_std_safe[wl_std_safe == 0] = 1.0
    standardized = (rrs - wl_mean) / wl_std_safe

    smoothed = savgol_filter(rrs, window_length=9, polyorder=2, axis=1, mode='interp')
    derivative = np.gradient(smoothed, wavelengths, axis=1, edge_order=2)

    X = np.hstack([standardized, derivative])
    return X


def load_tchla_model(coefficients_dir: Path) -> Tuple[str, float, float]:
    candidates = sorted(coefficients_dir.glob('*TChla*csv'))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f'Expected exactly one TChla coefficient file in {coefficients_dir}; found {len(candidates)}.'
        )
    df = pd.read_csv(candidates[0]).dropna(how='all')
    if len(df) != 1:
        raise RuntimeError('The TChla coefficient CSV must contain exactly one row.')
    row = df.iloc[0]
    return str(row['Predictor']).strip(), float(row['Intercept']), float(row['Slope'])


def load_pigment_coefficients(coefficients_dir: Path) -> pd.DataFrame:
    candidates = [p for p in coefficients_dir.glob('*MLR*coefficients*.csv') if 'TChla' not in p.name]
    if len(candidates) != 1:
        raise FileNotFoundError(
            f'Expected exactly one pigment coefficient file in {coefficients_dir}; found {len(candidates)}.'
        )
    df = pd.read_csv(candidates[0])
    required = ['Pigment', 'Regime', 'Intercept', 'Beta_log10S', 'Beta_f434', 'Beta_f496', 'Beta_f524']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f'The pigment coefficient CSV is missing required columns: {missing}')
    df['Pigment'] = df['Pigment'].astype(str).str.strip()
    df['Regime'] = df['Regime'].astype(str).str.strip().str.upper()
    for c in ['Intercept', 'Beta_log10S', 'Beta_f434', 'Beta_f496', 'Beta_f524']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def get_coefficients(df: pd.DataFrame, pigment: str, regime: str) -> np.ndarray:
    rows = df[(df['Pigment'] == pigment) & (df['Regime'] == regime.upper())]
    if len(rows) != 1:
        raise RuntimeError(f'Could not uniquely find coefficients for pigment={pigment}, regime={regime}.')
    row = rows.iloc[0]
    coeffs = np.array([
        row['Intercept'],
        row['Beta_log10S'],
        row['Beta_f434'],
        row['Beta_f496'],
        row['Beta_f524'],
    ], dtype=float)
    if not np.isfinite(coeffs).all():
        raise RuntimeError(f'Non-finite coefficients for pigment={pigment}, regime={regime}.')
    return coeffs


def derive_tchla(agaus_676: np.ndarray, intercept: float, slope: float) -> np.ndarray:
    agaus_676 = np.asarray(agaus_676, dtype=float)
    out = np.full(len(agaus_676), np.nan, dtype=float)
    valid = np.isfinite(agaus_676) & (agaus_676 > 0)
    out[valid] = 10.0 ** (intercept + slope * np.log10(agaus_676[valid]))
    return out


def apply_shapemag(coeffs: np.ndarray, log10S: np.ndarray, f434: np.ndarray, f496: np.ndarray, f524: np.ndarray, valid: np.ndarray) -> np.ndarray:
    pred = np.full(len(log10S), np.nan, dtype=float)
    X = np.column_stack([np.ones(len(log10S)), log10S, f434, f496, f524])
    pred[valid] = 10.0 ** (X[valid] @ coeffs)
    return pred


def retrieve_agaus(df_input: pd.DataFrame, packages: Dict[str, dict], wavelengths: np.ndarray, wl_mean: np.ndarray, wl_std: np.ndarray) -> Tuple[pd.DataFrame, List[str]]:
    rrs_columns = resolve_rrs_columns(df_input, wavelengths)
    rrs = df_input[rrs_columns].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    valid_spectra = np.isfinite(rrs).all(axis=1)
    X = np.full((len(df_input), len(wavelengths) * 2), np.nan, dtype=float)
    X[valid_spectra] = build_rf_features(rrs[valid_spectra], wavelengths, wl_mean, wl_std)

    sample_id_col = find_sample_id_column(df_input)
    if sample_id_col is None:
        sample_ids = [f'PACE_{i:03d}' for i in range(1, len(df_input) + 1)]
    else:
        sample_ids = df_input[sample_id_col].astype(str).tolist()

    out = pd.DataFrame({'sample_id': sample_ids, 'valid_spectrum': valid_spectra})
    for target in TARGETS:
        pkg = packages[target]
        model = pkg['model']
        pred = np.full(len(df_input), np.nan, dtype=float)
        if valid_spectra.any():
            pred[valid_spectra] = model.predict(X[valid_spectra])
        out[target] = pred
    return out, rrs_columns


def retrieve_pigments(agaus_df: pd.DataFrame, pigment_coeffs: pd.DataFrame, tchla_intercept: float, tchla_slope: float) -> pd.DataFrame:
    G434 = pd.to_numeric(agaus_df['agaus_434'], errors='coerce').to_numpy(float)
    G496 = pd.to_numeric(agaus_df['agaus_496'], errors='coerce').to_numpy(float)
    G524 = pd.to_numeric(agaus_df['agaus_524'], errors='coerce').to_numpy(float)
    G676 = pd.to_numeric(agaus_df['agaus_676'], errors='coerce').to_numpy(float)

    S = G434 + G496 + G524 + G676
    valid = np.isfinite(G434) & np.isfinite(G496) & np.isfinite(G524) & np.isfinite(G676) & (G434 > 0) & (G496 > 0) & (G524 > 0) & (G676 > 0) & (S > 0)
    log10S = np.full(len(agaus_df), np.nan, dtype=float)
    f434 = np.full(len(agaus_df), np.nan, dtype=float)
    f496 = np.full(len(agaus_df), np.nan, dtype=float)
    f524 = np.full(len(agaus_df), np.nan, dtype=float)
    log10S[valid] = np.log10(S[valid])
    f434[valid] = G434[valid] / S[valid]
    f496[valid] = G496[valid] / S[valid]
    f524[valid] = G524[valid] / S[valid]

    tchla = derive_tchla(G676, tchla_intercept, tchla_slope)
    low_mask = valid & np.isfinite(tchla) & (tchla > 0) & (tchla <= TCHLA_THRESHOLD)
    high_mask = valid & np.isfinite(tchla) & (tchla > TCHLA_THRESHOLD)

    out = pd.DataFrame({'sample_id': agaus_df['sample_id'].astype(str)})
    out['TChla'] = tchla
    out['ShapeMag_S'] = S
    out['ShapeMag_log10S'] = log10S
    out['ShapeMag_f434'] = f434
    out['ShapeMag_f496'] = f496
    out['ShapeMag_f524'] = f524
    out['valid_retrieval'] = valid

    for pigment in PIGMENTS:
        if pigment in ['But', 'Hex']:
            coeff_low = get_coefficients(pigment_coeffs, pigment, 'LOW')
            coeff_global = get_coefficients(pigment_coeffs, pigment, 'GLOBAL')
            pred_low = apply_shapemag(coeff_low, log10S, f434, f496, f524, valid)
            pred_global = apply_shapemag(coeff_global, log10S, f434, f496, f524, valid)
            pred = np.full(len(out), np.nan, dtype=float)
            pred[low_mask] = pred_low[low_mask]
            pred[high_mask] = pred_global[high_mask]
            regime = np.full(len(out), 'unassigned', dtype=object)
            regime[low_mask] = 'LOW'
            regime[high_mask] = 'GLOBAL'
            out[pigment] = pred
            out[f'{pigment}_regime'] = regime
        else:
            coeffs = get_coefficients(pigment_coeffs, pigment, 'GLOBAL')
            out[pigment] = apply_shapemag(coeffs, log10S, f434, f496, f524, valid)
    return out


def plot_rrs_spectra(df_input: pd.DataFrame, wavelengths: np.ndarray, rrs_columns: List[str], output_file: Path) -> None:
    rrs = df_input[rrs_columns].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    sample_id_col = find_sample_id_column(df_input)
    labels = df_input[sample_id_col].astype(str).tolist() if sample_id_col else [f'PACE_{i:03d}' for i in range(1, len(df_input)+1)]
    fig, ax = plt.subplots(figsize=(10, 6))
    for i in range(len(df_input)):
        ax.plot(wavelengths, rrs[i], linewidth=1.6, alpha=0.9, label=labels[i])
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel(r'Rrs (sr$^{-1}$)')
    ax.set_title('Input PACE reflectance spectra')
    ax.grid(alpha=0.2)
    if len(labels) <= 12:
        ax.legend(fontsize=8, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(output_file, dpi=300)
    plt.close(fig)


def plot_agaus(agaus_df: pd.DataFrame, output_file: Path) -> None:
    wavelengths = [434, 496, 524, 676]
    data = []
    for wl in wavelengths:
        v = pd.to_numeric(agaus_df[f'agaus_{wl}'], errors='coerce').to_numpy(float)
        data.append(v[np.isfinite(v)])
    fig, ax = plt.subplots(figsize=(8, 5))
    boxes = ax.boxplot(data, positions=np.arange(1, 5), widths=0.5,
                       patch_artist=True, showmeans=True,
                       medianprops={'color': 'black'},
                       meanprops={'marker': 'D', 'markerfacecolor': 'white',
                                  'markeredgecolor': 'black', 'markersize': 5})
    for patch, color in zip(boxes['boxes'], ['#4477AA', '#228833', '#CCBB44', '#EE6677']):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_xticks(np.arange(1, 5), [str(w) for w in wavelengths])
    ax.set_xlabel('Gaussian peak wavelength (nm)')
    ax.set_ylabel(r'Retrieved $a_{gaus}$ (m$^{-1}$)')
    ax.set_title('Distribution of retrieved Gaussian amplitudes')
    ax.grid(axis='y', alpha=0.2)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_file, dpi=300)
    plt.close(fig)


def plot_pigments(pig_df: pd.DataFrame, output_file: Path) -> None:
    # Median concentrations with interquartile ranges; all statistics in linear units.
    from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter
    columns = ['TChla'] + PIGMENTS
    medians, q25, q75 = [], [], []
    for col in columns:
        v = pd.to_numeric(pig_df[col], errors='coerce').to_numpy(float)
        v = v[np.isfinite(v) & (v > 0)]
        q = np.percentile(v, [25, 50, 75]) if len(v) else [np.nan]*3
        q25.append(q[0]); medians.append(q[1]); q75.append(q[2])
    medians, q25, q75 = map(np.asarray, (medians, q25, q75))
    valid = np.isfinite(medians)
    x = np.arange(len(columns))
    fig, ax = plt.subplots(figsize=(12, 6))
    if valid.any():
        # A log axis has no zero: bars start at the explicitly displayed lower bound.
        bottom = 10.0 ** (np.floor(np.log10(q25[valid].min())) - 1)
        top = 10.0 ** (np.ceil(np.log10(q75[valid].max())) + 0.15)
        colors = ['#666666'] + ['#4477AA'] * len(PIGMENTS)
        ax.bar(x[valid], medians[valid] - bottom, bottom=bottom,
               color=np.asarray(colors)[valid], alpha=0.85, width=0.65,
               yerr=np.vstack([medians[valid]-q25[valid], q75[valid]-medians[valid]]),
               capsize=4, error_kw={'linewidth': 1.2})
        ax.set_yscale('log')
        ax.set_ylim(bottom, top)
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: np.format_float_positional(v, trim='-')))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.text(0.5, 0.5, 'No positive finite pigment retrievals', transform=ax.transAxes, ha='center')
    ax.set_xticks(x, columns, rotation=45, ha='right')
    ax.set_ylabel(r'Concentration (mg m$^{-3}$)')
    ax.set_title('Retrieved pigment concentrations: median and interquartile range')
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_file, dpi=300)
    plt.close(fig)


def run_retrieval(input_file: Path, output_dir: Path, models_dir: Path, coefficients_dir: Path) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    df_input = pd.read_csv(input_file, low_memory=False)

    packages = load_rf_packages(models_dir)
    wavelengths, wl_mean, wl_std = validate_rf_packages(packages)
    agaus_df, rrs_columns = retrieve_agaus(df_input, packages, wavelengths, wl_mean, wl_std)

    _, tchla_intercept, tchla_slope = load_tchla_model(coefficients_dir)
    pigment_coeffs = load_pigment_coefficients(coefficients_dir)
    pigment_df = retrieve_pigments(agaus_df, pigment_coeffs, tchla_intercept, tchla_slope)

    agaus_file = output_dir / 'retrieved_agaus.csv'
    pigments_file = output_dir / 'retrieved_pigments.csv'
    agaus_df.to_csv(agaus_file, index=False)
    pigment_df.to_csv(pigments_file, index=False)

    plot_rrs_spectra(df_input, wavelengths, rrs_columns, output_dir / 'input_rrs_spectra.png')
    plot_agaus(agaus_df, output_dir / 'retrieved_agaus.png')
    plot_pigments(pigment_df, output_dir / 'retrieved_pigments.png')

    return agaus_file, pigments_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Retrieve Gaussian amplitudes and pigments from original PACE Rrs.')
    parser.add_argument('input_file', type=Path, help='CSV file containing sample_id (optional) and the required PACE reflectance columns.')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'), help='Directory where outputs will be written (default: outputs).')
    parser.add_argument('--models-dir', type=Path, default=Path('models'), help='Directory containing the four saved RF model packages (default: models).')
    parser.add_argument('--coefficients-dir', type=Path, default=Path('coefficients'), help='Directory containing the pigment and TChla coefficient CSV files (default: coefficients).')
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    agaus_file, pigments_file = run_retrieval(
        input_file=args.input_file,
        output_dir=args.output_dir,
        models_dir=args.models_dir,
        coefficients_dir=args.coefficients_dir,
    )

    print('\nRetrieval complete.')
    print(f'Gaussian amplitudes: {agaus_file}')
    print(f'Pigments:            {pigments_file}')
    print(f'Figures:             {args.output_dir / "input_rrs_spectra.png"}')
    print(f'                     {args.output_dir / "retrieved_agaus.png"}')
    print(f'                     {args.output_dir / "retrieved_pigments.png"}')


if __name__ == '__main__':
    main()
