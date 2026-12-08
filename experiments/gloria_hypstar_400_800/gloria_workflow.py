# %% [markdown]
# # GLORIA → optical water types → baseline models: 400–800 nm
# 
# This notebook uses **one wavelength range only: 400–800 nm, inclusive**.
# Follow the short explanations and run the cells from top to bottom.
# 
# **Workflow:** read and check the GLORIA tables → inspect the spectra → assign an
# optical water type (OWT) → select Turbid/VeryTurbid observations → apply QC and
# measured-label requirements → train and evaluate Random Forest baselines.
# 
# Both the GLORIA spectra and your five supplied references are cropped to the same
# 401 wavelengths at 1 nm spacing for classification. The RF uses 81 raw Rrs inputs at
# 5 nm spacing within those same limits. Bands outside 400–800 nm are not used in
# classification, numerical spectral checks, duplicate detection, plots or model fitting.
# Original input files can contain additional columns, which are discarded after reading.
# 
# This is a **400–800 nm adaptation of the supplied Uudeberg classifier**. Keep this range
# consistent when later applying it to HYPSTAR. One observation receives one OWT;
# one lake can show several OWTs over time. The targets are measured Chla, TSS and
# CDOM absorption at 440 nm, fitted separately. Võrtsjärv stays outside fitting and CV.

# %% [markdown]
# ## 1. Set your data folder
# 
# Open this notebook from the unzipped package folder. It will find the input files in `data/`.
# If they are elsewhere, change `DATA_DIR` below. The reader accepts filenames ending in `(1)`.
# Required files: GLORIA_Rrs, GLORIA_meta_and_lab, GLORIA_qc_flags, and `mudel_Ramses_koh.txt`.
# In Colab, upload and unzip the package before running. Install `requirements.txt` if needed.

# %%
from pathlib import Path
import csv, hashlib, json, re, sys, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import sklearn
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

DATA_DIR = Path('data') if Path('data').is_dir() else Path('.')  # EDIT if needed
OUT_DIR = Path('results_400_800')
FIG_DIR = OUT_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)
WAVELENGTHS = np.arange(400, 801)  # inclusive: 401 bands
BAND_COLS = [f'Rrs_{w}' for w in WAVELENGTHS]
FEATURE_WL = np.arange(400, 801, 5)  # 81 fixed inputs; same limits
FEATURE_COLS = [f'Rrs_{w}' for w in FEATURE_WL]
OWT_NAMES = ['Clear', 'Moderate', 'Turbid', 'VeryTurbid', 'Brown']
CLASS_ORDER = OWT_NAMES + ['Unknown']
TV = ['Turbid', 'VeryTurbid']
COLOURS = {'Clear': '#2878b5', 'Moderate': '#368c58', 'Turbid': '#bda11b',
           'VeryTurbid': '#df741b', 'Brown': '#855036', 'Unknown': '#929ba3'}
TARGETS = {'Chla': ('Chlorophyll-a', 'mg m⁻³'),
           'TSS': ('Total suspended solids', 'mg L⁻¹'),
           'aCDOM440': ('CDOM absorption at 440 nm', 'm⁻¹')}
SEED, N_SPLITS, N_TREES, N_JOBS = 42, 5, 300, 2
RUN_ALL_OWT_COMPARISON = True
FIGURES_CREATED = []
plt.rcParams.update({'figure.dpi': 115, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})

def save_plot(fig, name):
    path = FIG_DIR / name
    fig.savefig(path, dpi=170, bbox_inches='tight')
    FIGURES_CREATED.append(str(path))
    plt.show()
    plt.close(fig)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

print('Data:', DATA_DIR.resolve())
print('OWT:', WAVELENGTHS[0], 'to', WAVELENGTHS[-1], 'nm;', len(WAVELENGTHS), 'bands')
print('RF:', len(FEATURE_WL), 'raw Rrs inputs; 400–800 nm at 5 nm spacing')
print('Python', sys.version.split()[0], '| sklearn', sklearn.__version__)


# %% [markdown]
# ## 2. Check the CSV files and join by GLORIA_ID
# 
# Check record widths, unique IDs and numeric reflectance. Remove only completely
# empty records. The files in the supplied package have consistent CSV columns; the
# QC file contains one empty trailing record. Missing spectral values stay missing.
# 
# Join by **GLORIA_ID**, never by row position. Keep `Chla_plus_phaeo` separate from `Chla`.
# After reading, retain only the 400–800 nm reflectance columns for all later calculations.

# %%
def find_csv(stem):
    pattern = re.compile(re.escape(stem) + r'(?:\s*\(\d+\))?\.csv$', re.I)
    matches = sorted(p for p in DATA_DIR.glob('*.csv') if pattern.fullmatch(p.name))
    if len(matches) != 1:
        raise ValueError(f'Need exactly one {stem} CSV in {DATA_DIR}; found {matches}')
    return matches[0]

input_paths = {stem: find_csv(stem) for stem in
               ['GLORIA_Rrs', 'GLORIA_meta_and_lab', 'GLORIA_qc_flags']}
ref_path = DATA_DIR / 'mudel_Ramses_koh.txt'
file_audit = []

def read_validated_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.reader(handle)
        header = next(reader)
        counts, empty = {}, 0
        for record_no, row in enumerate(reader, start=2):
            if not row or all(v.strip() in ('', 'NaN', 'nan', 'NA') for v in row):
                empty += 1
                continue
            counts[len(row)] = counts.get(len(row), 0) + 1
            if len(row) != len(header):
                raise ValueError(f'{path.name}, record {record_no}: '
                                 f'{len(row)} fields; expected {len(header)}')
    frame = pd.read_csv(path, encoding='utf-8-sig', low_memory=False)
    frame.columns = frame.columns.str.strip()
    frame = frame.dropna(how='all').copy()
    if not frame.columns.is_unique or 'GLORIA_ID' not in frame:
        raise ValueError(f'{path.name}: duplicate columns or absent GLORIA_ID')
    if frame.GLORIA_ID.isna().any():
        raise ValueError(f'{path.name}: missing GLORIA_ID in nonempty record')
    frame['GLORIA_ID'] = frame.GLORIA_ID.astype(str).str.strip()
    if frame.GLORIA_ID.eq('').any() or frame.GLORIA_ID.duplicated().any():
        raise ValueError(f'{path.name}: empty or duplicate GLORIA_ID')
    file_audit.append({'filename': path.name, 'columns': len(header),
                       'data_records': len(frame), 'empty_records_removed': empty,
                       'all_nonempty_record_widths_valid': True})
    return frame

spectra = read_validated_csv(input_paths['GLORIA_Rrs'])
metadata = read_validated_csv(input_paths['GLORIA_meta_and_lab'])
qc = read_validated_csv(input_paths['GLORIA_qc_flags'])
expected = BAND_COLS
missing_columns = sorted(set(BAND_COLS) - set(spectra.columns))
if missing_columns:
    raise ValueError(f'Missing required 400–800 nm columns: {missing_columns[:5]}')
spectra = spectra[['GLORIA_ID', *BAND_COLS]].copy()
for col in BAND_COLS:
    spectra[col] = pd.to_numeric(spectra[col], errors='raise')
for target in [*TARGETS, 'Chla_plus_phaeo']:
    metadata[target] = pd.to_numeric(metadata[target], errors='raise')
for col in qc.columns[1:]:
    qc[col] = pd.to_numeric(qc[col], errors='raise')
    if not qc[col].dropna().isin([0, 1]).all():
        raise ValueError(f'Unexpected QC value in {col}')
if set(spectra.GLORIA_ID) != set(metadata.GLORIA_ID) or set(spectra.GLORIA_ID) != set(qc.GLORIA_ID):
    raise ValueError('The three GLORIA ID sets do not match; inspect before joining')
data = spectra.merge(metadata, on='GLORIA_ID', validate='one_to_one')
data = data.merge(qc.rename(columns={c: 'QC_' + c for c in qc if c != 'GLORIA_ID'}),
                  on='GLORIA_ID', validate='one_to_one')
data = data.sort_values('GLORIA_ID', key=lambda s: s.str.extract(r'(\d+)', expand=False).astype(int)).reset_index(drop=True)
audit_table = pd.DataFrame(file_audit)
audit_table.to_csv(OUT_DIR / 'input_file_audit.csv', index=False)
print(audit_table.to_string(index=False))
print('\nJoined observations:', len(data), '| named sites:', data.Site_name.nunique(),
      '| country labels:', data.Country.nunique())
print('\nAvailable lab values before any selection:')
print(data[[*TARGETS, 'Chla_plus_phaeo']].notna().sum().to_string())

assert spectra.columns.tolist() == ['GLORIA_ID', *BAND_COLS]


# %% [markdown]
# ## 3. Inspect the available spectra
# 
# The coverage plot and heatmap show missing values **within 400–800 nm**. Missing is
# not zero. The location plot shows sampling imbalance, while lab counts explain why
# different targets use different observations. These plots describe the dataset before QC.

# %%
ALL_WL = WAVELENGTHS
X_ALL = data[[f'Rrs_{w}' for w in ALL_WL]].to_numpy(float)
finite = np.isfinite(X_ALL)
coverage = pd.DataFrame({'wavelength_nm': ALL_WL, 'n_finite': finite.sum(axis=0),
                         'fraction_finite': finite.mean(axis=0)})
coverage.to_csv(OUT_DIR / 'wavelength_coverage.csv', index=False)
row_coverage = pd.DataFrame({'GLORIA_ID': data.GLORIA_ID,
                            'finite_bands_400_800': finite.sum(axis=1),
                            'negative_bands_400_800': (X_ALL < 0).sum(axis=1)})
row_coverage.to_csv(OUT_DIR / 'observation_coverage.csv', index=False)
fig, axes = plt.subplots(2, 2, figsize=(12, 7.3), constrained_layout=True)
axes[0, 0].plot(ALL_WL, finite.mean(axis=0) * 100, color='#264d6b', lw=2)
axes[0, 0].axvspan(400, 800, color='#b4d6d1', alpha=.25)
axes[0, 0].set(xlabel='Wavelength (nm)', ylabel='Observations with finite Rrs (%)',
               ylim=(0, 105), title='A. Coverage varies strongly with wavelength')
# Every row is shown; ordering is only to expose instrument/coverage patterns.
sort_order = np.lexsort((finite.sum(axis=1), np.argmax(finite, axis=1)))
axes[0, 1].imshow(finite[sort_order], aspect='auto', origin='lower',
                   extent=[399.5, 800.5, 0, len(data)], cmap='Blues',
                   interpolation='nearest', vmin=0, vmax=1)
axes[0, 1].set(xlabel='Wavelength (nm)', ylabel='Spectra ordered by coverage',
               title='B. Blue = available; white = unavailable')
sites = data.groupby(['Country', 'Site_name'], dropna=False).agg(
    Latitude=('Latitude', 'median'), Longitude=('Longitude', 'median'),
    n=('GLORIA_ID', 'size')).dropna(subset=['Latitude', 'Longitude'])
axes[1, 0].scatter(sites.Longitude, sites.Latitude, s=8 + 4 * np.sqrt(sites.n),
                   color='#347a83', alpha=.55, edgecolor='white', linewidth=.25)
axes[1, 0].set(xlabel='Longitude (°)', ylabel='Latitude (°)', xlim=(-180, 180),
               ylim=(-65, 80), title='C. Sampling locations; size increases with count')
avail = data[[*TARGETS, 'Chla_plus_phaeo']].notna().sum()
axes[1, 1].barh(avail.index, avail.values, color=['#326e94'] * 3 + ['#929ba3'])
for j, n in enumerate(avail): axes[1, 1].text(n + 40, j, f'{n:,}', va='center')
axes[1, 1].set(xlabel='Rows with a lab value', xlim=(0, max(avail) * 1.2),
               title='D. Lab targets differ; do not fill missing labels')
fig.suptitle('GLORIA data audit — before OWT or model filtering', fontsize=15)
save_plot(fig, '01_data_coverage.png')
print('Rows with a missing value somewhere in 400–800 nm:', int((~finite.all(axis=1)).sum()))
print('Rows with any negative Rrs:', int((X_ALL < 0).any(axis=1).sum()))


# %% [markdown]
# ## 4. Assign OWT using the five fixed references
# 
# Crop both observations and references to 400–800 nm. Use the supplied similarity
# calculation: signed Pearson correlation (SCS),
# $\mathrm{MSAS}=2\arccos(\cos\theta)/\pi$, and
# $\delta_j=10[\mathrm{SCS}_j+(1-\mathrm{MSAS}_j)/2]$.
# The highest score determines the class. The factor 10 multiplies the whole bracket.
# 
# GLORIA Rrs is in sr⁻¹. The supplied reference convention is assumed to be R, so use
# R = πRrs. Positive uniform scaling does not change these similarities. Normalisation
# is used later to visualise shape; the RF receives raw Rrs.
# 
# An incomplete or constant spectrum receives **Unknown**. No wavelength is filled or
# extrapolated. Negative values remain classifiable to follow the supplied implementation;
# they are excluded from model candidates later. Scores and margins are not probabilities.
# 
# | OWT | Interpretation in the original scheme |
# | --- | --- |
# | Clear | Highest transparency; lowest optically active substance concentrations |
# | Moderate | Mixed influences; no single constituent dominates |
# | Turbid | Suspended particles dominate |
# | VeryTurbid | Phytoplankton dominates; often associated with blooms |
# | Brown | Coloured dissolved organic matter dominates |
# 
# Here, a label means resemblance to a fixed spectral reference, not a measured
# concentration threshold. Reference provenance and original sampling overlap with
# GLORIA/Võrtsjärv have not been independently established.

# %%
ref = pd.read_csv(ref_path, sep=r'\s+')
if ref.Wavelength.duplicated().any() or not set(['Wavelength', *OWT_NAMES]).issubset(ref):
    raise ValueError('Reference file has missing columns or duplicate wavelengths')
ref = ref.set_index('Wavelength').sort_index().loc[WAVELENGTHS, OWT_NAMES]
reference_R = ref.to_numpy(float).T
X_Rrs = data[BAND_COLS].to_numpy(float)
assert X_Rrs.shape[1] == reference_R.shape[1] == 401
ref.to_csv(OUT_DIR / 'reference_spectra_400_800.csv', index_label='Wavelength')

def score_spectra(X_R, reference_R):
    X = np.asarray(X_R, float)
    R = np.asarray(reference_R, float)
    if X.ndim != 2 or R.shape != (5, X.shape[1]):
        raise ValueError('Need observations (n, bands) and references (5, bands)')
    if not np.isfinite(R).all() or (np.ptp(R, axis=1) == 0).any():
        raise ValueError('References must be finite and nonconstant')
    complete = np.isfinite(X).all(axis=1)
    variable = np.zeros(len(X), dtype=bool)
    variable[complete] = np.ptp(X[complete], axis=1) > 0
    usable = complete & variable
    result = pd.DataFrame({'OWT': np.full(len(X), 'Unknown', dtype=object),
                           'OWT_reason': np.where(complete, 'constant_spectrum', 'incomplete_or_nonfinite'),
                           'OWT_n_valid': np.isfinite(X).sum(axis=1),
                           'OWT_n_negative': (X < 0).sum(axis=1),
                           'OWT_score': np.nan, 'OWT_margin': np.nan})
    for metric in ['SCS', 'MSAS', 'delta']:
        for name in OWT_NAMES: result[f'{metric}_{name}'] = np.nan
    if not usable.any(): return result
    x = X[usable]
    xc = x - x.mean(axis=1, keepdims=True)
    rc = R - R.mean(axis=1, keepdims=True)
    scs = xc @ rc.T / np.outer(np.linalg.norm(xc, axis=1), np.linalg.norm(rc, axis=1))
    scs = np.clip(scs, -1, 1)  # preserves negative correlations
    cosine = x @ R.T / np.outer(np.linalg.norm(x, axis=1), np.linalg.norm(R, axis=1))
    msas = 2 * np.arccos(np.clip(cosine, -1, 1)) / np.pi
    delta = 10 * (scs + (1 - msas) / 2)
    where = np.flatnonzero(usable)
    for metric, matrix in [('SCS', scs), ('MSAS', msas), ('delta', delta)]:
        result.loc[where, [f'{metric}_{name}' for name in OWT_NAMES]] = matrix
    ordered = np.sort(delta, axis=1)
    result.loc[where, 'OWT'] = np.array(OWT_NAMES)[np.argmax(delta, axis=1)]
    result.loc[where, 'OWT_reason'] = 'reference_similarity'
    result.loc[where, 'OWT_score'] = ordered[:, -1]
    result.loc[where, 'OWT_margin'] = ordered[:, -1] - ordered[:, -2]
    return result

scores = score_spectra(np.pi * X_Rrs, reference_R)
# Numerical consistency checks; they do not measure independent OWT accuracy.
assert score_spectra(reference_R, reference_R).OWT.tolist() == OWT_NAMES
assert score_spectra(3 * reference_R, reference_R).OWT.tolist() == OWT_NAMES
np.testing.assert_allclose(score_spectra(3 * reference_R, reference_R).filter(like='delta_'),
                           score_spectra(reference_R, reference_R).filter(like='delta_'), atol=1e-7)
assert score_spectra(np.full((1, 401), np.nan), reference_R).OWT.iloc[0] == 'Unknown'
assert score_spectra(np.ones((1, 401)), reference_R).OWT.iloc[0] == 'Unknown'
assert score_spectra(-reference_R, reference_R).loc[0, 'SCS_Clear'] < -.999999
classified = pd.concat([data[['GLORIA_ID', 'Site_name', 'Country', 'Dataset_ID']], scores], axis=1)
classified.to_csv(OUT_DIR / 'OWT_assignments_400_800.csv', index=False)
class_counts = scores.OWT.value_counts().reindex(CLASS_ORDER, fill_value=0)
class_counts.rename('n').to_csv(OUT_DIR / 'OWT_counts.csv', index_label='OWT')
print('Classification, 400–800 nm:')
print(class_counts.to_string())
print('Complete spectra:', int(np.isfinite(X_Rrs).all(axis=1).sum()))


# %% [markdown]
# ## 5. Plot spectra and inspect the matches
# 
# Left: individual spectra, median and middle 50% in raw Rrs. Right: spectra divided
# by their own positive maximum, with the normalised fixed reference as a dashed line.
# Raw spectra retain brightness; normalised spectra help compare shapes. IQR shading
# describes variation between spectra, not uncertainty in their median.
# 
# The additional plot shows all class counts, including Unknown, and a low-margin
# example. A small margin means the two leading references score similarly. A high score
# does not guarantee a global spectrum fits a boreal type. These are before-QC plots.

# %%
fig, axes = plt.subplots(5, 2, figsize=(12, 12), constrained_layout=True)
rng = np.random.default_rng(SEED)
for k, owt in enumerate(OWT_NAMES):
    selected = np.flatnonzero(scores.OWT.eq(owt))
    raw_ax, shape_ax = axes[k]
    colour = COLOURS[owt]
    if len(selected):
        values = X_Rrs[selected]
        chosen = rng.choice(len(values), min(25, len(values)), replace=False)
        raw_ax.plot(WAVELENGTHS, values[chosen].T, color=colour, alpha=.12, lw=.7)
        q25, med, q75 = np.quantile(values, [.25, .5, .75], axis=0)
        raw_ax.fill_between(WAVELENGTHS, q25, q75, color=colour, alpha=.2)
        raw_ax.plot(WAVELENGTHS, med, color=colour, lw=2)
        positive = np.max(values, axis=1) > 0
        scaled = values[positive] / np.max(values[positive], axis=1, keepdims=True)
        if len(scaled):
            q25, med, q75 = np.quantile(scaled, [.25, .5, .75], axis=0)
            shape_ax.fill_between(WAVELENGTHS, q25, q75, color=colour, alpha=.2)
            shape_ax.plot(WAVELENGTHS, med, color=colour, lw=2, label='GLORIA median; IQR')
    curve = reference_R[k]
    shape_ax.plot(WAVELENGTHS, curve / curve.max(), '--', color='#252525', lw=1.4,
                   label='Fixed reference shape')
    for ax in [raw_ax, shape_ax]:
        for marker in [440, 620, 665, 705]: ax.axvline(marker, color='#c2c7cc', lw=.6, zorder=0)
        ax.set_xlim(400, 800)
    raw_ax.set_title(f'{owt}: {len(selected):,} assigned spectra', loc='left', color=colour)
    raw_ax.set_ylabel('Rrs (sr⁻¹)')
    shape_ax.set_ylabel('Rrs / spectrum maximum')
axes[0, 1].legend(frameon=False, loc='lower left', fontsize=8)
for ax in axes[-1]: ax.set_xlabel('Wavelength (nm)')
fig.suptitle('GLORIA OWT spectra — 400–800 nm\nRaw reflectance (left); normalised shape (right)', fontsize=14)
save_plot(fig, '02_spectra_by_OWT.png')

fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
axes[0].bar(CLASS_ORDER, class_counts, color=[COLOURS[c] for c in CLASS_ORDER])
axes[0].tick_params(axis='x', rotation=25)
axes[0].set(ylabel='Observations', title='All OWT assignments, including Unknown')
for i, count in enumerate(class_counts): axes[0].text(i, count + 35, f'{count:,}', ha='center', fontsize=8)
pick = scores.loc[scores.OWT.isin(TV)].OWT_margin.idxmin()
deltas = scores.loc[pick, [f'delta_{n}' for n in OWT_NAMES]].to_numpy(float)
closest = np.argsort(deltas)[-2:][::-1]
obs = X_Rrs[pick]
axes[1].plot(WAVELENGTHS, obs / obs.max(), color='#1f2933', lw=2,
             label=f'{data.loc[pick, "GLORIA_ID"]}: {scores.loc[pick, "OWT"]}')
for k in closest:
    curve = reference_R[k]
    axes[1].plot(WAVELENGTHS, curve / curve.max(), '--', color=COLOURS[OWT_NAMES[k]],
                 label=f'{OWT_NAMES[k]}: δ={deltas[k]:.3f}')
axes[1].set(xlabel='Wavelength (nm)', ylabel='Spectrum / maximum', title='Example of a low-margin match')
axes[1].legend(frameon=False, fontsize=8)
save_plot(fig, '03_owt_counts_and_match.png')


# %% [markdown]
# ### See how water types vary within a sampled site
# 
# A site can have several spectral types across dates and stations. This descriptive
# plot shows the ten most sampled metadata sites. Unknown stays in the denominator.
# Complete count and percentage tables are saved for every site.

# %%
site_counts = classified.groupby(['Country', 'Site_name', 'OWT']).size().unstack('OWT', fill_value=0)
site_counts = site_counts.reindex(columns=CLASS_ORDER, fill_value=0)
site_counts['Total'] = site_counts.sum(axis=1)
site_percent = site_counts[CLASS_ORDER].div(site_counts.Total, axis=0) * 100
site_counts.to_csv(OUT_DIR / 'OWT_counts_by_site.csv')
site_percent.to_csv(OUT_DIR / 'OWT_percent_by_site.csv')
largest = site_counts.Total.nlargest(10).index
selected = site_percent.loc[largest]
fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
left = np.zeros(len(selected))
for owt in CLASS_ORDER:
    ax.barh(np.arange(len(selected)), selected[owt], left=left, color=COLOURS[owt], label=owt)
    left += selected[owt].to_numpy()
ax.set_yticks(np.arange(len(selected)),
              [f'{site} (n={site_counts.loc[(country, site), "Total"]})' for country, site in largest])
ax.invert_yaxis()
ax.set(xlabel='All observations at the site (%)', xlim=(0, 100), title='OWT by sampled site — 400–800 nm')
ax.legend(frameon=False, ncol=3, fontsize=8, loc='lower center', bbox_to_anchor=(.5, -.3))
save_plot(fig, '04_owt_by_site.png')


# %% [markdown]
# ## 6. Define water-body groups and protect Võrtsjärv
# 
# Keep Võrtsjärv in descriptive OWT plots, but exclude its group from fitting and CV.
# Group repeated observations from the same named water body across datasets. Known
# cross-border names and aliases are merged, including Lake Erie and Eagle Creek Reservoir.
# Exact duplicate **400–800 nm** spectra also stay in one group.
# 
# Review the exported `water_body_groups.csv`; add confirmed aliases in `GROUP_OVERRIDES`
# before rerunning. These metadata-based groups reduce within-lake leakage. Nearby waters,
# connected coastal sites and shared instruments can still introduce dependencies.

# %%
def normalise(text):
    value = unicodedata.normalize('NFKD', str(text)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]', '', value)

GROUP_OVERRIDES = {}  # (country label, exact Site_name): 'confirmed_group_name'
SHARED_NAMES = {'lakeerie', 'lakechamplain', 'englishchannel', 'northsea', 'atlanticocean'}
def group_name(row):
    exact = (row.Country, row.Site_name)
    if exact in GROUP_OVERRIDES: return GROUP_OVERRIDES[exact]
    site = re.sub(r',\s*[A-Z]{2}$', '', str(row.Site_name).strip())
    key = normalise(site)
    if key in SHARED_NAMES: return 'shared:' + key
    return normalise(row.Country) + ':' + key

data['is_vortsjarv'] = data.Site_name.map(normalise).str.contains(
    r'vortsjarv|virtsjarv|wirzjarv|wirzsee', regex=True)
data['water_body_group'] = data.apply(group_name, axis=1)

# Exact duplicated spectra must not enter different folds, even under different names.
# Hash only the 401 retained 400–800 nm columns, then verify equality before merging metadata groups.
spectrum_hash = pd.util.hash_pandas_object(data[expected], index=False)
parents = {g: g for g in data.water_body_group.unique()}
def find_parent(g):
    while parents[g] != g:
        parents[g] = parents[parents[g]]
        g = parents[g]
    return g
duplicate_links = []
for _, members in data.groupby(spectrum_hash):
    groups = members.water_body_group.unique()
    if len(groups) < 2: continue
    arrays = members[expected].to_numpy(float)
    if not all(np.array_equal(arrays[0], arr, equal_nan=True) for arr in arrays[1:]):
        continue  # hash collision; not a duplicate
    anchor = find_parent(groups[0])
    for group in groups[1:]:
        other = find_parent(group)
        if other != anchor:
            parents[other] = anchor
            duplicate_links.append({'group_a': groups[0], 'group_b': group})
data['water_body_group'] = data.water_body_group.map(find_parent)
protected_groups = set(data.loc[data.is_vortsjarv, 'water_body_group'])
data['protected_from_fitting'] = data.water_body_group.isin(protected_groups)
group_audit = data.groupby(['Country', 'Site_name', 'water_body_group'], dropna=False).agg(
    n=('GLORIA_ID', 'size'), latitude=('Latitude', 'median'), longitude=('Longitude', 'median'),
    datasets=('Dataset_ID', lambda s: ';'.join(sorted(s.dropna().unique())))).reset_index()
group_audit.to_csv(OUT_DIR / 'water_body_groups.csv', index=False)
pd.DataFrame(duplicate_links, columns=['group_a', 'group_b']).to_csv(OUT_DIR / 'exact_duplicate_group_links.csv', index=False)
print('Võrtsjärv observations:', int(data.is_vortsjarv.sum()))
print('Võrtsjärv lab availability:')
print(data.loc[data.is_vortsjarv, [*TARGETS, 'Chla_plus_phaeo']].notna().sum().to_string())
print('Exact duplicate cross-group links merged:', len(duplicate_links))
print('Named water-body groups:', data.water_body_group.nunique())


# %% [markdown]
# ## 7. Select training observations
# 
# Require a scoreable OWT, Turbid/VeryTurbid class, official `Flagged == 0`, nonnegative
# reflectance throughout 400–800 nm, no protected Võrtsjärv group, and a finite,
# nonnegative measured target. No target is imputed.
# 
# Fit each target separately. GLORIA TSS is in g m⁻³, numerically equal to mg L⁻¹.
# CDOM here is absorption at **440 nm**, distinct from aCDOM420. A zero combined flag means
# no recorded QC failure; some individual tests may be unassessed. We retain the supplied
# official flags rather than recalculate them for the cropped range.
# 
# The RF gets 81 fixed raw Rrs values, at 400, 405, …, 800 nm. These are hyperspectral
# samples, not Sentinel response-weighted bands. No fitted scaling or PCA is needed.

# %%
X_features = data[FEATURE_COLS].to_numpy(float)
feature_ok = np.isfinite(X_features).all(axis=1)
scoreable = scores.OWT.ne('Unknown').to_numpy()
tv_mask = scores.OWT.isin(TV).to_numpy()
qc_pass = data.QC_Flagged.eq(0).to_numpy()
nonnegative = ~(X_Rrs < 0).any(axis=1)
unprotected = ~data.protected_from_fitting.to_numpy()
base_mask = scoreable & qc_pass & nonnegative & feature_ok & unprotected
candidate_masks, funnel_rows, candidate_rows = {}, [], []
for target in TARGETS:
    measured = np.isfinite(data[target]) & data[target].ge(0)
    mask = np.ones(len(data), dtype=bool)
    stages = [('All GLORIA rows', np.ones(len(data), dtype=bool)),
              ('Complete and variable spectrum', scoreable), ('Turbid or VeryTurbid', tv_mask),
              ('Official Flagged = 0', qc_pass), ('No negative Rrs, 400–800 nm', nonnegative),
              ('Outside protected Võrtsjärv groups', unprotected),
              ('81 finite model wavelengths', feature_ok),
              ('Measured target, finite and nonnegative', measured.to_numpy())]
    for stage, condition in stages:
        mask &= condition
        funnel_rows.append({'target': target, 'stage': stage, 'n': int(mask.sum())})
    candidate_masks[target] = mask
    candidate_rows.append({'target': target, 'n': int(mask.sum()),
                           'water_body_groups': data.loc[mask, 'water_body_group'].nunique(),
                           'Turbid': int((mask & scores.OWT.eq('Turbid').to_numpy()).sum()),
                           'VeryTurbid': int((mask & scores.OWT.eq('VeryTurbid').to_numpy()).sum())})
    pool = data.loc[mask, ['GLORIA_ID', 'Country', 'Site_name', 'Dataset_ID',
                           'water_body_group', target, *FEATURE_COLS]].copy()
    pool['OWT'] = scores.loc[mask, 'OWT'].to_numpy()
    pool.to_csv(OUT_DIR / f'candidates_{target}.csv', index=False)
funnels = pd.DataFrame(funnel_rows)
candidates = pd.DataFrame(candidate_rows)
funnels.to_csv(OUT_DIR / 'selection_funnel.csv', index=False)
candidates.to_csv(OUT_DIR / 'candidate_counts.csv', index=False)
print(candidates.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
frame = funnels[funnels.target == 'Chla']
ax.barh(np.arange(len(frame)), frame.n, color='#518c92')
ax.set_yticks(np.arange(len(frame)), frame.stage)
ax.invert_yaxis()
for i, count in enumerate(frame.n): ax.text(count + 40, i, f'{count:,}', va='center', fontsize=9)
ax.set(xlim=(0, len(data)*1.15), xlabel='Observations remaining',
       title='Chlorophyll selection — 400–800 nm')
save_plot(fig, '05_chla_selection_funnel.png')

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
for ax, (target, (title, unit)) in zip(axes, TARGETS.items()):
    for k, owt in enumerate(TV):
        mask = candidate_masks[target] & scores.OWT.eq(owt).to_numpy()
        y = data.loc[mask, target].to_numpy(float)
        if not len(y): continue
        parts = ax.boxplot(np.log10(1+y), positions=[k+1], widths=.6,
                           patch_artist=True, showfliers=False)
        parts['boxes'][0].set_facecolor(COLOURS[owt])
        ax.text(k+1, np.log10(1+y).max()+.08, f'n={len(y)}', ha='center', fontsize=8)
    ax.set_xticks([1, 2], TV)
    ax.set(title=title, ylabel=f'log10(1 + target in {unit})')
fig.suptitle('Selected measured targets; fliers omitted only in the boxes', fontsize=13)
save_plot(fig, '06_target_distributions.png')


# %% [markdown]
# ### Inspect target ranges before interpreting errors
# 
# Minimum, median, 95th percentile and maximum show the spread of the selected targets.
# Extreme measurements can strongly influence RMSE. No record is removed after inspecting
# its validation error.

# %%
target_range_rows = []
for target, (title, unit) in TARGETS.items():
    values = data.loc[candidate_masks[target], target]
    target_range_rows.append({'target': target, 'n': len(values), 'min': values.min(),
                              'p05': values.quantile(.05), 'median': values.median(),
                              'p95': values.quantile(.95), 'max': values.max(), 'units': unit})
target_ranges = pd.DataFrame(target_range_rows)
target_ranges.to_csv(OUT_DIR / 'candidate_target_ranges.csv', index=False)
print(target_ranges.round(3).to_string(index=False))


# %% [markdown]
# ## 8. Train and predict held-out water bodies
# 
# Five-fold **GroupKFold** predicts each selected observation once, with its entire
# water-body group excluded from training. These are out-of-fold (OOF) predictions.
# 
# **DummyMean** predicts the training-label mean. **RF_TV** trains on Turbid/VeryTurbid.
# **RF_AllOWT** trains on all scoreable types passing the same QC/label rules, excluding
# every observation from each held-out group. All models predict the **same** held-out
# Turbid/VeryTurbid rows, providing a paired check of whether filtering helps.
# 
# RF settings stay fixed: 300 trees, minimum leaf size 3, all 81 features at each split,
# raw targets and seed 42. There is no tuning and no independent HYPSTAR test yet.
# Turn `RUN_ALL_OWT_COMPARISON` off in Step 1 to omit that optional comparator.

# %%
def new_rf():
    return RandomForestRegressor(n_estimators=N_TREES, min_samples_leaf=3,
                                 max_features=1.0, random_state=SEED, n_jobs=N_JOBS)

def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return {'RMSE': float(np.sqrt(mean_squared_error(y, pred))),
            'MAE': float(mean_absolute_error(y, pred)),
            'Bias_pred_minus_obs': float(np.mean(pred - y)),
            'R2': float(r2_score(y, pred)) if len(y) > 1 and np.ptp(y) > 0 else np.nan,
            'RMSE_log10_1plus': float(np.sqrt(np.mean((np.log10(1 + pred) - np.log10(1 + y))**2)))}

prediction_rows, fold_metric_rows, split_rows = [], [], []
for target, (title, unit) in TARGETS.items():
    selected_idx = np.flatnonzero(candidate_masks[target])
    y = data[target].to_numpy(float)
    groups = data.loc[selected_idx, 'water_body_group'].to_numpy()
    n_groups = len(np.unique(groups))
    if n_groups < N_SPLITS:
        raise ValueError(f'{target}: only {n_groups} groups for {N_SPLITS} folds')
    broad_mask = base_mask & np.isfinite(y) & (y >= 0)
    splitter = GroupKFold(n_splits=N_SPLITS)
    for fold, (train_local, test_local) in enumerate(splitter.split(
            X_features[selected_idx], y[selected_idx], groups=groups), start=1):
        train_idx, test_idx = selected_idx[train_local], selected_idx[test_local]
        heldout_groups = set(data.loc[test_idx, 'water_body_group'])
        assert not (set(data.loc[train_idx, 'water_body_group']) & heldout_groups)
        assert not data.loc[train_idx, 'protected_from_fitting'].any()
        estimators = {'DummyMean': DummyRegressor(strategy='mean'), 'RF_TV': new_rf()}
        training_sets = {'DummyMean': train_idx, 'RF_TV': train_idx}
        if RUN_ALL_OWT_COMPARISON:
            broad_idx = np.flatnonzero(broad_mask & ~data.water_body_group.isin(heldout_groups).to_numpy())
            assert not (set(data.loc[broad_idx, 'water_body_group']) & heldout_groups)
            assert not data.loc[broad_idx, 'protected_from_fitting'].any()
            estimators['RF_AllOWT'] = new_rf()
            training_sets['RF_AllOWT'] = broad_idx
        for model_name, estimator in estimators.items():
            fit_idx = training_sets[model_name]
            estimator.fit(X_features[fit_idx], y[fit_idx])
            pred = estimator.predict(X_features[test_idx])
            fold_metric_rows.append({'target': target, 'model': model_name, 'fold': fold,
                                     'n_train': len(fit_idx), 'n_test': len(test_idx), **metrics(y[test_idx], pred)})
            for idx, value in zip(test_idx, pred):
                prediction_rows.append({'target': target, 'model': model_name, 'fold': fold,
                                        'GLORIA_ID': data.loc[idx, 'GLORIA_ID'],
                                        'water_body_group': data.loc[idx, 'water_body_group'],
                                        'Site_name': data.loc[idx, 'Site_name'], 'OWT': scores.loc[idx, 'OWT'],
                                        'observed': y[idx], 'predicted': value})
        for idx in test_idx:
            split_rows.append({'target': target, 'GLORIA_ID': data.loc[idx, 'GLORIA_ID'],
                               'water_body_group': data.loc[idx, 'water_body_group'], 'fold': fold})
    print(f'Completed {target}: {len(selected_idx)} held-out predictions per model, {n_groups} groups', flush=True)
predictions = pd.DataFrame(prediction_rows)
folds = pd.DataFrame(fold_metric_rows)
split_table = pd.DataFrame(split_rows)
assert not predictions.duplicated(['target', 'model', 'GLORIA_ID']).any()
for (target, model), frame in predictions.groupby(['target', 'model']):
    assert len(frame) == int(candidate_masks[target].sum())
predictions.to_csv(OUT_DIR / 'out_of_fold_predictions.csv', index=False)
folds.to_csv(OUT_DIR / 'fold_metrics.csv', index=False)
split_table.to_csv(OUT_DIR / 'fold_assignments.csv', index=False)


# %% [markdown]
# ## 9. Evaluate the baseline
# 
# RMSE and MAE retain the target's units; smaller is better. Bias is prediction minus
# observation. Negative R² means errors exceed the pooled evaluation-mean reference;
# compare directly with DummyMean to assess the training-fold mean predictor.
# 
# Scatter and residual plots reveal systematic errors. The primary RMSE pools all
# observations; the mean of per-water-body RMSEs gives equal weight to each group.
# Fold variation is descriptive, not a confidence interval. Log error is a diagnostic,
# not the fitting objective. A good GLORIA score alone does not demonstrate transfer to HYPSTAR.

# %%
summary_rows, group_rows = [], []
for (target, model), frame in predictions.groupby(['target', 'model'], sort=False):
    group_errors = []
    for group, gf in frame.groupby('water_body_group'):
        gm = metrics(gf.observed, gf.predicted)
        group_errors.append(gm['RMSE'])
        group_rows.append({'target': target, 'model': model, 'water_body_group': group,
                           'n': len(gf), **gm})
    summary_rows.append({'target': target, 'model': model, 'n': len(frame),
                         'water_body_groups': frame.water_body_group.nunique(), 'units': TARGETS[target][1],
                         **metrics(frame.observed, frame.predicted),
                         'mean_group_RMSE': float(np.mean(group_errors))})
summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT_DIR / 'baseline_metrics.csv', index=False)
pd.DataFrame(group_rows).to_csv(OUT_DIR / 'per_water_body_metrics.csv', index=False)
print(summary[['target', 'model', 'n', 'water_body_groups', 'RMSE', 'MAE', 'R2']].round(3).to_string(index=False))
by_type = []
for keys, frame in predictions.groupby(['target', 'model', 'OWT']):
    by_type.append(dict(zip(['target', 'model', 'OWT'], keys), n=len(frame),
                        **metrics(frame.observed, frame.predicted)))
pd.DataFrame(by_type).to_csv(OUT_DIR / 'metrics_by_OWT.csv', index=False)
largest_errors = predictions[predictions.model == 'RF_TV'].copy()
largest_errors['absolute_error'] = (largest_errors.predicted-largest_errors.observed).abs()
largest_errors.sort_values('absolute_error', ascending=False).groupby('target', sort=False).head(10).to_csv(
    OUT_DIR / 'largest_RF_TV_errors.csv', index=False)

fig, axes = plt.subplots(2, 3, figsize=(12, 7.7), constrained_layout=True)
for col, (target, (title, unit)) in enumerate(TARGETS.items()):
    frame = predictions[(predictions.target == target) & (predictions.model == 'RF_TV')]
    row = summary[(summary.target == target) & (summary.model == 'RF_TV')].iloc[0]
    upper = max(frame.observed.max(), frame.predicted.max()) * 1.03
    for owt in TV:
        part = frame[frame.OWT == owt]
        axes[0, col].scatter(part.observed, part.predicted, c=COLOURS[owt], s=19,
                              alpha=.65, edgecolor='none', label=owt)
        axes[1, col].scatter(part.observed, part.predicted-part.observed, c=COLOURS[owt],
                              s=19, alpha=.65, edgecolor='none')
    axes[0, col].plot([0, upper], [0, upper], '--', color='#44515c', lw=1)
    axes[0, col].set(xlabel=f'Measured ({unit})', ylabel=f'Predicted ({unit})', xlim=(0, upper),
                      ylim=(0, upper), title=f'{title}\nn={len(frame)}; RMSE={row.RMSE:.2f}; R²={row.R2:.2f}')
    axes[1, col].axhline(0, color='#44515c', ls='--', lw=1)
    axes[1, col].set(xlabel=f'Measured ({unit})', ylabel='Prediction − measurement',
                      title='Residuals on held-out water bodies')
axes[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle('Random Forest — 400–800 nm\nFive-fold grouped out-of-fold predictions; Turbid + VeryTurbid', fontsize=14)
save_plot(fig, '07_predictions_and_residuals.png')

models = ['DummyMean', 'RF_TV'] + (['RF_AllOWT'] if RUN_ALL_OWT_COMPARISON else [])
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
for ax, target in zip(axes, TARGETS):
    part = summary[summary.target == target].set_index('model').loc[models]
    ax.bar(models, part.RMSE, color=['#909ba5', '#528b92', '#89b8a6'][:len(models)])
    ax.tick_params(axis='x', rotation=25)
    ax.set(title=TARGETS[target][0], ylabel='OOF RMSE (' + TARGETS[target][1] + ')')
fig.suptitle('Models evaluated on the same held-out Turbid/VeryTurbid observations', fontsize=13)
save_plot(fig, '08_baseline_comparison.png')


# %% [markdown]
# ## 10. Save final source models
# 
# After evaluating, fit a fresh RF_TV for each target on all its eligible source rows.
# Save the estimator, units, wavelength order, OWT references and software versions.
# This final fit does not produce another test score. These are GLORIA source models;
# local HYPSTAR validation is still needed. Load joblib files only from trusted sources.

# %%
model_dir = OUT_DIR / 'models'
model_dir.mkdir(exist_ok=True)
artifacts = []
for target in TARGETS:
    idx = np.flatnonzero(candidate_masks[target])
    assert not data.loc[idx, 'protected_from_fitting'].any()
    estimator = new_rf().fit(X_features[idx], data.loc[idx, target].to_numpy(float))
    info = {'estimator': estimator, 'feature_columns': FEATURE_COLS,
            'feature_wavelengths_nm': FEATURE_WL.tolist(), 'input_units': 'Rrs sr^-1',
            'owt_range_nm': [400, 800], 'owt_wavelengths_nm': WAVELENGTHS.tolist(),
            'target': target, 'target_units': TARGETS[target][1], 'target_transform': 'none',
            'trained_owt': TV, 'reference_sha256': sha256(ref_path),
            'reference_curves_R': reference_R, 'n_training': len(idx),
            'excluded_water_body_groups': sorted(protected_groups),
            'numpy_version': np.__version__, 'sklearn_version': sklearn.__version__,
            'qc_policy': 'Flagged=0; complete nonconstant 400–800 nm; no negative values in that range'}
    path = model_dir / f'RF_TV_400_800_{target}.joblib'
    joblib.dump(info, path, compress=3)
    artifacts.append({'path': str(path), 'sha256': sha256(path), 'n_training': len(idx)})
manifest = {'input_files': {k: {'name': p.name, 'sha256': sha256(p)} for k, p in input_paths.items()},
            'reference': {'name': ref_path.name, 'sha256': sha256(ref_path), 'assumed_unit': 'R'},
            'owt_range_nm': [400, 800], 'owt_wavelengths_nm': WAVELENGTHS.tolist(),
            'feature_wavelengths_nm': FEATURE_WL.tolist(),
            'classification_formula': '10 * (signed Pearson SCS + (1 - 2*acos(cosine)/pi)/2)',
            'spectral_processing_range_nm': [400, 800], 'duplicate_detection_range_nm': [400, 800],
            'RF_parameters': new_rf().get_params(), 'folds': N_SPLITS,
            'split': 'GroupKFold by reviewed metadata water-body groups',
            'seed': SEED, 'no_hyperparameter_search': True, 'target_transform': 'none',
            'vortsjarv_excluded_from_fitting_and_cv': True,
            'versions': {'python': sys.version.split()[0], 'numpy': np.__version__,
                         'pandas': pd.__version__, 'sklearn': sklearn.__version__,
                         'matplotlib': mpl.__version__, 'joblib': joblib.__version__},
            'models': artifacts}
(OUT_DIR / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print('Saved', len(artifacts), 'final source models. All spectral processing uses 400–800 nm.')


# %% [markdown]
# ## 11. View the complete workflow
# 
# This overview connects data coverage, the assigned spectral shapes, observation
# selection and the actual held-out predictions. It is generated from this run's results.

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
axes[0, 0].plot(WAVELENGTHS, np.isfinite(X_Rrs).mean(axis=0)*100, color='#325b76', lw=2)
axes[0, 0].set(title='1. Inspect spectral coverage', xlabel='Wavelength (nm)',
                ylabel='Finite observations (%)', xlim=(400, 800), ylim=(0, 105))
axes[0, 0].text(.04, .08, f'{len(data):,} spectra; 401 wavelength columns\n'
                f'{np.isfinite(X_Rrs).all(axis=1).sum():,} complete over 400–800 nm',
                transform=axes[0, 0].transAxes, bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .9})
for owt in OWT_NAMES:
    values = X_Rrs[scores.OWT.eq(owt)]
    values = values[np.max(values, axis=1) > 0]
    scaled = values / np.max(values, axis=1, keepdims=True)
    axes[0, 1].plot(WAVELENGTHS, np.median(scaled, axis=0), color=COLOURS[owt], label=owt, lw=1.8)
axes[0, 1].set(title='2. Assign OWT to individual spectra', xlabel='Wavelength (nm)',
                ylabel='Median normalised shape', xlim=(400, 800))
axes[0, 1].legend(frameon=False, fontsize=8, ncol=2)
frame = funnels[funnels.target == 'Chla'].iloc[[0, 1, 2, 3, 4, 5, 7]]
labels = ['All observations', 'Complete spectrum', 'Turbid / VeryTurbid', 'No recorded QC flags',
          'Nonnegative Rrs', 'Võrtsjärv excluded', 'Measured Chla']
axes[1, 0].barh(range(len(frame)), frame.n, color='#578f94')
axes[1, 0].set_yticks(range(len(frame)), labels)
axes[1, 0].invert_yaxis()
for i, n in enumerate(frame.n): axes[1, 0].text(n+80, i, f'{n:,}', va='center', fontsize=9)
axes[1, 0].set(title='3. Select chlorophyll observations', xlabel='Observations remaining', xlim=(0, len(data)*1.15))
frame = predictions[(predictions.target == 'Chla') & (predictions.model == 'RF_TV')]
row = summary[(summary.target == 'Chla') & (summary.model == 'RF_TV')].iloc[0]
dummy = summary[(summary.target == 'Chla') & (summary.model == 'DummyMean')].iloc[0]
for owt in TV:
    part = frame[frame.OWT == owt]
    axes[1, 1].scatter(part.observed, part.predicted, color=COLOURS[owt], label=owt,
                        s=24, alpha=.7, edgecolor='none')
upper = max(frame.observed.max(), frame.predicted.max())*1.06
axes[1, 1].plot([0, upper], [0, upper], '--', color='#47505a', lw=1)
axes[1, 1].set(title='4. Evaluate on held-out water bodies', xlabel='Measured Chla (mg m⁻³)',
                ylabel='Predicted Chla (mg m⁻³)', xlim=(0, upper), ylim=(0, upper))
axes[1, 1].text(.04, .96, f'n={int(row.n)}; groups={int(row.water_body_groups)}\n'
                f'RF RMSE={row.RMSE:.2f}; R²={row.R2:.2f}\nDummy RMSE={dummy.RMSE:.2f}',
                va='top', transform=axes[1, 1].transAxes, fontsize=9,
                bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .85})
axes[1, 1].legend(frameon=False, loc='lower right', fontsize=8)
fig.suptitle('GLORIA → optical water types → baseline model\n400–800 nm throughout; five-fold grouped validation', fontsize=15)
save_plot(fig, 'GLORIA_workflow_overview.png')


# %% [markdown]
# ## 12. Later application to HYPSTAR
# 
# 1. Confirm whether the HYPSTAR values are R or Rrs. Convert R/π to Rrs when appropriate.
# 2. Prepare the same complete 400–800 nm grid. Interpolate valid, sufficiently resolved
#    native measurements when necessary; never extrapolate missing ends or fill large gaps.
# 3. Apply the same five references and OWT calculation. Use the saved 81 Rrs input wavelengths
#    in their saved order for these Turbid/VeryTurbid models.
# 4. Match spectra to actual independent laboratory sampling times using a documented
#    tolerance. Noon observations are not automatically valid matchups. Formula-derived
#    concentrations cannot serve as independent measured validation truth.
# 5. Evaluate on untouched dates/years. If adapting with local labels, retain separate local
#    evaluation data. Keep CDOM wavelengths consistent: aCDOM440 differs from aCDOM420.
# 
# In these GLORIA files, the 16 historical Võrtsjärv rows contain no `Chla` values; 15 have
# `Chla_plus_phaeo`, TSS and aCDOM440. Chlorophyll plus pheophytin is not substituted for Chla.
# Broad GLORIA training covers methods, locations and concentration ranges unlike one lake;
# inspect target distributions and residuals before interpreting transfer performance.
# 
# ## References and provenance
# 
# - Lehmann et al. (2023), GLORIA, Scientific Data 10, 100:
#   https://doi.org/10.1038/s41597-023-01973-y
# - Uudeberg et al. (2019), OWT similarity method, Remote Sensing 11, 2297, Eq. 3:
#   https://doi.org/10.3390/rs11192297
# - Supplied `mudel_Ramses_koh.txt` and the numerical conventions in your
#   `Uudeberg_OWT_R_to_Python.ipynb`; here explicitly adapted to 400–800 nm.
# - GroupKFold: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
# - RF: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html