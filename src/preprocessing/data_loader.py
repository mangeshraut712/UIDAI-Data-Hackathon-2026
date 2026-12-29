"""
Data preprocessing utilities for UIDAI Hackathon
"""
from decimal import Decimal
from fractions import Fraction

import pandas as pd
from pandas.io.parsers import TextFileReader
import numpy as np
import re
from pathlib import Path
from typing import Dict, List, Union
import warnings
warnings.filterwarnings('ignore')


# State aliases -> canonical names. Matched case-insensitively via
# UPPER_STATE_MAPPING, so an alias only needs to be listed in one casing.
STATE_MAPPING = {
    # West Bengal variations (including typos)
    'WESTBENGAL': 'West Bengal',
    'Westbengal': 'West Bengal',
    'WEST BENGAL': 'West Bengal',
    'westbengal': 'West Bengal',
    'West Bangal': 'West Bengal',  # Typo
    'west bengal': 'West Bengal',
    'West  Bengal': 'West Bengal',  # Double space
    
    # Odisha variations
    'ODISHA': 'Odisha',
    'Orissa': 'Odisha',
    'ORISSA': 'Odisha',
    'odisha': 'Odisha',
    
    # Andhra Pradesh variations
    'ANDHRA PRADESH': 'Andhra Pradesh',
    'andhra pradesh': 'Andhra Pradesh',
    'Andhra pradesh': 'Andhra Pradesh',
    'ANDHRAPRADESH': 'Andhra Pradesh',
    
    # Other common variations
    'MAHARASHTRA': 'Maharashtra',
    'maharashtra': 'Maharashtra',
    'KARNATAKA': 'Karnataka',
    'karnataka': 'Karnataka',
    'TAMIL NADU': 'Tamil Nadu',
    'TAMILNADU': 'Tamil Nadu',
    'tamil nadu': 'Tamil Nadu',
    'TELANGANA': 'Telangana',
    'telangana': 'Telangana',
    'KERALA': 'Kerala',
    'kerala': 'Kerala',
    'UTTAR PRADESH': 'Uttar Pradesh',
    'UTTARPRADESH': 'Uttar Pradesh',
    'uttar pradesh': 'Uttar Pradesh',
    'MADHYA PRADESH': 'Madhya Pradesh',
    'MADHYAPRADESH': 'Madhya Pradesh',
    'madhya pradesh': 'Madhya Pradesh',
    'RAJASTHAN': 'Rajasthan',
    'rajasthan': 'Rajasthan',
    'GUJARAT': 'Gujarat',
    'gujarat': 'Gujarat',
    'BIHAR': 'Bihar',
    'bihar': 'Bihar',
    'JHARKHAND': 'Jharkhand',
    'jharkhand': 'Jharkhand',
    'CHHATTISGARH': 'Chhattisgarh',
    'CHATTISGARH': 'Chhattisgarh',
    'chhattisgarh': 'Chhattisgarh',
    'PUNJAB': 'Punjab',
    'punjab': 'Punjab',
    'HARYANA': 'Haryana',
    'haryana': 'Haryana',
    'HIMACHAL PRADESH': 'Himachal Pradesh',
    'himachal pradesh': 'Himachal Pradesh',
    'UTTARAKHAND': 'Uttarakhand',
    'UTTARANCHAL': 'Uttarakhand',
    'uttarakhand': 'Uttarakhand',
    'JAMMU AND KASHMIR': 'Jammu And Kashmir',
    'JAMMU & KASHMIR': 'Jammu And Kashmir',
    'jammu and kashmir': 'Jammu And Kashmir',
    'GOA': 'Goa',
    'goa': 'Goa',
    'ASSAM': 'Assam',
    'assam': 'Assam',
    'TRIPURA': 'Tripura',
    'tripura': 'Tripura',
    'MEGHALAYA': 'Meghalaya',
    'meghalaya': 'Meghalaya',
    'MANIPUR': 'Manipur',
    'manipur': 'Manipur',
    'NAGALAND': 'Nagaland',
    'nagaland': 'Nagaland',
    'MIZORAM': 'Mizoram',
    'mizoram': 'Mizoram',
    'ARUNACHAL PRADESH': 'Arunachal Pradesh',
    'arunachal pradesh': 'Arunachal Pradesh',
    'SIKKIM': 'Sikkim',
    'sikkim': 'Sikkim',
    'DELHI': 'Delhi',
    'delhi': 'Delhi',
    'NCT OF DELHI': 'Delhi',
    'NCT Delhi': 'Delhi',
    'CHANDIGARH': 'Chandigarh',
    'chandigarh': 'Chandigarh',
    'PUDUCHERRY': 'Puducherry',
    'PONDICHERRY': 'Puducherry',
    'puducherry': 'Puducherry',
    'ANDAMAN AND NICOBAR': 'Andaman And Nicobar Islands',
    'ANDAMAN & NICOBAR': 'Andaman And Nicobar Islands',
    'ANDAMAN AND NICOBAR ISLANDS': 'Andaman And Nicobar Islands',
    'LAKSHADWEEP': 'Lakshadweep',
    'lakshadweep': 'Lakshadweep',
    'LADAKH': 'Ladakh',
    'ladakh': 'Ladakh',
    'DADRA AND NAGAR HAVELI': 'Dadra And Nagar Haveli',
    'DAMAN AND DIU': 'Daman And Diu',
    'DAMAN & DIU': 'Daman And Diu',
    'Dadra and Nagar Haveli and Daman and Diu': 'Dadra And Nagar Haveli And Daman And Diu',
}

# Invalid entries to filter out (numeric codes, missing sentinels, etc.)
INVALID_STATES = {
    '100000', '0', 'NA', 'N/A', 'NONE', 'NULL', 'NAN', '<NA>', '',
}

# Same mapping keyed by upper case, built once at import.
UPPER_STATE_MAPPING = {k.upper(): v for k, v in STATE_MAPPING.items()}


def _alias_key(names: pd.Series) -> pd.Series:
    """Upper-case alias key; "&" is spelled "AND", so "&", "and" and "AND" all fold alike."""
    return names.str.upper().str.replace(r'\s*&\s*', ' AND ', regex=True)


# UPPER_STATE_MAPPING with "&" spelled "AND", so "Andaman & Nicobar Islands"
# and "ANDAMAN AND NICOBAR ISLANDS" resolve to the same canonical state.
AMPERSAND_FOLDED_STATE_MAPPING = dict(
    zip(_alias_key(pd.Series(list(UPPER_STATE_MAPPING))), UPPER_STATE_MAPPING.values())
)


def load_data(
    filepath: Union[str, Path], **kwargs
) -> Union[pd.DataFrame, Dict[Union[str, int], pd.DataFrame], TextFileReader]:
    """
    Load data from various formats with error handling
    
    Args:
        filepath: Path to data file (str or Path). The suffix is matched
            case-insensitively (.csv, .xls, .xlsx, .parquet).
        **kwargs: Additional arguments for pandas read functions
        
    Returns:
        A DataFrame for ordinary reads. Excel reads with sheet_name=None
        or a list return a dictionary of DataFrames keyed by sheet name
        or index, in the order returned by pandas. CSV reads with chunksize or
        iterator=True return an unconsumed TextFileReader. Use it as
        a context manager so the file closes even on an early exit::

            with load_data(path, chunksize=10000) as batches:
                for batch in batches:
                    print(len(batch))
    """
    path = Path(filepath)
    suffix = path.suffix.lower()
    try:
        if suffix == '.csv':
            df = pd.read_csv(path, **kwargs)
            if isinstance(df, TextFileReader):
                print(f" Opened CSV reader for {path}")
                return df
        elif suffix in {'.xls', '.xlsx'}:
            df = pd.read_excel(path, **kwargs)
            if isinstance(df, dict):
                unit = "sheet" if len(df) == 1 else "sheets"
                print(f" Loaded {len(df)} {unit} from {path}")
                return df
        elif suffix == '.parquet':
            df = pd.read_parquet(path, **kwargs)
        else:
            raise ValueError(f"Unsupported file format: {path}")
        
        print(f" Loaded {len(df):,} rows and {len(df.columns)} columns from {path}")
        return df
    except Exception as e:
        print(f" Error loading {path}: {e}")
        raise


def data_quality_report(df: pd.DataFrame, name: str = "Dataset") -> Dict:
    """
    Generate comprehensive data quality report
    
    Args:
        df: Input dataframe
        name: Dataset name for reporting
        
    Returns:
        Dict: Quality metrics
    """
    report = {
        'name': name,
        'rows': len(df),
        'columns': len(df.columns),
        'memory_mb': df.memory_usage(deep=True).sum() / 1024**2,
        'missing_cells': df.isna().sum().sum(),
        'missing_percent': (
            0.0
            if len(df) == 0 or len(df.columns) == 0
            else (df.isna().sum().sum() / (len(df) * len(df.columns))) * 100
        ),
        'duplicates': df.duplicated().sum(),
        # pandas includes timedeltas in np.number and separates timezone-aware
        # timestamps from naive ones. Use dtype kinds for both storage backends.
        'numeric_columns': sum(
            pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
            for dtype in df.dtypes
        ),
        # pandas 3's string selector misses ArrowDtype text from dtype_backend="pyarrow".
        'categorical_columns': sum(
            pd.api.types.is_string_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype)
            for dtype in df.dtypes
        ),
        'datetime_columns': sum(dtype.kind == 'M' for dtype in df.dtypes),
        'timedelta_columns': sum(dtype.kind == 'm' for dtype in df.dtypes),
    }
    
    print(f"\n{'='*60}")
    print(f"DATA QUALITY REPORT: {name}")
    print(f"{'='*60}")
    print(f"Rows: {report['rows']:,}")
    print(f"Columns: {report['columns']}")
    print(f"Memory: {report['memory_mb']:.2f} MB")
    print(f"Missing cells: {report['missing_cells']:,} ({report['missing_percent']:.2f}%)")
    print(f"Duplicates: {report['duplicates']:,}")
    print(f"Numeric columns: {report['numeric_columns']}")
    print(f"Categorical columns: {report['categorical_columns']}")
    print(f"Datetime columns: {report['datetime_columns']}")
    print(f"Timedelta columns: {report['timedelta_columns']}")
    print(f"{'='*60}\n")
    
    return report


def _unique_column_names(names: List[str]) -> List[str]:
    """Return cleaned names, suffixing later copies of a repeated slug.

    Generated suffixes must also stay unique against names that already
    slug to the same string (e.g. 'a' + 'A' would otherwise both collide
    with a later column literally named 'a_2').
    """
    used: dict[str, int] = {}
    taken: set[str] = set()
    unique: List[str] = []
    for raw in names:
        slug = (
            str(raw)
            .lower()
            .replace(' ', '_')
            .replace('-', '_')
        )
        slug = re.sub(r'[^a-z0-9_]', '', slug).strip('_')
        slug = re.sub(r'_+', '_', slug) or 'column'
        count = used.get(slug, 0) + 1
        name = slug if count == 1 else f'{slug}_{count}'
        while name in taken:
            count += 1
            name = f'{slug}_{count}'
        used[slug] = count
        taken.add(name)
        unique.append(name)
    return unique


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names (lowercase, replace spaces with underscores)
    
    Args:
        df: Input dataframe
        
    Returns:
        pd.DataFrame: A copy with cleaned, unique column names
    """
    out = df.copy()
    out.columns = _unique_column_names(list(out.columns))
    return out


def _fill_integer_median(values: pd.Series) -> pd.Series:
    """Fill gaps without rounding the median or changing observed integers."""
    observed = values.dropna().to_numpy()
    left, right = (len(observed) - 1) // 2, len(observed) // 2
    middle = np.partition(observed, (left, right))
    # Python integers avoid overflow when adding the two middle values.
    total = int(middle[left]) + int(middle[right])
    if total % 2 == 0:
        return values.fillna(total // 2)

    # Float64 represents integers exactly up to 2**53. For a half-integer
    # median its odd numerator must fit that range before division by two.
    limit = 2**53
    if abs(total) < limit and int(observed.min()) >= -limit and int(observed.max()) <= limit:
        return values.astype("Float64").fillna(total / 2)

    # A float column would lose precision for large integers or half-integers.
    result = values.astype(object)
    result.loc[values.isna()] = Fraction(total, 2)
    return result


def handle_missing_values(df: pd.DataFrame, strategy: str = 'report') -> pd.DataFrame:
    """
    Handle missing values independently by position, including repeated column labels.

    fill_zero fills only numeric dtypes. Object columns, even when they
    contain numbers, are left unchanged. Unknown labels, flags, dates and
    durations stay missing.

    For nullable integer columns, fill_median keeps the integer dtype for
    whole medians. Fractional medians use Float64 when exact, otherwise
    an object column with a Fraction for each imputed value.
    
    Args:
        df: Input dataframe
        strategy: 'report', 'drop', 'fill_zero', 'fill_median', 'fill_mode'
        
    Returns:
        pd.DataFrame: Processed dataframe
    """
    if strategy == 'report':
        missing = df.isna().sum()
        if missing.sum() > 0:
            print("\nMissing Values Report:")
            print(missing[missing > 0].sort_values(ascending=False))
        return df
    
    elif strategy == 'drop':
        return df.dropna()
    
    elif strategy == 'fill_zero':
        out = df.copy()
        for position, dtype in enumerate(df.dtypes):
            if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
                out.isetitem(position, df.iloc[:, position].fillna(0))
        return out
    
    elif strategy == 'fill_median':
        out = df.copy()
        # Preserve pandas' numeric selection even when labels are shared
        # between numeric and non-numeric columns.
        indexed = df.copy(deep=False)
        indexed.columns = range(df.shape[1])
        for position, values in indexed.select_dtypes(include=[np.number]).items():
            if values.count() in (0, len(values)):
                continue
            if pd.api.types.is_integer_dtype(values.dtype):
                out.isetitem(position, _fill_integer_median(values))
            else:
                median = values.median()
                if not pd.isna(median):
                    out.isetitem(position, values.fillna(median))
        return out
    
    elif strategy == 'fill_mode':
        out = df.copy()
        for position, (_, values) in enumerate(df.items()):
            if values.isna().any():
                mode = values.mode()
                if not mode.empty:
                    out.isetitem(position, values.fillna(mode.iloc[0]))
        return out

    raise ValueError(
        f"Unknown missing-value strategy {strategy!r}. "
        "Use 'report', 'drop', 'fill_zero', 'fill_median', or 'fill_mode'."
    )


def detect_outliers_iqr(df: pd.DataFrame, column: str, multiplier: float = 1.5) -> pd.Series:
    """
    Detect outliers using IQR method
    
    Args:
        df: Input dataframe
        column: Column name to check
        multiplier: IQR multiplier (default 1.5)
        
    Returns:
        pd.Series: Boolean series indicating outliers
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
    n_outliers = outliers.sum()
    
    if n_outliers > 0:
        print(f"\n{column}: Found {n_outliers:,} outliers ({n_outliers/len(df)*100:.2f}%)")
        print(f"  Lower bound: {lower_bound:,.2f}")
        print(f"  Upper bound: {upper_bound:,.2f}")
    
    return outliers


def normalize_state_names(df: pd.DataFrame, state_column: str = 'state') -> pd.DataFrame:
    """
    Normalize state names to fix inconsistencies like:
    - 'WESTBENGAL' -> 'West Bengal'
    - 'Westbengal' -> 'West Bengal'  
    - 'WEST BENGAL' -> 'West Bengal'
    - 'West Bangal' -> 'West Bengal' (typo fix)
    - 'andhra pradesh' -> 'Andhra Pradesh' (case fix)
    - Remove invalid numeric entries like '100000'
    
    Args:
        df: Input dataframe
        state_column: Name of state column (default 'state')
        
    Returns:
        pd.DataFrame: DataFrame with normalized state names
    """


    df = df.copy()
    if state_column not in df.columns:
        raise KeyError(f"state column not found: {state_column}")

    original_len = len(df)
    df = df[df[state_column].notna()].copy()

    # Convert state column to string for safety
    df[state_column] = df[state_column].astype(str)

    # Strip whitespace and normalize multiple spaces
    df[state_column] = df[state_column].str.strip()
    df[state_column] = df[state_column].str.replace(r'\s+', ' ', regex=True)

    # Filter out invalid entries (compare case-insensitively so "nan" cannot
    # survive and be title-cased into the fake state name "Nan")
    # A blank CSV cell can turn integer codes into floats such as 100000.0.
    # Reject numeric labels regardless of the dtype inferred for the column.
    labels = df[state_column]
    invalid = labels.str.upper().isin(INVALID_STATES)
    numeric = pd.to_numeric(labels, errors='coerce').notna()
    df = df.loc[~(invalid | numeric)].copy()

    filtered_count = original_len - len(df)
    
    if filtered_count > 0:
        print(f"    Filtered {filtered_count:,} rows with invalid state entries")
    
    # Apply state name mapping
    df[state_column] = df[state_column].replace(STATE_MAPPING)

    # Aliases are listed in a few fixed casings; match any other casing
    # (e.g. "Jammu & Kashmir") case-insensitively.
    df[state_column] = (
        _alias_key(df[state_column]).map(AMPERSAND_FOLDED_STATE_MAPPING).fillna(df[state_column])
    )
    
    # Title case for remaining states (basic normalization)
    # Only apply to all-caps entries that weren't in the mapping
    mask = df[state_column].str.isupper()
    df.loc[mask, state_column] = df.loc[mask, state_column].str.title()
    
    # Also fix all-lowercase entries
    mask_lower = df[state_column].str.islower()
    df.loc[mask_lower, state_column] = df.loc[mask_lower, state_column].str.title()
    
    return df


def create_age_groups(ages: pd.Series) -> pd.Series:
    """
    Create age group categories
    
    Args:
        ages: Series of ages
        
    Returns:
        pd.Series: Age group categories
    """
    # Right-closed bins: 65 must land in 65+, and ages over 100 must not be dropped.
    bins = [0, 5, 17, 25, 35, 45, 55, 64, float('inf')]
    labels = ['0-5', '6-17', '18-25', '26-35', '36-45', '46-55', '56-65', '65+']
    return pd.cut(ages, bins=bins, labels=labels, include_lowest=True)


def aggregate_by_time(df: pd.DataFrame, date_column: str, freq: str = 'ME') -> pd.DataFrame:
    """
    Aggregate by period, treating UIDAI DD-MM-YYYY dates as day-first.
    
    Args:
        df: Input dataframe
        date_column: Name of date column
        freq: Frequency ('D', 'W', 'ME', 'QE', 'YE'). The aliases 'M', 'Q',
            and 'Y' are accepted and mapped to the current pandas endings.
        
    Returns:
        pd.DataFrame: Row counts per period, with the period as the index
    """
    # Offset objects work on both pandas 2.1 and newer alias conventions.
    freq_map = {
        'M': pd.offsets.MonthEnd(), 'ME': pd.offsets.MonthEnd(),
        'Q': pd.offsets.QuarterEnd(startingMonth=12), 'QE': pd.offsets.QuarterEnd(startingMonth=12),
        'Y': pd.offsets.YearEnd(), 'YE': pd.offsets.YearEnd(),
    }
    grouped_freq = freq_map.get(freq, freq)
    work = df.copy()
    # Normalize only UIDAI date strings. A global dayfirst flag can also
    # reinterpret ISO dates, and the two formats can occur in the same column.
    dates = work[date_column]
    if isinstance(dates.dtype, pd.CategoricalDtype):
        dates = dates.astype(object)
    dates = dates.replace(
        r'^\s*(\d{1,2})-(\d{1,2})-(\d{4})([T ]\d.*)?\s*$', r'\3-\2-\1\4', regex=True
    )
    # Date-only and timestamp rows may coexist in either order.
    work[date_column] = pd.to_datetime(dates, format="mixed")
    return (
        work.groupby(pd.Grouper(key=date_column, freq=grouped_freq))
        .size()
        .rename('count')
        .to_frame()
    )


def _parquet_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Store exact half-integer medians as decimals without changing caller data."""
    out = df.copy(deep=False)
    for name in df.select_dtypes(include="object"):
        values = df[name]
        # Use pandas' compiled inference for ordinary label columns.
        if pd.api.types.infer_dtype(values, skipna=True) in {"string", "bytes", "integer", "empty"}:
            continue
        if not any(isinstance(v, Fraction) for v in values):
            continue
        # All-null chunks have no median and must remain null after concatenation.
        converted = []
        for row, value in values.items():
            if pd.api.types.is_scalar(value) and pd.isna(value):
                converted.append(None)
                continue
            if isinstance(value, (int, np.integer)):
                converted.append(Decimal(int(value)))
                continue
            # Smaller integer chunks use Float64 for exact half medians.
            if isinstance(value, (float, np.floating)) and abs(value) <= 2**53:
                numerator, denominator = value.as_integer_ratio()
                if denominator in (1, 2):
                    value = Fraction(numerator, denominator)
            if isinstance(value, Fraction) and value.denominator in (1, 2):
                # Construct directly to avoid decimal context rounding.
                converted.append(Decimal(f"{5 * value.numerator}e-1")
                                 if value.denominator == 2 else Decimal(value.numerator))
                continue
            raise ValueError(
                f"Unsupported value in column {name!r} at row {row!r}: "
                "expected integers or exact half-integer medians"
            )
        out[name] = converted
    return out


def save_processed_data(df: pd.DataFrame, filepath: Union[str, Path], format: str = 'parquet'):
    """
    Save processed data without a row-number column.

    A named DatetimeIndex, such as the period labels from aggregate_by_time,
    is saved as the first column. Rename it before saving if a data column
    already uses the same name. Other indexes are omitted.
    
    Args:
        df: DataFrame to save
        filepath: Output filepath (str or Path)
        format: 'parquet', 'csv', or 'excel' (matched case-insensitively)

    Parquet stores exact half-integer medians from nullable count columns
    as decimals. The input retains its original integer and Fraction values.
    """
    path = Path(filepath)
    kind = (format or '').strip().lower()
    try:
        if kind not in {'parquet', 'csv', 'excel'}:
            raise ValueError(f"Unsupported format: {format}")
        if isinstance(df.index, pd.DatetimeIndex) and df.index.name is not None:
            df = df.reset_index()
        if kind == 'parquet':
            _parquet_frame(df).to_parquet(path, index=False, compression='gzip')
        elif kind == 'csv':
            df.to_csv(path, index=False)
        else:
            df.to_excel(path, index=False)
        
        print(f" Saved {len(df):,} rows to {path}")
    except Exception as e:
        print(f" Error saving to {path}: {e}")
        raise


if __name__ == "__main__":
    print("Data preprocessing utilities loaded successfully!")
    print("\nAvailable functions:")
    print("  - load_data()")
    print("  - data_quality_report()")
    print("  - clean_column_names()")
    print("  - handle_missing_values()")
    print("  - detect_outliers_iqr()")
    print("  - normalize_state_names()  # NEW: Fix duplicate state names")
    print("  - create_age_groups()")
    print("  - aggregate_by_time()")
    print("  - save_processed_data()")

