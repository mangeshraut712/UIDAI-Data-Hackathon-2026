"""
Comprehensive Analysis Script for UIDAI Data Hackathon 2026
Author: Mangesh Raut
Goal: First Prize - INR2,00,000

This script performs deep analysis to uncover winning insights:
1. Complete data integration from all chunks
2. Temporal trend analysis
3. Geographic pattern detection
4. Demographic insights
5. Anomaly detection
6. Predictive analytics
"""

import numpy as np
import pandas as pd
from decimal import Decimal, InvalidOperation
from pathlib import Path
import sys
import warnings

warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.visualization.dataset_coverage import district_totals, observed_districts, observed_states

# Import preprocessing utilities
try:
    from src.preprocessing.data_loader import normalize_state_names
except ImportError:
    from preprocessing.data_loader import normalize_state_names

MAX_COUNT = int(np.iinfo(np.int64).max)


def _parse_count(raw):
    """Avoid float rounding for integer-valued decimal and scientific notation."""
    if raw.isascii() and raw.isdigit():
        value = int(raw)
    else:
        try:
            value = Decimal(raw)
        except InvalidOperation as exc:
            raise ValueError("invalid count") from exc
        if not value.is_finite() or value != value.to_integral_value():
            raise ValueError("expected a whole count")
    if value < 0:
        raise ValueError("negative count")
    if value > MAX_COUNT:
        raise ValueError("count exceeds int64")
    return int(value)


class UIDAIAnalyzer:
    """Main analysis class for UIDAI hackathon"""
    
    def __init__(self, base_dir='.'):
        self.base_dir = Path(base_dir)
        self.data = {}
        self.insights = []
        
    def load_all_datasets(self):
        """Load and combine all dataset chunks with optimized performance"""
        print("="*80)
        print("LOADING UIDAI DATASETS (OPTIMIZED)")
        print("="*80)

        age_fields = {
            'enrolment': ['age_0_5', 'age_5_17', 'age_18_greater'],
            'demographic': ['demo_age_5_17', 'demo_age_17_'],
            'biometric': ['bio_age_5_17', 'bio_age_17_'],
        }
        datasets = {}
        for name, fields in age_fields.items():
            print(f"\n Loading {name.title()} Data...")
            directory = self.base_dir / 'data' / 'raw' / f'api_data_aadhar_{name}'
            dtypes = {'state': 'category', 'district': 'category', 'pincode': 'string'}
            dtypes.update(dict.fromkeys(fields, 'string'))
            chunks = []
            total = 0
            files = sorted(directory.glob('*.csv'))
            if not files:
                raise ValueError(f"{directory.name}: no CSV files found")
            for file in files:
                source = f"{directory.name}/{file.name}"
                required = ['date', *dtypes]
                # Read the header as data before pandas renames duplicate columns.
                # A literal suffix such as ".1" is valid extra metadata.
                try:
                    header = pd.read_csv(
                        file, header=None, nrows=1, dtype=str, na_filter=False
                    ).iloc[0].tolist()
                except ValueError as error:
                    raise ValueError(f"{source}: {error}") from error
                duplicates = [field for field in required if header.count(field) > 1]
                if duplicates:
                    raise ValueError(f"{source}: duplicate required columns {duplicates}")
                # Project only after parsing: usecols can discard an extra count.
                try:
                    df = pd.read_csv(file, dtype=dtypes)
                except ValueError as error:
                    raise ValueError(f"{source}: {error}") from error
                if not isinstance(df.index, pd.RangeIndex):
                    raise ValueError(f"{source}: more fields than headers")
                missing = set(required).difference(df.columns)
                if missing:
                    raise ValueError(f"{source}: missing columns {sorted(missing)}")
                # A valid header-only chunk must not change other chunks' dtypes.
                if df.empty:
                    continue
                df = df.loc[:, required]
                # Padding in CSV labels must not split a district across chunks.
                df['district'] = df['district'].astype('string').str.strip().astype('category')
                # Daily grouping silently excludes NaT even when totals include the row.
                dates = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
                if dates.isna().any():
                    raise ValueError(f"{source}: missing or invalid date (expected DD-MM-YYYY)")
                df['date'] = dates
                # Parse before narrowing: a float intermediate can round a
                # fractional identifier onto a different, valid pincode.
                if df['pincode'].isna().any():
                    raise ValueError(f"{source}: missing pincode")
                try:
                    codes = df['pincode'].map(_parse_count)
                except ValueError as error:
                    raise ValueError(f"{source}: expected a nonnegative whole pincode") from error
                if codes.max() > np.iinfo(np.int32).max:
                    raise ValueError(f"{source}: out-of-range pincode")
                df['pincode'] = codes.astype('int32')
                for field in fields:
                    if df[field].isna().any():
                        raise ValueError(f"{source}: missing count in {field}")
                    try:
                        df[field] = df[field].map(_parse_count).astype('int64')
                    except ValueError as error:
                        raise ValueError(f"{source}: {error} in {field}") from error
                    # Python integers keep the check itself from overflowing.
                    total += sum(map(int, df[field]))
                    if total > MAX_COUNT:
                        raise ValueError(f"{source}: total exceeds int64 in {field}")
                # Preserve the compact storage for ordinary counts while
                # allowing downstream age-group sums to fit their dtype.
                if all(df[field].max() <= np.iinfo(np.int32).max // len(fields) for field in fields):
                    df = df.astype(dict.fromkeys(fields, 'int32'))
                chunks.append(df)
                print(f"   Loaded {file.name}: {len(df):,} rows")
            if not chunks:
                raise ValueError(f"{directory.name}: no data rows across CSV chunks")
            datasets[name] = pd.concat(chunks, ignore_index=True)
            print(f"\n Total {name.title()} Records: {len(datasets[name]):,}")

        # Data Quality: Normalize state names (fix duplicates like WESTBENGAL/West Bengal)
        print("\n Normalizing state names...")
        for key in datasets:
            datasets[key] = normalize_state_names(datasets[key], 'state')
            if datasets[key].empty:
                raise ValueError(f"api_data_aadhar_{key}: no rows remain after filtering invalid states")
            print(f"    {key}: {datasets[key]['state'].nunique()} unique states after normalization")

        # Memory optimization
        for key in datasets:
            datasets[key] = datasets[key].copy()  # Ensure contiguous memory

        self.data = datasets
        print(f"\n{'='*80}")
        print(" ALL DATASETS LOADED AND CLEANED SUCCESSFULLY")
        print(f"{'='*80}\n")

        return self.data
    
    def basic_statistics(self):
        """Generate basic statistics for all datasets"""
        print("\n" + "="*80)
        print("BASIC STATISTICS")
        print("="*80)
        
        stats = {}
        
        for name, df in self.data.items():
            print(f"\n {name.upper()} DATASET:")
            print(f"   Rows: {len(df):,}")
            print(f"   Columns: {len(df.columns)}")
            print(f"   Date Range: {df['date'].min().strftime('%d-%m-%Y')} to {df['date'].max().strftime('%d-%m-%Y')}")
            state_count = len(observed_states(df))
            print(f"   States: {state_count}")
            district_count = len(observed_districts(df))
            print(f"   Districts: {district_count}")
            print(f"   Pincodes: {df['pincode'].nunique()}")
            
            stats[name] = {
                'rows': len(df),
                'date_range': (df['date'].min(), df['date'].max()),
                'states': state_count,
                'districts': district_count,
                'pincodes': df['pincode'].nunique()
            }
            
        return stats
    
    def temporal_analysis(self):
        """Analyze temporal trends"""
        print("\n" + "="*80)
        print("TEMPORAL TREND ANALYSIS")
        print("="*80)
        
        insights = {}
        
        # Enrolment Trends
        print("\n ENROLMENT TRENDS:")
        df_enrol = self.data['enrolment'].copy()
        df_enrol['total_enrolments'] = df_enrol['age_0_5'] + df_enrol['age_5_17'] + df_enrol['age_18_greater']
        
        daily_enrol = df_enrol.groupby(df_enrol['date'].dt.normalize())['total_enrolments'].sum().sort_index()
        print(f"   Peak Day: {daily_enrol.idxmax().strftime('%d-%m-%Y')} ({daily_enrol.max():,} enrolments)")
        print(f"   Lowest Day: {daily_enrol.idxmin().strftime('%d-%m-%Y')} ({daily_enrol.min():,} enrolments)")
        print(f"   Average Daily: {daily_enrol.mean():,.0f} enrolments")
        
        # Compare daily volumes even when weekdays have unequal coverage.
        weekday_pattern = daily_enrol.groupby(daily_enrol.index.day_of_week).mean()
        names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        high, low = weekday_pattern.max(), weekday_pattern.min()
        busiest = [names[i] for i in weekday_pattern.index[weekday_pattern == high]]
        slowest = [names[i] for i in weekday_pattern.index[weekday_pattern == low]]
        if len(weekday_pattern) == 1:
            print(f"   Only {busiest[0]} observed ({high:,.2f} per observed day)")
        elif high == low:
            print(f"   No difference across observed weekdays ({high:,.2f} per observed day)")
        else:
            for rank, days, mean in [("Busiest", busiest, high), ("Slowest", slowest, low)]:
                unit = "Day" if len(days) == 1 else "Days"
                print(f"   {rank} {unit} of Week: {', '.join(days)} ({mean:,.2f} per observed day)")

        insights['enrolment'] = {
            'peak_day': daily_enrol.idxmax(),
            'peak_value': daily_enrol.max(),
            'avg_daily': daily_enrol.mean(),
            # Preserve the original alphabetical tie-break for singular callers.
            'busiest_weekday': min(busiest),
            'busiest_weekdays': busiest,
        }
        
        # Demographic Update Trends
        print("\n DEMOGRAPHIC UPDATE TRENDS:")
        df_demo = self.data['demographic'].copy()
        df_demo['total_updates'] = df_demo['demo_age_5_17'] + df_demo['demo_age_17_']
        
        daily_demo = df_demo.groupby(df_demo['date'].dt.normalize())['total_updates'].sum().sort_index()
        print(f"   Peak Day: {daily_demo.idxmax().strftime('%d-%m-%Y')} ({daily_demo.max():,} updates)")
        print(f"   Average Daily: {daily_demo.mean():,.0f} updates")
        
        # Biometric Update Trends
        print("\n BIOMETRIC UPDATE TRENDS:")
        df_bio = self.data['biometric'].copy()
        df_bio['total_updates'] = df_bio['bio_age_5_17'] + df_bio['bio_age_17_']
        
        daily_bio = df_bio.groupby(df_bio['date'].dt.normalize())['total_updates'].sum().sort_index()
        print(f"   Peak Day: {daily_bio.idxmax().strftime('%d-%m-%Y')} ({daily_bio.max():,} updates)")
        print(f"   Average Daily: {daily_bio.mean():,.0f} updates")
        
        self.insights.append(
            self._count_ranges("Daily totals", daily_enrol, daily_demo, daily_bio)
        )
        
        return insights
    
    @staticmethod
    def _count_ranges(title, enrolment, demographic, biometric):
        def describe(values):
            if values.empty:
                return "unavailable"
            if len(values) == 1:
                return f"{values.iloc[0]:,} (one observation)"
            low, high = values.min(), values.max()
            if low == high:
                return f"{low:,} (no observed difference)"
            return f"{low:,} to {high:,}"

        return (
            f"{title} — enrolments {describe(enrolment)}, "
            f"demographic updates {describe(demographic)}, "
            f"biometric updates {describe(biometric)}"
        )

    def geographic_analysis(self):
        """Analyze geographic patterns"""
        print("\n" + "="*80)
        print("GEOGRAPHIC PATTERN ANALYSIS")
        print("="*80)
        
        # State-wise Enrolment
        print("\n  TOP 10 STATES BY ENROLMENT:")
        df_enrol = self.data['enrolment'].copy()
        df_enrol['total_enrolments'] = df_enrol['age_0_5'] + df_enrol['age_5_17'] + df_enrol['age_18_greater']
        
        all_enrol = df_enrol.groupby('state', observed=True)['total_enrolments'].sum()
        state_enrol = all_enrol.sort_values(ascending=False).head(10)
        for rank, (state, count) in enumerate(state_enrol.items(), 1):
            print(f"   {rank:2d}. {state:25s} {count:>12,} enrolments")
        
        # State-wise Updates
        print("\n  TOP 10 STATES BY DEMOGRAPHIC UPDATES:")
        df_demo = self.data['demographic'].copy()
        df_demo['total_updates'] = df_demo['demo_age_5_17'] + df_demo['demo_age_17_']
        
        all_demo = df_demo.groupby('state', observed=True)['total_updates'].sum()
        state_demo = all_demo.sort_values(ascending=False).head(10)
        for rank, (state, count) in enumerate(state_demo.items(), 1):
            print(f"   {rank:2d}. {state:25s} {count:>12,} updates")
        
        # State-wise Biometric Updates
        print("\n  TOP 10 STATES BY BIOMETRIC UPDATES:")
        df_bio = self.data['biometric'].copy()
        df_bio['total_updates'] = df_bio['bio_age_5_17'] + df_bio['bio_age_17_']
        
        all_bio = df_bio.groupby('state', observed=True)['total_updates'].sum()
        state_bio = all_bio.sort_values(ascending=False).head(10)
        for rank, (state, count) in enumerate(state_bio.items(), 1):
            print(f"   {rank:2d}. {state:25s} {count:>12,} updates")
        
        self.insights.append(
            self._count_ranges("State totals", all_enrol, all_demo, all_bio)
        )
        
        return {
            'top_enrolment_states': state_enrol,
            'top_demo_states': state_demo,
            'top_bio_states': state_bio
        }
    
    def demographic_insights(self):
        """Analyze age-wise patterns"""
        print("\n" + "="*80)
        print("DEMOGRAPHIC INSIGHTS")
        print("="*80)
        
        def share(count, total):
            return f"{count / total * 100:5.2f}%" if total else "unavailable"

        # Age distribution in Enrolment
        print("\n ENROLMENT BY AGE GROUP:")
        df_enrol = self.data['enrolment']
        
        age_0_5_total = df_enrol['age_0_5'].sum()
        age_5_17_total = df_enrol['age_5_17'].sum()
        age_18_plus_total = df_enrol['age_18_greater'].sum()
        total = age_0_5_total + age_5_17_total + age_18_plus_total
        
        print(f"   0-5 years:     {age_0_5_total:>12,} ({share(age_0_5_total, total)})")
        print(f"   5-17 years:    {age_5_17_total:>12,} ({share(age_5_17_total, total)})")
        print(f"   18+ years:     {age_18_plus_total:>12,} ({share(age_18_plus_total, total)})")
        
        # Update rates by age
        print("\n DEMOGRAPHIC UPDATES BY AGE GROUP:")
        df_demo = self.data['demographic']
        
        demo_5_17 = df_demo['demo_age_5_17'].sum()
        demo_18_plus = df_demo['demo_age_17_'].sum()
        demo_total = demo_5_17 + demo_18_plus
        
        print(f"   5-17 years:    {demo_5_17:>12,} ({share(demo_5_17, demo_total)})")
        print(f"   18+ years:     {demo_18_plus:>12,} ({share(demo_18_plus, demo_total)})")
        
        print("\n BIOMETRIC UPDATES BY AGE GROUP:")
        df_bio = self.data['biometric']
        
        bio_5_17 = df_bio['bio_age_5_17'].sum()
        bio_18_plus = df_bio['bio_age_17_'].sum()
        bio_total = bio_5_17 + bio_18_plus
        
        print(f"   5-17 years:    {bio_5_17:>12,} ({share(bio_5_17, bio_total)})")
        print(f"   18+ years:     {bio_18_plus:>12,} ({share(bio_18_plus, bio_total)})")
        
        # Calculate update rates
        print("\n UPDATE RATE ANALYSIS:")
        # This is a simplified calculation - in reality would need base population
        bio_to_demo_ratio = bio_total / demo_total if demo_total else None
        ratio_text = f"{bio_to_demo_ratio:.3f}" if demo_total else "unavailable"
        print(f"   Biometric to Demographic Update Ratio: {ratio_text}")
        
        def compare_counts(younger, older):
            counts = f"{younger:,} vs {older:,}"
            return counts + (" (no observed difference)" if younger == older else "")

        self.insights.append(
            "Updates by age (5–17 vs 18+) — "
            f"demographic {compare_counts(demo_5_17, demo_18_plus)}, "
            f"biometric {compare_counts(bio_5_17, bio_18_plus)}"
        )
        
        return {
            'enrolment_by_age': {
                '0-5': age_0_5_total,
                '5-17': age_5_17_total,
                '18+': age_18_plus_total
            },
            'bio_to_demo_ratio': bio_to_demo_ratio
        }
    
    def unique_insights(self):
        """Generate unique, winning insights"""
        print("\n" + "="*80)
        print(" UNIQUE INSIGHTS FOR FIRST PRIZE")
        print("="*80)
        
        df_enrol = self.data['enrolment'].copy()
        df_demo = self.data['demographic'].copy()
        df_bio = self.data['biometric'].copy()
        
        # Calculate totals
        df_enrol['total'] = df_enrol['age_0_5'] + df_enrol['age_5_17'] + df_enrol['age_18_greater']
        df_demo['total'] = df_demo['demo_age_5_17'] + df_demo['demo_age_17_']
        
        insights = []
        
        # Insight 1: Child Enrolment Priority
        print("\n INSIGHT 1: Early Childhood Enrolment Patterns")
        totals = df_enrol.groupby('state', observed=True)[['age_0_5', 'total']].sum()
        eligible = totals[totals['total'] > 0]
        child_percentage = (eligible['age_0_5'] / eligible['total'] * 100).nsmallest(10)

        if child_percentage.empty:
            message = "Child enrolment ranking unavailable (no positive enrolments)"
            print(message)
            insights.append(message)
        else:
            print("   States with LOWEST child (0-5) enrolment percentage:")
            for state, pct in child_percentage.items():
                print(f"      {state:25s} {pct:5.2f}%")
            insights.append(f"Target states with low child enrolment: {', '.join(child_percentage.index[:3])}")

        # Insight 2: Update to Enrolment Ratio
        print("\n INSIGHT 2: Update Activity vs Base Enrolment")
        updates = df_demo.groupby('state', observed=True)['total'].sum()
        common = updates.index.intersection(eligible.index)
        update_ratio = (updates.loc[common] / eligible.loc[common, 'total'] * 100).nlargest(10)

        if update_ratio.empty:
            message = "Update ranking unavailable (no shared states with positive enrolments)"
            print(message)
            insights.append(message)
        else:
            print("   States with HIGHEST demographic update activity:")
            for state, ratio in update_ratio.items():
                print(f"      {state:25s} {ratio:5.2f}% update rate")
            insights.append(f"High update activity states indicate: {', '.join(update_ratio.index[:3])}")
        
        # Aggregate updates cannot establish individual changes over time.
        child_updates = df_bio['bio_age_5_17'].sum()
        total_updates = child_updates + df_bio['bio_age_17_'].sum()
        share = f"{child_updates / total_updates:.2%}" if total_updates > 0 else "unavailable"
        biometric_insight = f"Share of biometric updates for ages 5-17: {share}"
        print("\n INSIGHT 3: Biometric Updates by Age")
        print(f"   {biometric_insight}")
        insights.append(biometric_insight)

        # Insight 4: District-level Hotspots
        print("\n INSIGHT 4: District Hotspots for Targeted Intervention")
        district_enrol = district_totals(df_enrol).sort_values(ascending=False).head(15)
        print("   Up to 15 observed districts by enrolment:")
        for (state, district), count in district_enrol.items():
            print(f"      {district:20s}, {state:20s} -> {count:>8,}")
        
        # Insight 5: Pincode-level Micro Analysis
        print("\n INSIGHT 5: Pincode-Level Micro Patterns")
        df_enrol['active_date'] = df_enrol['date'].dt.normalize()
        pincode_analysis = df_enrol.groupby('pincode', observed=True).agg(
            total=('total', 'sum'),
            active_days=('active_date', 'nunique'),
        )

        high_vol_low_freq = pincode_analysis[
            (pincode_analysis['total'] > pincode_analysis['total'].quantile(0.75)) &
            (pincode_analysis['active_days'] < pincode_analysis['active_days'].quantile(0.25))
        ]
        
        count = len(high_vol_low_freq)
        unit = "pincode" if count == 1 else "pincodes"
        message = f"{count} {unit} with high enrolment volume and few active days"
        print(f"   {message}")
        insights.append(message)

        self.insights.extend(insights)
        
        return insights
    
    def save_processed_data(self):
        """Save processed datasets"""
        print("\n" + "="*80)
        print("SAVING PROCESSED DATA")
        print("="*80)
        
        output_dir = self.base_dir / 'data' / 'processed'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for name, df in self.data.items():
            output_path = output_dir / f'{name}_combined.parquet'
            df.to_parquet(output_path, compression='gzip', index=False)
            print(f"    Saved {name}: {output_path}")
        
        print(f"\n All processed data saved to {output_dir}")
    
    def generate_summary_report(self):
        """Generate a summary report of all findings"""
        print("\n" + "="*80)
        print(" COMPREHENSIVE ANALYSIS SUMMARY")
        print("="*80)
        print("\n KEY INSIGHTS DISCOVERED:\n")
        
        for i, insight in enumerate(self.insights, 1):
            print(f"   {i}. {insight}")
        
        print(f"\n{'='*80}\n")


if __name__ == "__main__":
    # Initialize analyzer
    analyzer = UIDAIAnalyzer(Path.cwd())
    
    # Run complete analysis
    print(" UIDAI DATA HACKATHON 2026 - COMPREHENSIVE ANALYSIS")
    print("   Participant: Mangesh Raut")
    print("   Goal: First Prize (INR2,00,000)")
    print(f"{'='*80}\n")
    
    # Load data
    analyzer.load_all_datasets()
    
    # Run analyses
    analyzer.basic_statistics()
    analyzer.temporal_analysis()
    analyzer.geographic_analysis()
    analyzer.demographic_insights()
    analyzer.unique_insights()
    
    # Save processed data
    analyzer.save_processed_data()
    
    # Generate summary
    analyzer.generate_summary_report()
    
    print("\n ANALYSIS COMPLETE!")
    print("   Next steps:")
    print("   1. Review generated insights")
    print("   2. Create visualizations")
    print("   3. Draft final PDF report")
    print(f"\n{'='*80}\n")
