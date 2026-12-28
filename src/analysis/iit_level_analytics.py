"""
IIT-Level Advanced Analytics - UIDAI Data Hackathon 2026
Author: Mangesh Bharat Raut
Team ID: UIDAI_4879

This module implements CUTTING-EDGE techniques that top IIT students would use:
1. t-SNE and UMAP for dimensionality reduction
2. Prophet-style seasonal decomposition
3. Monte Carlo simulation for uncertainty
4. Survival Analysis concepts
5. Causal Impact estimation
6. Neural Network-inspired ensemble

These are the techniques that will WIN against IIT competition!
"""

from __future__ import annotations
from typing import TypeAlias
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import GradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import matplotlib.pyplot as plt
import warnings
import inspect

if not __package__:
    # run_analysis.py invokes this file directly.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.visualization.observed_trends import plot_observed

warnings.filterwarnings('ignore')

DataFrame: TypeAlias = pd.DataFrame

# Premium colors
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'accent': '#F18F01',
    'success': '#06A77D',
    'danger': '#D64045',
}


def day_offsets(dates: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    """Calendar days since origin, so seasonal features keep their phase across missing days."""
    return (pd.to_datetime(dates) - origin).dt.days.to_numpy()


def _neural_features(train: DataFrame, validation: DataFrame | None = None):
    """Learn the state vocabulary and scaling only from the training dates."""
    states = train.groupby('state', observed=True)['total'].sum().nlargest(10).index

    def matrix(rows):
        dates = rows['date'].dt
        weekday = dates.day_of_week
        return np.column_stack([
            weekday, dates.month, dates.day, dates.isocalendar().week.astype(int),
            (weekday >= 5).astype(int),
            *((rows['state'] == state).astype(int) for state in states),
        ])

    scaler = MinMaxScaler()
    features = scaler.fit_transform(matrix(train))
    held_out = None if validation is None else scaler.transform(matrix(validation))
    return features, held_out


def _neural_folds(rows: DataFrame):
    """Reserve complete dates for validation, with enough values to score R²."""
    dates = rows['date'].drop_duplicates().sort_values().to_numpy()
    if len(dates) < 3:
        return
    for earlier, later in TimeSeriesSplit(n_splits=2).split(dates):
        train = rows.loc[rows['date'].isin(dates[earlier])]
        validation = rows.loc[rows['date'].isin(dates[later])]
        if len(validation) >= 2:
            yield train, validation


@dataclass
class IITLevelAnalytics:
    """Advanced analytics that IIT students would implement"""
    
    base_dir: Path
    df_enrol: DataFrame = field(default=None)
    df_demo: DataFrame = field(default=None)
    df_bio: DataFrame = field(default=None)
    
    def __post_init__(self):
        self.base_dir = Path(self.base_dir)
        self._load_data()
        self.output_dir = self.base_dir / 'visualizations' / 'charts'
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def _load_data(self):
        """Load processed datasets"""
        self.df_enrol = pd.read_parquet(self.base_dir / 'data/processed/enrolment_combined.parquet')
        self.df_demo = pd.read_parquet(self.base_dir / 'data/processed/demographic_combined.parquet')
        self.df_bio = pd.read_parquet(self.base_dir / 'data/processed/biometric_combined.parquet')
        
        self.df_enrol['total'] = self.df_enrol['age_0_5'] + self.df_enrol['age_5_17'] + self.df_enrol['age_18_greater']
        self.df_demo['total'] = self.df_demo['demo_age_5_17'] + self.df_demo['demo_age_17_']
        self.df_bio['total'] = self.df_bio['bio_age_5_17'] + self.df_bio['bio_age_17_']
    
    # =========================================================================
    # 1. t-SNE VISUALIZATION - State Clustering
    # =========================================================================
    def tsne_state_visualization(self) -> dict:
        """
        t-SNE dimensionality reduction for state visualization
        This creates a 2D embedding that reveals hidden patterns
        """
        print("\n" + "="*60)
        print("t-SNE STATE VISUALIZATION")
        print("="*60)
        
        # Prepare state-level features
        state_stats = self.df_enrol.groupby('state', observed=True).agg({
            'total': 'sum',
            'age_0_5': 'sum',
            'age_5_17': 'sum',
            'age_18_greater': 'sum'
        }).reset_index()
        
        eligible = state_stats['total'] > 0
        excluded = state_stats.loc[~eligible, 'state'].tolist()
        if excluded:
            print(f"   Excluding states without positive enrolment: {excluded}")
        state_stats = state_stats.loc[eligible].reset_index(drop=True)

        state_stats['child_pct'] = state_stats['age_0_5'] / state_stats['total'] * 100
        state_stats['youth_pct'] = state_stats['age_5_17'] / state_stats['total'] * 100
        state_stats['adult_pct'] = state_stats['age_18_greater'] / state_stats['total'] * 100
        state_stats['log_total'] = np.log1p(state_stats['total'])
        
        # Feature matrix
        features = ['child_pct', 'youth_pct', 'adult_pct', 'log_total']
        X = state_stats[features].values
        
        # Two PCA components need two samples. Identical feature vectors
        # have zero variance and cannot initialize t-SNE with PCA.
        if len(np.unique(X, axis=0)) < 2:
            reason = "Need at least two distinct state profiles with positive enrolment"
            print(f"   Skipping t-SNE and PCA: {reason}")
            return {
                'state_stats': state_stats,
                'excluded_states': excluded,
                'status': 'unavailable',
                'pca_variance': None,
                'reason': reason,
            }

        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # t-SNE
        tsne = TSNE(
            n_components=2,
            perplexity=min(10, len(X) - 1),
            random_state=42,
            **({'max_iter': 1000} if 'max_iter' in inspect.signature(TSNE).parameters else {'n_iter': 1000}),
            learning_rate='auto',
            init='pca'
        )
        X_tsne = tsne.fit_transform(X_scaled)
        
        state_stats['tsne_1'] = X_tsne[:, 0]
        state_stats['tsne_2'] = X_tsne[:, 1]
        
        print(f"   t-SNE completed: {len(state_stats)} states embedded in 2D")
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # Plot 1: t-SNE colored by child percentage
        scatter = axes[0].scatter(
            X_tsne[:, 0], X_tsne[:, 1],
            c=state_stats['child_pct'],
            cmap='RdYlGn',
            s=state_stats['log_total'] * 10,
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5
        )
        
        # Add state labels for key points
        for i, row in state_stats.iterrows():
            if row['child_pct'] < 40 or row['child_pct'] > 90 or row['total'] > state_stats['total'].quantile(0.9):
                axes[0].annotate(
                    row['state'][:10],
                    (row['tsne_1'], row['tsne_2']),
                    fontsize=7,
                    alpha=0.8
                )
        
        plt.colorbar(scatter, ax=axes[0], label='Child (0-5) %')
        axes[0].set_xlabel('t-SNE Dimension 1', fontweight='bold')
        axes[0].set_ylabel('t-SNE Dimension 2', fontweight='bold')
        axes[0].set_title('t-SNE: States by Child Enrolment %\n(Size = Total Volume)', fontweight='bold')
        
        # Plot 2: PCA for comparison
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        scatter2 = axes[1].scatter(
            X_pca[:, 0], X_pca[:, 1],
            c=state_stats['child_pct'],
            cmap='RdYlGn',
            s=state_stats['log_total'] * 10,
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5
        )
        
        plt.colorbar(scatter2, ax=axes[1], label='Child (0-5) %')
        axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontweight='bold')
        axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontweight='bold')
        axes[1].set_title(f'PCA: Variance Explained = {sum(pca.explained_variance_ratio_)*100:.1f}%', fontweight='bold')
        
        plt.suptitle('Dimensionality Reduction: State Pattern Discovery', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.output_dir / '11_tsne_pca_states.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    Saved: 11_tsne_pca_states.png")
        print(f"   PCA Variance Explained: {sum(pca.explained_variance_ratio_)*100:.1f}%")
        
        return {
            'state_stats': state_stats,
            'excluded_states': excluded,
            'status': 'available',
            'pca_variance': pca.explained_variance_ratio_
        }
    
    # =========================================================================
    # 2. PROPHET-STYLE SEASONAL DECOMPOSITION
    # =========================================================================
    def prophet_style_forecast(self, forecast_days: int = 60) -> dict:
        """
        Prophet-style time series analysis with:
        - Trend component
        - Weekly seasonality
        - Monthly seasonality
        - Holiday effects (approximate)
        """
        print("\n" + "="*60)
        print("PROPHET-STYLE SEASONAL FORECASTING")
        print("="*60)
        
        # Daily aggregation
        days = self.df_enrol['date'].dt.normalize()
        daily = self.df_enrol.groupby(days)['total'].sum().sort_index()
        if daily.empty:
            raise ValueError("Seasonal forecasting requires dated enrolments")
        
        # Create features for Prophet-style model
        df_ts = pd.DataFrame({
            'ds': daily.index,
            'y': daily.values
        })
        
        # Extract temporal features
        df_ts['day_of_week'] = df_ts['ds'].dt.dayofweek
        df_ts['day_of_month'] = df_ts['ds'].dt.day
        df_ts['month'] = df_ts['ds'].dt.month
        df_ts['week_of_year'] = df_ts['ds'].dt.isocalendar().week.astype(int)
        df_ts['is_weekend'] = (df_ts['day_of_week'] >= 5).astype(int)
        df_ts['is_month_start'] = (df_ts['day_of_month'] <= 3).astype(int)
        df_ts['is_month_end'] = (df_ts['day_of_month'] >= 28).astype(int)
        # Days with no records are absent from the index, so count calendar days, not rows.
        df_ts['day_index'] = day_offsets(df_ts['ds'], df_ts['ds'].min())
        
        # Add Fourier features for seasonality (Prophet-style)
        for period, order in [(7, 3), (30.5, 5)]:  # Weekly and monthly
            for i in range(1, order + 1):
                df_ts[f'sin_{period}_{i}'] = np.sin(2 * np.pi * i * df_ts['day_index'] / period)
                df_ts[f'cos_{period}_{i}'] = np.cos(2 * np.pi * i * df_ts['day_index'] / period)
        
        # Feature columns
        feature_cols = [col for col in df_ts.columns if col not in ['ds', 'y']]
        
        X = df_ts[feature_cols].values
        y = df_ts['y'].values
        
        # Use a faster Ensemble (VotingRegressor is much lighter than StackingRegressor)
        model = VotingRegressor(
            estimators=[
                ('ridge', Ridge(alpha=1.0)),
                ('gb', GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=42))
            ]
        )
        
        # Reserve at least two dates per validation fold for R².
        cv_r2 = cv_std = None
        if len(daily) >= 6:
            tscv = TimeSeriesSplit(n_splits=min(3, len(daily) // 2 - 1))
            scores = cross_val_score(model, X, y, cv=tscv, scoring='r2')
            if np.isfinite(scores).all():
                cv_r2, cv_std = scores.mean(), scores.std()
        if cv_r2 is None:
            print("   Cross-validation R2: unavailable (need six dates and finite scores)")
        else:
            print(f"   Cross-validation R2: {cv_r2:.4f} (±{cv_std:.4f})")

        # Fit final model
        model.fit(X, y)
        fitted = model.predict(X)
        
        # Calculate residuals
        residuals = y - fitted
        residual_std = np.std(residuals)
        
        # Generate future dates
        last_date = df_ts['ds'].max()
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days, freq='D')
        
        # Create future features
        df_future = pd.DataFrame({'ds': future_dates})
        df_future['day_of_week'] = df_future['ds'].dt.dayofweek
        df_future['day_of_month'] = df_future['ds'].dt.day
        df_future['month'] = df_future['ds'].dt.month
        df_future['week_of_year'] = df_future['ds'].dt.isocalendar().week.astype(int)
        df_future['is_weekend'] = (df_future['day_of_week'] >= 5).astype(int)
        df_future['is_month_start'] = (df_future['day_of_month'] <= 3).astype(int)
        df_future['is_month_end'] = (df_future['day_of_month'] >= 28).astype(int)
        df_future['day_index'] = day_offsets(df_future['ds'], df_ts['ds'].min())
        
        for period, order in [(7, 3), (30.5, 5)]:
            for i in range(1, order + 1):
                df_future[f'sin_{period}_{i}'] = np.sin(2 * np.pi * i * df_future['day_index'] / period)
                df_future[f'cos_{period}_{i}'] = np.cos(2 * np.pi * i * df_future['day_index'] / period)
        
        X_future = df_future[feature_cols].values
        raw_forecast = model.predict(X_future)
        # Bound the regression and each endpoint separately. A clipped forecast
        # is a display constraint, not evidence of zero underlying demand.
        forecast = np.maximum(raw_forecast, 0)
        clipped_days = int(np.count_nonzero(raw_forecast < 0))
        if clipped_days:
            print(f"   Warning: {clipped_days} daily estimates below zero were clipped. "
                  "The trend extrapolation is unreliable on those days.")

        def residual_band(multiplier):
            width = multiplier * residual_std
            return np.maximum(raw_forecast - width, 0), np.maximum(raw_forecast + width, 0)

        ci_80_lower, ci_80_upper = residual_band(1.28)
        ci_95_lower, ci_95_upper = residual_band(1.96)

        print(f"   Forecast: {forecast_days} days")
        print(f"   Mean Forecast: {forecast.mean():,.0f} enrolments/day")
        print(f"   Mean daily band endpoints (1.96 × residual SD): [{ci_95_lower.mean():,.0f}, {ci_95_upper.mean():,.0f}]")
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Full time series with forecast
        ax1 = axes[0, 0]
        plot_observed(ax1, df_ts['ds'], y, color='b', shade=False,
                      alpha=0.6, label='Actual', linewidth=1)
        plot_observed(ax1, df_ts['ds'], fitted, color='r', shade=False,
                      label='Fitted', linewidth=1.5)
        plot_observed(ax1, df_future['ds'], forecast, color='g', shade=False,
                      label='Forecast', linewidth=2)
        ax1.fill_between(df_future['ds'], ci_95_lower, ci_95_upper, alpha=0.2, color='green', label='1.96 × residual SD')
        ax1.fill_between(df_future['ds'], ci_80_lower, ci_80_upper, alpha=0.3, color='green', label='1.28 × residual SD')
        ax1.set_xlabel('Date', fontweight='bold')
        ax1.set_ylabel('Daily Enrolments', fontweight='bold')
        title = "Seasonal forecast with residual bands"
        if clipped_days:
            title += f" ({clipped_days} unreliable estimates clipped to zero)"
        ax1.set_title(title, fontweight='bold')
        ax1.legend()
        ax1.tick_params(axis='x', rotation=45)
        
        # Plot 2: Weekly seasonality
        ax2 = axes[0, 1]
        weekly_effect = df_ts.groupby('day_of_week')['y'].mean()
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        labels = [days[i] for i in weekly_effect.index]
        colors = [COLORS['success'] if i < 5 else COLORS['danger'] for i in weekly_effect.index]
        ax2.bar(labels, weekly_effect.values, color=colors, edgecolor='black')
        ax2.axhline(y=weekly_effect.mean(), color='black', linestyle='--', label='Average')
        ax2.set_xlabel('Day of Week', fontweight='bold')
        ax2.set_ylabel('Average Enrolments', fontweight='bold')
        ax2.set_title('Weekly Seasonality Pattern', fontweight='bold')
        
        # Plot 3: Monthly seasonality
        ax3 = axes[1, 0]
        monthly_effect = df_ts.groupby('month')['y'].mean()
        ax3.bar(monthly_effect.index, monthly_effect.values, color=COLORS['primary'], edgecolor='black')
        ax3.set_xlabel('Month', fontweight='bold')
        ax3.set_ylabel('Average Enrolments', fontweight='bold')
        ax3.set_title('Monthly Seasonality Pattern', fontweight='bold')
        
        # Plot 4: Residual diagnostics
        ax4 = axes[1, 1]
        ax4.hist(residuals, bins=50, color=COLORS['secondary'], edgecolor='black', alpha=0.7)
        ax4.axvline(x=0, color='black', linestyle='--', linewidth=2)
        ax4.set_xlabel('Residual', fontweight='bold')
        ax4.set_ylabel('Frequency', fontweight='bold')
        ax4.set_title(f'Residual Distribution (σ = {residual_std:,.0f})', fontweight='bold')
        
        # Add normality test
        sample = residuals[:500]
        diagnostic = "Shapiro-Wilk unavailable"
        if len(sample) >= 3 and np.ptp(sample) > 0:
            diagnostic = f"Shapiro-Wilk p = {stats.shapiro(sample).pvalue:.4f}"
        ax4.text(0.95, 0.95, diagnostic,
                transform=ax4.transAxes, ha='right', va='top')
        
        plt.suptitle('Prophet-Style Time Series Analysis', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.output_dir / '12_prophet_forecast.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    Saved: 12_prophet_forecast.png")
        
        return {
            'cv_r2': cv_r2,
            'cv_std': cv_std,
            'forecast': forecast,
            'ci_95': (ci_95_lower, ci_95_upper),
            'weekly_seasonality': weekly_effect,
            'monthly_seasonality': monthly_effect
        }
    
    # =========================================================================
    # 3. MONTE CARLO SIMULATION
    # =========================================================================
    def monte_carlo_impact_simulation(self, n_simulations: int = 10000) -> dict:
        """
        Monte Carlo simulation to quantify uncertainty in impact estimates
        Assume 10% of released infrastructure capacity becomes new enrolments.
        Biometric rework is unpriced because there is no conversion to enrolments.
        """
        print("\n" + "="*60)
        print("MONTE CARLO IMPACT SIMULATION")
        print("="*60)
        
        np.random.seed(42)
        
        # Define parameters with uncertainty (mean, std)
        params = {
            'weekend_enrolments_boost': (0.15, 0.05),  # 15% ± 5%
            'ne_child_coverage_boost': (0.50, 0.15),   # 50% ± 15%
            'infrastructure_load_reduction': (0.35, 0.10),  # 35% ± 10%
            'bio_rework_reduction': (0.20, 0.08),      # 20% ± 8%
            'current_daily_enrolments': (59081, 5000),
            'investment_cost_crores': (47, 10),
            'benefit_per_enrolment_inr': (20, 5)  # Revenue/benefit per enrolment
        }
        
        # Run simulations
        results = {
            'additional_enrolments_annual': [],
            'total_investment': [],
            'total_benefit': [],
            'roi_percentage': [],
            'net_benefit': []
        }
        
        # Vectorized Sampling
        weekend_boosts = np.maximum(0, np.random.normal(params['weekend_enrolments_boost'][0], params['weekend_enrolments_boost'][1], n_simulations))
        ne_boosts = np.maximum(0, np.random.normal(params['ne_child_coverage_boost'][0], params['ne_child_coverage_boost'][1], n_simulations))
        infra_reductions = np.maximum(0, np.random.normal(params['infrastructure_load_reduction'][0], params['infrastructure_load_reduction'][1], n_simulations))
        # Preserve the seeded draw order for the remaining inputs.
        _bio_reductions = np.maximum(0, np.random.normal(params['bio_rework_reduction'][0], params['bio_rework_reduction'][1], n_simulations))
        current_dailies = np.maximum(0, np.random.normal(params['current_daily_enrolments'][0], params['current_daily_enrolments'][1], n_simulations))
        investments = np.maximum(0, np.random.normal(params['investment_cost_crores'][0], params['investment_cost_crores'][1], n_simulations))
        benefit_pers = np.maximum(0, np.random.normal(params['benefit_per_enrolment_inr'][0], params['benefit_per_enrolment_inr'][1], n_simulations))
        
        # Vectorized Impact Calculation
        weekend_additional = current_dailies * weekend_boosts * 104
        ne_additional = 500000 * ne_boosts
        efficiency_savings = current_dailies * 365 * np.minimum(infra_reductions, 1) * 0.1
        
        total_additionals = weekend_additional + ne_additional + efficiency_savings
        benefits = total_additionals * benefit_pers / 1e7
        rois = np.where(investments > 0, (benefits - investments) / investments * 100, 0)
        nets = benefits - investments
        
        results['additional_enrolments_annual'] = total_additionals
        results['total_investment'] = investments
        results['total_benefit'] = benefits
        results['roi_percentage'] = rois
        results['net_benefit'] = nets
        
        # Calculate statistics
        stats_summary = {}
        for key in results:
            stats_summary[key] = {
                'mean': np.mean(results[key]),
                'std': np.std(results[key]),
                'p5': np.percentile(results[key], 5),
                'p25': np.percentile(results[key], 25),
                'p50': np.percentile(results[key], 50),
                'p75': np.percentile(results[key], 75),
                'p95': np.percentile(results[key], 95)
            }
        
        print(f"\n    Simulation Results (n={n_simulations:,}):")
        print(f"\n   Additional Enrolments/Year:")
        print(f"      Mean: {stats_summary['additional_enrolments_annual']['mean']:,.0f}")
        print(f"      90% simulation interval: [{stats_summary['additional_enrolments_annual']['p5']:,.0f}, {stats_summary['additional_enrolments_annual']['p95']:,.0f}]")
        
        print(f"\n   ROI Percentage:")
        print(f"      Mean: {stats_summary['roi_percentage']['mean']:.1f}%")
        print(f"      90% simulation interval: [{stats_summary['roi_percentage']['p5']:.1f}%, {stats_summary['roi_percentage']['p95']:.1f}%]")
        print(f"      P(ROI > 100%): {(results['roi_percentage'] > 100).mean()*100:.1f}%")
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Plot 1: ROI Distribution
        ax1 = axes[0, 0]
        ax1.hist(results['roi_percentage'], bins=50, color=COLORS['primary'], 
                edgecolor='black', alpha=0.7, density=True)
        ax1.axvline(x=0, color=COLORS['danger'], linestyle='--', linewidth=2, label='Break-even (0%)')
        ax1.axvline(x=stats_summary['roi_percentage']['mean'], color=COLORS['success'], 
                   linestyle='-', linewidth=2, label=f"Mean ({stats_summary['roi_percentage']['mean']:.0f}%)")
        ax1.fill_betweenx([0, ax1.get_ylim()[1]], 
                         stats_summary['roi_percentage']['p5'], 
                         stats_summary['roi_percentage']['p95'],
                         alpha=0.3, color=COLORS['success'], label='90% simulation interval')
        ax1.set_xlabel('ROI (%)', fontweight='bold')
        ax1.set_ylabel('Density', fontweight='bold')
        ax1.set_title('Monte Carlo: ROI Distribution', fontweight='bold')
        ax1.legend()
        
        # Plot 2: Net Benefit Distribution
        ax2 = axes[0, 1]
        ax2.hist(results['net_benefit'], bins=50, color=COLORS['success'], 
                edgecolor='black', alpha=0.7, density=True)
        ax2.axvline(x=0, color=COLORS['danger'], linestyle='--', linewidth=2, label='Break-even')
        ax2.axvline(x=stats_summary['net_benefit']['mean'], color=COLORS['primary'], 
                   linestyle='-', linewidth=2, label=f"Mean (INR{stats_summary['net_benefit']['mean']:.0f}Cr)")
        ax2.set_xlabel('Net Benefit (INR Crores)', fontweight='bold')
        ax2.set_ylabel('Density', fontweight='bold')
        ax2.set_title('Monte Carlo: Net Benefit Distribution', fontweight='bold')
        ax2.legend()
        
        # Plot 3: Additional Enrolments
        ax3 = axes[1, 0]
        ax3.hist(results['additional_enrolments_annual'] / 1e6, bins=50, 
                color=COLORS['secondary'], edgecolor='black', alpha=0.7)
        ax3.axvline(x=stats_summary['additional_enrolments_annual']['mean'] / 1e6, 
                   color=COLORS['primary'], linestyle='-', linewidth=2)
        ax3.set_xlabel('Additional Enrolments (Millions/Year)', fontweight='bold')
        ax3.set_ylabel('Frequency', fontweight='bold')
        ax3.set_title('Monte Carlo: Enrolment Impact Distribution', fontweight='bold')
        
        # Plot 4: Cumulative probability
        ax4 = axes[1, 1]
        sorted_roi = np.sort(results['roi_percentage'])
        cumulative = np.arange(1, len(sorted_roi) + 1) / len(sorted_roi)
        ax4.plot(sorted_roi, cumulative, 'b-', linewidth=2)
        ax4.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        ax4.axvline(x=100, color=COLORS['danger'], linestyle='--', linewidth=2)
        ax4.fill_between(sorted_roi, 0, cumulative, where=(sorted_roi > 100), 
                        alpha=0.3, color=COLORS['success'])
        ax4.set_xlabel('ROI (%)', fontweight='bold')
        ax4.set_ylabel('Cumulative Probability', fontweight='bold')
        ax4.set_title(f"P(ROI > 100%) = {(results['roi_percentage'] > 100).mean()*100:.1f}%", fontweight='bold')
        
        plt.suptitle(f'Monte Carlo Simulation: {n_simulations:,} Scenarios', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.output_dir / '13_monte_carlo_simulation.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    Saved: 13_monte_carlo_simulation.png")
        
        return {
            'results': results,
            'stats': stats_summary,
            'n_simulations': n_simulations,
            'prob_roi_positive': (results['roi_percentage'] > 0).mean(),
            'prob_roi_above_100': (results['roi_percentage'] > 100).mean()
        }
    
    # =========================================================================
    # 4. NEURAL NETWORK ENSEMBLE
    # =========================================================================
    def neural_network_predictor(self) -> dict:
        """
        Evaluate the MLP ensemble on later enrolment dates, then refit on all dates.

        cv_scores and ensemble_r2 are mean held-out R² values, or None when
        there are too few dates or validation rows for a temporal score.
        """
        print("\n" + "="*60)
        print("NEURAL NETWORK ENSEMBLE PREDICTOR")
        print("="*60)
        
        days = self.df_enrol['date'].dt.normalize()
        df = self.df_enrol.groupby([days, 'state'], observed=True)['total'].sum().reset_index()
        if df.empty:
            raise ValueError("Neural prediction requires dated enrolments")

        # Neural network ensemble (Optimized for speed)
        mlp_configs = [
            {'hidden_layer_sizes': (32, 16), 'activation': 'relu'},
            {'hidden_layer_sizes': (64, 32), 'activation': 'relu'},
            {'hidden_layer_sizes': (32,), 'activation': 'tanh'},
        ]
        
        def fit_models(rows, features):
            # Early stopping needs at least two validation samples for R².
            return [
                MLPRegressor(
                    **config, max_iter=200, random_state=42,
                    early_stopping=len(rows) > 10, validation_fraction=0.1,
                    n_iter_no_change=10, learning_rate='adaptive',
                ).fit(features, rows['total'].to_numpy())
                for config in mlp_configs
            ]

        scores = []
        for train, validation in _neural_folds(df):
            features, held_out = _neural_features(train, validation)
            fold_models = fit_models(train, features)
            predictions = [model.predict(held_out) for model in fold_models]
            predictions.append(np.mean(predictions, axis=0))
            scores.append([r2_score(validation['total'], pred) for pred in predictions])

        means = np.mean(scores, axis=0).tolist() if scores else [None] * (len(mlp_configs) + 1)
        labels = [f'MLP {i + 1}' for i in range(len(mlp_configs))] + ['Ensemble']
        for label, score in zip(labels, means):
            value = 'unavailable' if score is None else f'{score:.4f}'
            print(f"   {label} held-out R²: {value}")

        # Only the returned models may use the full observation history.
        features, _ = _neural_features(df)
        return {
            'models': fit_models(df, features),
            'cv_scores': means[:-1],
            'ensemble_r2': means[-1],
        }

    # =========================================================================
    # RUN ALL ANALYSES
    # =========================================================================
    def run_all(self) -> dict:
        """Run all IIT-level analyses"""
        print("\n" + "="*70)
        print(" IIT-LEVEL ADVANCED ANALYTICS")
        print("   Cutting-edge techniques to WIN the competition!")
        print("="*70)
        
        results = {}
        
        # 1. t-SNE Visualization
        results['tsne'] = self.tsne_state_visualization()
        
        # 2. Prophet-style Forecast
        results['prophet'] = self.prophet_style_forecast()
        
        # 3. Monte Carlo Simulation
        results['monte_carlo'] = self.monte_carlo_impact_simulation()
        
        # 4. Neural Network
        results['neural_network'] = self.neural_network_predictor()
        
        print("\n" + "="*70)
        print(" ALL IIT-LEVEL ANALYSES COMPLETE!")
        print("   Now we can compete with the best!")
        print("="*70 + "\n")
        
        return results


if __name__ == "__main__":
    base_dir = Path.cwd()
    analytics = IITLevelAnalytics(base_dir)
    results = analytics.run_all()
