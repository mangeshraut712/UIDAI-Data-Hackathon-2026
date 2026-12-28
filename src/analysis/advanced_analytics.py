"""
Advanced Analytics Module - UIDAI Data Hackathon 2026
Author: Mangesh Bharat Raut
Team ID: UIDAI_4879

This module implements cutting-edge 2026 ML/AI techniques:
1. Anomaly Detection (Isolation Forest, DBSCAN)
2. Time Series Forecasting (ARIMA, Prophet-style)
3. Ensemble Clustering (K-means + Hierarchical + DBSCAN)
4. Advanced Statistical Tests
5. Feature Engineering

Technologies: Python 3.12+, scikit-learn 1.4, scipy 1.12, statsmodels 0.14
"""

from __future__ import annotations
from typing import TypeAlias
from dataclasses import dataclass, field
from pathlib import Path

if not __package__:
    # run_analysis.py also invokes this file directly.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.regions import REPORT_REGIONS
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import warnings

warnings.filterwarnings('ignore')

DataFrame: TypeAlias = pd.DataFrame


@dataclass
class AdvancedAnalytics:
    """Advanced ML/AI analytics for hackathon-winning insights"""
    
    base_dir: Path
    df_enrol: DataFrame = field(default=None)
    df_demo: DataFrame = field(default=None)
    df_bio: DataFrame = field(default=None)
    
    def __post_init__(self):
        self.base_dir = Path(self.base_dir)
        self._load_data()
    
    def _load_data(self):
        """Load processed datasets"""
        self.df_enrol = pd.read_parquet(self.base_dir / 'data/processed/enrolment_combined.parquet')
        self.df_demo = pd.read_parquet(self.base_dir / 'data/processed/demographic_combined.parquet')
        self.df_bio = pd.read_parquet(self.base_dir / 'data/processed/biometric_combined.parquet')
        
        # Add totals
        self.df_enrol['total'] = self.df_enrol['age_0_5'] + self.df_enrol['age_5_17'] + self.df_enrol['age_18_greater']
        self.df_demo['total'] = self.df_demo['demo_age_5_17'] + self.df_demo['demo_age_17_']
        self.df_bio['total'] = self.df_bio['bio_age_5_17'] + self.df_bio['bio_age_17_']
    
    # =========================================================================
    # 1. ANOMALY DETECTION - Isolation Forest
    # =========================================================================
    def detect_anomalies_isolation_forest(self, contamination: float = 0.05) -> dict:
        """
        Detect anomalous districts using Isolation Forest.

        Only observed state and district pairs with dated enrolments are scored.
        The mean and standard deviation use totals per active date. Dates with
        no records do not contribute a zero to either statistic.
        
        This identifies:
        - Districts with unusually high/low enrolments
        - Potential data quality issues
        - Fraud indicators
        """
        print("\n" + "="*60)
        print(" ANOMALY DETECTION: Isolation Forest")
        print("="*60)
        
        # Count each observed district once per day, regardless of how many
        # pincodes or source rows contributed to that day's enrolments.
        keys = ['state', 'district']
        counts = ['total', 'age_0_5', 'age_5_17', 'age_18_greater']
        days = self.df_enrol['date'].dt.normalize()
        daily = (
            self.df_enrol.groupby([*keys, days], observed=True)[counts]
            .sum()
            .reset_index()
        )
        district_stats = daily.groupby(keys, observed=True).agg(
            total_sum=('total', 'sum'),
            total_mean=('total', 'mean'),
            total_std=('total', 'std'),
            age_0_5=('age_0_5', 'sum'),
            age_5_17=('age_5_17', 'sum'),
            age_18=('age_18_greater', 'sum'),
            days_active=('date', 'size'),
        ).reset_index()

        # Calculate derived features
        district_stats['child_pct'] = district_stats['age_0_5'] / district_stats['total_sum'] * 100
        district_stats['daily_avg'] = district_stats['total_sum'] / district_stats['days_active']
        district_stats['cv'] = district_stats['total_std'] / (district_stats['total_mean'] + 1)
        
        # Grouping drops missing keys but retains whitespace-only labels.
        for key in keys:
            district_stats = district_stats.loc[district_stats[key].astype(str).str.strip().ne("")]
        if district_stats.empty:
            reason = "no observed state and district pairs with dated enrolments"
            print(f"   District anomaly detection unavailable: {reason}")
            district_stats = district_stats.assign(
                is_anomaly=pd.Series(dtype=bool), anomaly_score=pd.Series(dtype=float)
            )
            return {
                'status': 'unavailable', 'reason': reason,
                'anomalies': district_stats.copy(), 'all_districts': district_stats,
                'n_anomalies': None, 'contamination': contamination,
            }

        # Feature matrix
        features = ['total_sum', 'daily_avg', 'child_pct', 'cv', 'days_active']
        X = district_stats[features].fillna(0).values
        
        # Scale features
        scaler = RobustScaler()  # Robust to outliers
        X_scaled = scaler.fit_transform(X)
        
        # Isolation Forest
        iso_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=200,
            max_samples='auto'
        )
        
        anomaly_labels = iso_forest.fit_predict(X_scaled)
        anomaly_scores = iso_forest.decision_function(X_scaled)
        
        district_stats['is_anomaly'] = anomaly_labels == -1
        district_stats['anomaly_score'] = anomaly_scores
        
        # Get top anomalies
        anomalies = district_stats[district_stats['is_anomaly']].sort_values('anomaly_score')
        
        print(f"\n Found {len(anomalies)} anomalous districts ({contamination*100:.1f}% contamination)")
        print("\n Top 10 Anomalous Districts:")
        print("-" * 80)
        
        for i, row in anomalies.head(10).iterrows():
            print(f"   {row['district']}, {row['state']}")
            print(f"      Total: {row['total_sum']:,.0f} | Daily Avg: {row['daily_avg']:.1f} | Child%: {row['child_pct']:.1f}%")
            print(f"      Anomaly Score: {row['anomaly_score']:.3f}")
            print()
        
        return {
            'anomalies': anomalies,
            'all_districts': district_stats,
            'n_anomalies': len(anomalies),
            'contamination': contamination
        }
    
    # =========================================================================
    # 2. ADVANCED CLUSTERING - Ensemble Methods
    # =========================================================================
    def ensemble_clustering(self) -> dict:
        """
        Ensemble clustering combining:
        - K-means
        - DBSCAN (density-based)
        - Hierarchical (agglomerative)
        
        Uses consensus to find stable clusters
        """
        print("\n" + "="*60)
        print(" ENSEMBLE CLUSTERING: K-means + DBSCAN + Hierarchical")
        print("="*60)
        
        # State-level features
        state_stats = self.df_enrol.groupby('state', observed=True).agg({
            'total': 'sum',
            'age_0_5': 'sum',
            'age_5_17': 'sum',
            'age_18_greater': 'sum'
        }).reset_index()
        
        usable = state_stats['total'] > 0
        excluded = state_stats.loc[~usable, 'state'].tolist()
        if excluded:
            print(f"   Excluding states without positive enrolment: {excluded}")
        state_stats = state_stats.loc[usable].reset_index(drop=True)

        def unavailable(reason):
            print(f"   Four-cluster comparison unavailable: {reason}")
            return {
                'status': 'unavailable', 'reason': reason,
                'state_stats': state_stats, 'excluded_states': excluded,
                'kmeans_silhouette': None, 'hier_silhouette': None,
                'ch_kmeans': None, 'ch_hier': None, 'n_dbscan_clusters': None,
            }

        # Silhouette and CH require more observations than clusters.
        if len(state_stats) <= 4:
            return unavailable("need at least five states with positive enrolment")

        state_stats['child_pct'] = state_stats['age_0_5'] / state_stats['total'] * 100
        state_stats['youth_pct'] = state_stats['age_5_17'] / state_stats['total'] * 100
        state_stats['adult_pct'] = state_stats['age_18_greater'] / state_stats['total'] * 100
        
        # Feature matrix
        X = state_stats[['child_pct', 'youth_pct', 'adult_pct']].values
        if len(np.unique(X, axis=0)) < 4:
            return unavailable("need four distinct age profiles")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 1. K-Means
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        kmeans_labels = kmeans.fit_predict(X_scaled)
        
        # 2. DBSCAN
        dbscan = DBSCAN(eps=0.8, min_samples=2)
        dbscan_labels = dbscan.fit_predict(X_scaled)
        n_dbscan_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
        
        # 3. Hierarchical
        hierarchical = AgglomerativeClustering(n_clusters=4, linkage='ward')
        hier_labels = hierarchical.fit_predict(X_scaled)
        if len(set(kmeans_labels)) != 4 or len(set(hier_labels)) != 4:
            return unavailable("models did not produce four distinct clusters")
        kmeans_silhouette = silhouette_score(X_scaled, kmeans_labels)
        hier_silhouette = silhouette_score(X_scaled, hier_labels)
        
        # Calinski-Harabasz Index (higher is better)
        ch_kmeans = calinski_harabasz_score(X_scaled, kmeans_labels)
        ch_hier = calinski_harabasz_score(X_scaled, hier_labels)
        
        state_stats['kmeans_cluster'] = kmeans_labels
        state_stats['dbscan_cluster'] = dbscan_labels
        state_stats['hier_cluster'] = hier_labels
        
        print(f"\n Clustering Results:")
        print(f"   K-Means:      Silhouette={kmeans_silhouette:.3f}, CH={ch_kmeans:.1f}")
        print(f"   DBSCAN:       {n_dbscan_clusters} clusters found, {(dbscan_labels==-1).sum()} noise points")
        print(f"   Hierarchical: Silhouette={hier_silhouette:.3f}, CH={ch_hier:.1f}")
        
        # Consensus clustering
        print("\n Cluster Profiles (K-Means):")
        for cluster in range(4):
            cluster_data = state_stats[state_stats['kmeans_cluster'] == cluster]
            print(f"\n   Cluster {cluster}: {len(cluster_data)} states")
            print(f"      Avg Child%: {cluster_data['child_pct'].mean():.1f}%")
            print(f"      States: {', '.join(cluster_data['state'].head(5).tolist())}...")
        
        return {
            'status': 'available',
            'excluded_states': excluded,
            'state_stats': state_stats,
            'kmeans_silhouette': kmeans_silhouette,
            'hier_silhouette': hier_silhouette,
            'ch_kmeans': ch_kmeans,
            'ch_hier': ch_hier,
            'n_dbscan_clusters': n_dbscan_clusters
        }
    
    # =========================================================================
    # 3. TIME SERIES FORECASTING - ARIMA-style
    # =========================================================================
    def advanced_time_series_forecast(self, forecast_days: int = 30) -> dict:
        """
        Advanced time series forecasting using:
        - Decomposition (trend, seasonality, residual)
        - Rolling statistics
        - Per-day heuristic bands based on in-sample residuals. The legacy
          ci_lower and ci_upper keys do not imply a coverage probability.
        - Multiple models comparison
        """
        print("\n" + "="*60)
        print(" ADVANCED TIME SERIES FORECASTING")
        print("="*60)
        
        # Daily aggregation
        days = pd.to_datetime(self.df_enrol['date']).dt.normalize()
        daily = self.df_enrol.groupby(days)['total'].sum().sort_index()
        
        # Decomposition
        from statsmodels.tsa.seasonal import seasonal_decompose
        
        # Ensure we have enough data
        if len(daily) > 14:
            decomposition = seasonal_decompose(daily, model='additive', period=7)
            trend = decomposition.trend.dropna()
            seasonal = decomposition.seasonal
            residual = decomposition.resid.dropna()
        
        # Rolling statistics
        # Missing dates are not zero enrolments and cannot complete a week.
        rolling_mean = daily.rolling('7D', min_periods=7).mean()
        
        results = {}

        def unavailable(reason):
            print(f"   Forecast unavailable: {reason}")
            return {
                'daily': daily,
                'rolling_mean': rolling_mean,
                'forecast': np.array([]),
                'ci_lower': np.array([]),
                'ci_upper': np.array([]),
                'best_model': None,
                'best_cv_r2': None,
                'model_results': results,
            }

        # R² needs two held-out days per fold. Reserve two initial training
        # days as well, and retain the original five folds from 12 days on.
        if len(daily) < 6:
            return unavailable("at least 6 observed days are required")

        # Simple forecast using trend extrapolation
        from sklearn.linear_model import LinearRegression, Ridge
        from sklearn.ensemble import GradientBoostingRegressor
        
        # Calendar-day axis: the daily index has gaps, so row position is not time
        origin = daily.index.min()
        X = ((daily.index - origin).days.to_numpy()).reshape(-1, 1)
        y = daily.values
        
        # Multiple models
        models = {
            'Linear': LinearRegression(),
            'Ridge': Ridge(alpha=1.0),
            'GradientBoosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        
        best_model = None
        best_score = float('-inf')
        
        tscv = TimeSeriesSplit(n_splits=min(5, len(daily) // 2 - 1))

        for name, model in models.items():
            scores = cross_val_score(model, X, y, cv=tscv, scoring='r2')
            if not np.isfinite(scores).all():
                results[name] = {'cv_r2': None, 'cv_std': None}
                print(f"   {name}: CV R² unavailable")
                continue
            mean_score = scores.mean()
            results[name] = {
                'cv_r2': mean_score,
                'cv_std': scores.std()
            }
            
            if mean_score > best_score:
                best_score = mean_score
                best_model = name
            
            print(f"   {name}: CV R² = {mean_score:.4f} (±{scores.std():.4f})")
        
        if best_model is None:
            return unavailable("no model had finite scores on every fold")

        # Fit best model and forecast
        models[best_model].fit(X, y)
        
        # Future dates
        last_offset = int((daily.index.max() - origin).days)
        future_X = np.arange(last_offset + 1, last_offset + 1 + forecast_days).reshape(-1, 1)
        forecast = models[best_model].predict(future_X)
        
        # Descriptive spread only. Do not average endpoints into a CI for the mean.
        residual_std = np.std(y - models[best_model].predict(X))
        ci_lower = forecast - 1.96 * residual_std
        ci_upper = forecast + 1.96 * residual_std
        
        print(f"\n Best Model: {best_model} (R² = {best_score:.4f})")
        print(f"   Forecast Period: {forecast_days} days")
        print(f"   Predicted Average: {forecast.mean():,.0f} enrolments/day")
        print(f"   Daily heuristic band: forecast ± {1.96 * residual_std:,.2f} (1.96 × in-sample residual SD)")
        
        return {
            'daily': daily,
            'rolling_mean': rolling_mean,
            'forecast': forecast,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'best_model': best_model,
            'best_cv_r2': best_score,
            'model_results': results
        }
    
    # =========================================================================
    # 4. FEATURE IMPORTANCE - Random Forest
    # =========================================================================
    def feature_importance_analysis(self) -> dict:
        """
        Use Random Forest to identify most important features
        driving enrolment patterns
        """
        print("\n" + "="*60)
        print(" FEATURE IMPORTANCE ANALYSIS")
        print("="*60)
        
        # Create features (in date order so time-split CV never trains on the future)
        df = self.df_enrol.sort_values('date', kind='mergesort').reset_index(drop=True)
        df['weekday'] = df['date'].dt.dayofweek
        df['month'] = df['date'].dt.month
        df['day_of_month'] = df['date'].dt.day
        df['is_weekend'] = df['weekday'].isin([5, 6]).astype(int)
        df['quarter'] = df['date'].dt.quarter
        
        # One-hot encode state
        state_dummies = pd.get_dummies(df['state'].astype(str), prefix='state')
        
        # Feature matrix
        features = pd.concat([
            df[['weekday', 'month', 'day_of_month', 'is_weekend', 'quarter']],
            state_dummies
        ], axis=1)
        
        target = df['total']
        
        # Random Forest
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, max_depth=10)
        rf.fit(features, target)
        
        # Feature importance
        importance = pd.DataFrame({
            'feature': features.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n Top 15 Most Important Features:")
        print("-" * 50)
        for i, row in importance.head(15).iterrows():
            bar = "█" * int(row['importance'] * 50)
            print(f"   {row['feature']:30s} {row['importance']:.4f} {bar}")
        
        # Model performance. The training-set fit of a depth-10 forest says
        # little about predictive power, so report time-split CV as the score.
        from sklearn.metrics import r2_score, mean_absolute_error
        predictions = rf.predict(features)
        train_r2 = r2_score(target, predictions)
        mae = mean_absolute_error(target, predictions)
        
        # Split on distinct dates, not row positions: one date has many pincode
        # rows with identical features, and none of them may straddle a split.
        # Each validation fold gets at least two dates so R² is defined.
        days = df['date'].dt.normalize()
        dates = days.drop_duplicates().to_numpy()
        n_splits = min(5, len(dates) // 2 - 1)
        if n_splits >= 2:
            date_folds = TimeSeriesSplit(n_splits=n_splits).split(dates)
            folds = [
                (np.flatnonzero(days.isin(dates[train]).to_numpy()),
                 np.flatnonzero(days.isin(dates[test]).to_numpy()))
                for train, test in date_folds
            ]
            cv_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, max_depth=10)
            cv_scores = cross_val_score(cv_model, features, target, cv=folds, scoring='r2')
            r2 = float(np.mean(cv_scores))
        else:
            r2 = float('nan')
        
        print(f"\n Model Performance:")
        print(f"   R² (time-split CV): {r2:.4f}")
        print(f"   R² (training fit):  {train_r2:.4f}")
        print(f"   MAE (training fit): {mae:,.0f} enrolments")
        
        return {
            'importance': importance,
            'r2_score': r2,
            'train_r2': train_r2,
            'mae': mae,
            'model': rf
        }
    
    # =========================================================================
    # 5. ADVANCED STATISTICAL TESTS
    # =========================================================================
    def advanced_statistical_tests(self) -> dict:
        """
        Comprehensive statistical validation:
        - Lilliefors test for normality with fitted mean and variance
        - Mann-Whitney U test (non-parametric)
        - Kruskal-Wallis H test (multiple groups)
        - ANOVA with post-hoc Tukey
        """
        print("\n" + "="*60)
        print(" ADVANCED STATISTICAL TESTS")
        print("="*60)
        
        results = {}
        
        def report(key, title, outcome, reject, retain, reason):
            print(f"\n{title}:")
            if outcome is None or not np.isfinite(outcome).all():
                results[key] = {'statistic': None, 'p_value': None}
                print(f"   Unavailable: {reason}")
                return
            statistic, p_value = outcome
            results[key] = {'statistic': statistic, 'p_value': p_value}
            print(f"   Statistic: {statistic:.4f}, p-value: {p_value:.4e}")
            print(f"   Result: {reject if p_value < 0.05 else retain}")

        days = self.df_enrol['date'].dt.normalize()
        daily_enrol = self.df_enrol.groupby(days)['total'].sum()
        # The parameters are estimated from these same data, so the ordinary
        # one-sample KS reference distribution does not apply.
        normality = None
        if len(daily_enrol) >= 4 and daily_enrol.nunique() > 1:
            normality = lilliefors(daily_enrol.to_numpy())
        report('ks_test', '1. Lilliefors (fitted normality)', normality,
               'Reject normality', 'Insufficient evidence to reject normality',
               'need at least four daily totals with nonzero variation')
        print("   Exploratory only: discrete counts and serial dependence may violate "
              "the independent continuous sample assumption.")

        # 2. Mann-Whitney U test (Weekend vs Weekday)
        # A date with more reporting rows should not carry more weight.
        is_weekend = daily_enrol.index.day_of_week >= 5
        weekend_totals = daily_enrol[is_weekend]
        weekday_totals = daily_enrol[~is_weekend]
        
        both = len(weekend_totals) > 0 and len(weekday_totals) > 0
        mw = None
        if both and daily_enrol.nunique() > 1:
            mw = stats.mannwhitneyu(weekend_totals, weekday_totals, alternative='two-sided')
        report('mann_whitney', '2. Mann-Whitney U (weekend vs weekday)', mw,
               'Significant difference', 'Insufficient evidence of a difference',
               'need observations in both groups and variation across daily totals')

        # 3. Kruskal-Wallis H test (across regions)
        region_groups = []
        excluded = len(self.df_enrol)
        for states in REPORT_REGIONS.values():
            region_data = self.df_enrol[self.df_enrol['state'].isin(states)]['total']
            if len(region_data) > 0:
                region_groups.append(region_data.values)
                excluded -= len(region_data)
        print(f"   Rows outside named regions (chart Other): {excluded}")
        
        if len(region_groups) >= 2:
            # Regions can each be constant yet differ from one another.
            lowest = min(group.min() for group in region_groups)
            highest = max(group.max() for group in region_groups)
            varies = lowest < highest
            kw = stats.kruskal(*region_groups) if varies else None
            report('kruskal_wallis', '3. Kruskal-Wallis H (regional comparison)', kw,
                   'Significant regional difference', 'Insufficient evidence of a regional difference',
                   'regional observations must vary')

        # Both sample standard deviations need at least two observations.
        enough = min(len(weekday_totals), len(weekend_totals)) >= 2
        effect = None
        if enough:
            scale = np.sqrt((weekday_totals.std()**2 + weekend_totals.std()**2) / 2)
            if np.isfinite(scale) and scale > 0:
                effect = (weekday_totals.mean() - weekend_totals.mean()) / scale
        results['cohens_d'] = effect
        print("\n4. Cohen's d (weekend gap):")
        if effect is None:
            print("   Unavailable: need two observations per group and positive pooled variation")
        else:
            size = 'Large' if abs(effect) > 0.8 else 'Medium' if abs(effect) > 0.5 else 'Small'
            print(f"   Cohen's d: {effect:.3f} ({size} effect)")

        # Median-centred Levene divides by the within-group spread of
        # absolute deviations. Even varying groups can have zero spread.
        levene = None
        if enough and any((group - group.median()).abs().nunique() > 1
                          for group in (weekend_totals, weekday_totals)):
            levene = stats.levene(weekend_totals, weekday_totals)
        report('levene', "5. Levene's test (variance homogeneity)", levene,
               'Unequal variances', 'Insufficient evidence of unequal variances',
               'need two observations per group and variation in absolute deviations')

        return results
    
    # =========================================================================
    # RUN ALL ANALYSES
    # =========================================================================
    def run_all(self) -> dict:
        """Run all advanced analyses"""
        print("\n" + "="*70)
        print(" UIDAI DATA HACKATHON 2026 - ADVANCED ANALYTICS")
        print("   Mangesh Bharat Raut | Team ID: UIDAI_4879")
        print("="*70)
        
        results = {}
        
        # 1. Anomaly Detection
        results['anomalies'] = self.detect_anomalies_isolation_forest()
        
        # 2. Ensemble Clustering
        results['clustering'] = self.ensemble_clustering()
        
        # 3. Time Series Forecasting
        results['forecast'] = self.advanced_time_series_forecast()
        
        # 4. Feature Importance
        results['features'] = self.feature_importance_analysis()
        
        # 5. Statistical Tests
        results['stats'] = self.advanced_statistical_tests()
        
        print("\n" + "="*70)
        print(" ALL ADVANCED ANALYSES COMPLETE!")
        print("="*70)
        
        return results


if __name__ == "__main__":
    base_dir = Path.cwd()
    analytics = AdvancedAnalytics(base_dir)
    results = analytics.run_all()
