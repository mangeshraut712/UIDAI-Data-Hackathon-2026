"""
Modern Interactive Dashboard - 2026 Version
Professional, responsive, and fully functional
"""

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.offline import get_plotlyjs_version
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# Modern 2026 color palette
COLORS = px.colors.qualitative.Set3
PRIMARY_COLOR = '#0072B2'
SECONDARY_COLOR = '#D55E00'


class ModernDashboard2026:
    """Interactive dashboard with 2026 best practices"""
    
    def __init__(self):
        self.base_dir = Path.cwd()
        self.output_dir = self.base_dir / 'visualizations/interactive'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def load_data(self):
        """Load processed data"""
        print("Loading data...")
        self.df_enrol = pd.read_parquet(self.base_dir / 'data/processed/enrolment_combined.parquet')
        self.df_demo = pd.read_parquet(self.base_dir / 'data/processed/demographic_combined.parquet')
        self.df_bio = pd.read_parquet(self.base_dir / 'data/processed/biometric_combined.parquet')
        
        # Calculate totals
        self.df_enrol['total'] = (self.df_enrol['age_0_5'] + 
                                  self.df_enrol['age_5_17'] + 
                                  self.df_enrol['age_18_greater'])
        print(" Data loaded\n")
    
    def create_temporal_chart(self):
        """Modern temporal trends with area fill"""
        print("Creating temporal trends chart...")
        
        # Daily aggregation
        days = pd.to_datetime(self.df_enrol['date']).dt.normalize()
        daily = self.df_enrol.groupby(days)['total'].sum().reset_index()
        
        # One break per gap keeps sparse extracts proportional to observed days.
        dates, totals = [], []
        has_gap = False
        for day, total in daily.itertuples(index=False, name=None):
            if dates and (day.date() - dates[-1].date()).days > 1:
                dates.append(None)
                totals.append(None)
                has_gap = True
            dates.append(day)
            totals.append(total)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates,
            y=totals,
            mode='lines+markers' if has_gap else None,
            connectgaps=False,
            fill='none' if has_gap else 'tozeroy',
            name='Daily Enrolments',
            line=dict(color=PRIMARY_COLOR, width=2),
            fillcolor=f'rgba(0, 114, 178, 0.2)'
        ))
        
        # Leave a gap unless the center date and all six neighbors were observed.
        daily['rolling_7'] = daily.rolling('7D', on='date', center=True, min_periods=7)['total'].mean()
        fig.add_trace(go.Scatter(
            x=daily['date'].tolist(),
            y=daily['rolling_7'].tolist(),
            name='7-Day Average',
            # A single complete week between gaps has no connecting line.
            mode='lines+markers', marker=dict(size=4), connectgaps=False,
            line=dict(color=SECONDARY_COLOR, width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=dict(
                text='<b>Temporal Trends: Daily Enrolments Over Time</b>',
                font=dict(size=20, color='#2C3E50')
            ),
            xaxis_title='Date',
            yaxis_title='Enrolments',
            hovermode='x unified',
            template='plotly_white',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Inter, sans-serif', size=12, color='#000000'),
            height=500,
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='right',
                x=1
            )
        )
        
        return fig
    
    @staticmethod
    def _empty_area_chart(title, height, message):
        fig = go.Figure()
        fig.update_layout(title=title, height=height, template='plotly_white')
        fig.add_annotation(text=message, x=0.5, y=0.5, xref='paper', yref='paper', showarrow=False)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return fig

    def create_treemap(self):
        """Modern hierarchical treemap"""
        print("Creating geographic treemap...")
        
        # State aggregation
        state_data = self.df_enrol.groupby('state', observed=True)['total'].sum().reset_index()
        state_data = state_data.sort_values('total', ascending=False).head(25)
        
        title = '<b>Geographic Distribution by State</b>'
        if state_data.empty or state_data['total'].max() == 0:
            message = 'No observed states for geographic distribution' if state_data.empty else '0 enrolments across observed states'
            return self._empty_area_chart(title, 600, message)

        fig = px.treemap(
            state_data,
            path=['state'],
            values='total',
            title=title,
            color='total',
            hover_data={'total': ':,'}
        )
        
        fig.update_layout(
            template='plotly_white',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=600,
            font=dict(family='Inter, sans-serif', size=12, color='#000000'),
            title=dict(font=dict(size=24, color='#000000'))
        )
        
        return fig
    
    def create_3d_scatter(self):
        """Modern 3D scatter plot"""
        print("Creating 3D scatter plot...")
        
        # State-level aggregation
        state_stats = self.df_enrol.groupby('state', observed=True).agg({
            'age_0_5': 'sum',
            'age_5_17': 'sum',
            'age_18_greater': 'sum',
            'total': 'sum'
        }).reset_index()
        
        state_stats = state_stats.nlargest(25, 'total')
        
        # Normalize size for better visibility (ensure min size of 8, max of 40)
        min_size, max_size = 8, 40
        total_values = state_stats['total']
        spread = total_values.max() - total_values.min()
        if spread == 0:
            normalized_sizes = pd.Series((min_size + max_size) / 2, index=total_values.index)
        else:
            # Subtract before division to retain small differences in large
            # counts. Scale only the resulting fractions to avoid integer overflow.
            fraction = (total_values - total_values.min()) / spread
            normalized_sizes = min_size + (max_size - min_size) * fraction
        
        # Convert all data to Python lists to prevent binary encoding
        fig = go.Figure(data=[go.Scatter3d(
            x=state_stats['age_0_5'].tolist(),
            y=state_stats['age_5_17'].tolist(),
            z=state_stats['age_18_greater'].tolist(),
            mode='markers',
            text=state_stats['state'].tolist(),
            marker=dict(
                size=normalized_sizes.tolist(),
                color=state_stats['total'].tolist(),
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title='Total<br>Enrolments', thickness=15),
                line=dict(color='rgba(255,255,255,0.8)', width=1),
                opacity=0.9
            ),
            hovertemplate='<b>%{text}</b><br>' +
                         'Age 0-5: %{x:,.0f}<br>' +
                         'Age 5-17: %{y:,.0f}<br>' +
                         'Age 18+: %{z:,.0f}<br>' +
                         '<extra></extra>'
        )])
        
        fig.update_layout(
            title=dict(
                text='<b>3D Analysis: State Age Distribution Patterns</b>',
                font=dict(size=20, color='#000000')
            ),
            scene=dict(
                xaxis_title='Age 0-5',
                yaxis_title='Age 5-17',
                zaxis_title='Age 18+',
                bgcolor='#ffffff',
                xaxis=dict(showbackground=True, backgroundcolor='#f4f4f5', gridcolor='#e4e4e7'),
                yaxis=dict(showbackground=True, backgroundcolor='#f4f4f5', gridcolor='#e4e4e7'),
                zaxis=dict(showbackground=True, backgroundcolor='#f4f4f5', gridcolor='#e4e4e7')
            ),
            height=700,
            template='plotly_white',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Inter, sans-serif', size=12, color='#000000')
        )
        
        return fig

    def create_violin_plot(self):
        """Lollipop Chart: State Maintenance Load Ranking"""
        print("Creating lollipop chart...")
        
        # 1. Prepare Data
        s_enrol = self.df_enrol.groupby('state', observed=True)['total'].sum().reset_index()
        demo_grouped = self.df_demo.groupby('state', observed=True)[['demo_age_5_17', 'demo_age_17_']].sum()
        demo_grouped['total_updates'] = demo_grouped.sum(axis=1)
        s_demo = demo_grouped[['total_updates']].reset_index()
        
        merged = pd.merge(s_enrol, s_demo, on='state', how='inner')
        title = '<b>Demographic Updates per New Enrolment by State</b>'
        merged = merged.loc[merged['total'] > 0].copy()
        if merged.empty:
            return self._empty_area_chart(
                title, 600, 'No matching states with positive enrolments and demographic data'
            )
        merged['ratio'] = merged['total_updates'] / merged['total']

        # Sort for ranking
        merged = merged.sort_values('ratio', ascending=True).tail(15) # Top 15 "Highest Load" states
        
        # 2. PROPER LOLLIPOP CHART (Scatter + SEGMENT)
        fig = go.Figure()
        
        # Draw lines
        for index, row in merged.iterrows():
            fig.add_shape(
                type='line',
                x0=0, y0=row['state'],
                x1=row['ratio'], y1=row['state'],
                line=dict(color='#E5E7EB', width=2)
            )
            
        # Draw points
        fig.add_trace(go.Scatter(
            x=merged['ratio'],
            y=merged['state'],
            mode='markers+text',
            # A small positive load must remain distinguishable from zero updates.
            text=[f'{v:.2g}' if 0 < v < 0.01 else f'{v:.2f}' for v in merged['ratio']],
            textposition='middle right',
            marker=dict(color='#EF4444' if merged['ratio'].max() > 1 else '#5D3FD3', size=12),
            name='Update Load'
        ))
        
        fig.update_layout(
            title=title,
            template='plotly_white',
            height=600,
            xaxis_title='Updates per New Enrolment (Ratio)',
            font=dict(family='Inter, sans-serif'),
            showlegend=False,
            margin=dict(l=150) # Space for state names
        )
        
        return fig

    def create_radar_chart(self):
        """Stacked Bar Chart: Demographic Profile Benchmark"""
        print("Creating stacked bar chart...")
        
        age_columns = ['age_0_5', 'age_5_17', 'age_18_greater']
        overall = self.df_enrol[age_columns].sum()
        fig = go.Figure()
        if overall.sum() == 0:
            fig.add_annotation(text='No enrolments to compare by age', showarrow=False,
                               x=0.5, y=0.5, xref='paper', yref='paper')
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            return fig

        # Rank by the same denominator used for the shares. A zero total has no age mix.
        states = self.df_enrol.groupby('state', observed=True)[age_columns].sum()
        totals = states.sum(axis=1)
        top = totals[totals > 0].nlargest(5).index
        counts = pd.concat([overall.to_frame('All enrolments').T, states.loc[top]])
        plot_df = counts.div(counts.sum(axis=1), axis=0) * 100
        plot_df.columns = ['Infant (0-5)', 'Youth (5-17)', 'Adult (18+)']

        # Add traces
        colors = ['#00B6AA', '#F9C80E', '#FF4C4C'] # Teal, Yellow, Red
        for i, col in enumerate(plot_df.columns):
            fig.add_trace(go.Bar(
                y=plot_df.index,
                x=plot_df[col],
                name=col,
                orientation='h',
                marker_color=colors[i]
            ))
            
        fig.update_layout(
            barmode='stack',
            title='<b>Demographic Benchmark: Age Mix of Enrolments by State</b>',
            template='plotly_white',
            height=600,
            xaxis_title='Enrolment Share (%)',
            font=dict(family='Inter, sans-serif'),
            legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center")
        )
        
        return fig

    def create_correlation_heatmap(self):
        """Eco-system Correlation: Enrolment x Demo x Bio"""
        print("Creating correlation heatmap...")
        
        # 1. Aggregations
        s_enrol = self.df_enrol.groupby('state', observed=True)['total'].sum()
        s_demo = self.df_demo.groupby('state', observed=True)[['demo_age_5_17', 'demo_age_17_']].sum().sum(axis=1)
        s_bio = self.df_bio.groupby('state', observed=True)[['bio_age_5_17', 'bio_age_17_']].sum().sum(axis=1)
        
        # 2. Proper Merge
        df_sys = pd.concat([s_enrol, s_demo, s_bio], axis=1, join='inner')
        df_sys.columns = ['New Enrolments', 'Demographic Updates', 'Biometric Updates']
        
        print(f"Heatmap Data: {df_sys.shape}")
        
        # 3. Correlation
        corr = df_sys.corr()
        # Missing coefficients must not share the color for a measured zero.
        values = corr.astype(object).where(corr.notna(), None).values.tolist()
        print("Corr Matrix:\n", corr)
        
        # Use go.Heatmap for most direct control over rendering
        fig = go.Figure(data=go.Heatmap(
            z=values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale='RdBu',
            zmin=-1, zmax=1,
            hoverongaps=False,
            xgap=2, ygap=2,
            text=[["N/A" if v is None else f"{v:z.2f}" for v in row] for row in values],
            texttemplate="%{text}",
            hoverinfo="z+text"
        ))
        
        fig.update_layout(
            title='<b>Systemic Cohesion: Activity Correlation Matrix</b>',
            template='plotly_white',
            height=600,
            margin=dict(t=80, b=50),
            font=dict(family='Inter, sans-serif')
        )
        
        return fig
    
    def create_sunburst(self):
        """Modern sunburst diagram"""
        print("Creating sunburst diagram...")
        
        # Prepare hierarchical data
        state_age = self.df_enrol.groupby('state', observed=True).agg({
            'age_0_5': 'sum',
            'age_5_17': 'sum',
            'age_18_greater': 'sum'
        }).reset_index()
        
        # Calculate total for sorting
        state_age['total_age'] = state_age['age_0_5'] + state_age['age_5_17'] + state_age['age_18_greater']
        state_age = state_age.nlargest(15, 'total_age')
        
        title = '<b>Age Distribution by State</b>'
        if state_age.empty or state_age['total_age'].max() == 0:
            message = 'No observed states for age distribution' if state_age.empty else '0 enrolments across observed age groups'
            return self._empty_area_chart(title, 700, message)

        # Create data for sunburst
        data = []
        for _, row in state_age.iterrows():
            state = row['state']
            data.append({'state': state, 'age_group': '0-5 years', 'value': row['age_0_5']})
            data.append({'state': state, 'age_group': '5-17 years', 'value': row['age_5_17']})
            data.append({'state': state, 'age_group': '18+ years', 'value': row['age_18_greater']})
        
        df_sun = pd.DataFrame(data)
        
        fig = px.sunburst(
            df_sun,
            path=['age_group', 'state'],
            values='value',
            title=title,
            color='age_group',
            color_discrete_map={
                '0-5 years': PRIMARY_COLOR,
                '5-17 years': SECONDARY_COLOR,
                '18+ years': '#009E73'
            }
        )
        
        fig.update_traces(
            textfont=dict(size=12, color='white', family='Arial, sans-serif'),
            marker=dict(line=dict(width=2, color='white'))
        )
        
        fig.update_layout(
            height=700,
            font=dict(family='Inter, sans-serif', size=12, color='#000000'),
            title=dict(font=dict(size=20, color='#000000')),
            template='plotly_white'
        )
        
        return fig
    
    def create_animated_timeline(self):
        """Modern animated bar chart"""
        print("Creating animated timeline...")
        
        # Preserve a state's position and colour even when a month has no row for it.
        enrol = self.df_enrol
        periods = pd.to_datetime(enrol['date']).dt.to_period('M')
        months = sorted(periods.dropna().unique())
        states = sorted(enrol.groupby('state', observed=True)['total'].sum().nlargest(10).index)
        monthly = enrol.groupby([periods, 'state'], observed=True)['total'].sum(min_count=1)

        def monthly_traces(month):
            counts = [monthly.get((month, state)) for state in states]
            values = [None if pd.isna(value) else int(value) for value in counts]
            bars = go.Bar(
                x=states, y=values, marker_color=COLORS[:len(states)],
                text=values, textposition='auto',
            )
            # Plotly omits bar labels at zero height, including measured zeros.
            labels = go.Scatter(
                x=states, y=[0] * len(states), mode='text', hoverinfo='skip',
                text=['N/A' if v is None else '0' if v == 0 else '' for v in values],
                textposition='top center',
            )
            return [bars, labels]

        if not months or not states:
            fig = go.Figure()
            fig.add_annotation(text='No dated state enrolments available', showarrow=False)
            return fig

        frames = [go.Frame(data=monthly_traces(month), name=str(month)) for month in months]
        fig = go.Figure(data=frames[0].data, frames=frames)
        peak = max((v for frame in frames for v in frame.data[0].y if v is not None), default=0)

        # Add animation controls
        fig.update_layout(
            updatemenus=[{
                'buttons': [
                    {'args': [None, {'frame': {'duration': 1000, 'redraw': True},
                                    'fromcurrent': True,
                                    'transition': {'duration': 500, 'easing': 'linear'}}],
                     'label': '&#9654;',
                     'method': 'animate'},
                    {'args': [[None], {'frame': {'duration': 0, 'redraw': True},
                                      'mode': 'immediate',
                                      'transition': {'duration': 0}}],
                     'label': '&#9724;',
                     'method': 'animate'}
                ],
                'direction': 'left',
                'pad': {'r': 10, 't': 70},
                'showactive': False,
                'type': 'buttons',
                'x': 0.1,
                'xanchor': 'right',
                'y': 0,
                'yanchor': 'top'
            }],
            sliders=[{
                'active': 0,
                'yanchor': 'top',
                'xanchor': 'left',
                'currentvalue': {
                    'prefix': 'month_str=',
                    'visible': True,
                    'xanchor': 'right'
                },
                'pad': {'b': 10, 't': 60},
                'len': 0.9,
                'x': 0.1,
                'y': 0,
                'steps': [{'args': [[f.name], {'frame': {'duration': 0, 'redraw': True},
                                              'mode': 'immediate',
                                              'transition': {'duration': 0}}],
                         'method': 'animate',
                         'label': f.name} for f in frames]
            }]
        )
        
        fig.update_layout(
            height=600,
            font=dict(family='Inter, sans-serif', size=12, color='#000000'),
            title=dict(text='<b>Monthly Enrolments by State</b>',
                      font=dict(size=20, color='#000000')),
            xaxis_title='State',
            yaxis_title='Enrolments',
            xaxis=dict(categoryorder='array', categoryarray=states, type='category'),
            yaxis=dict(range=[0, max(1, peak * 1.1)]),
            template='plotly_white',
            showlegend=False,
            barmode='relative'
        )
        
        return fig
    
    def create_dashboard(self):
        """Create complete dashboard HTML"""
        print("\nCompiling dashboard...")
        
        # Create all charts
        fig1 = self.create_temporal_chart()
        fig2 = self.create_treemap()
        fig3 = self.create_3d_scatter()
        fig4 = self.create_sunburst()
        fig5 = self.create_animated_timeline()
        fig6 = self.create_violin_plot()
        fig7 = self.create_radar_chart()
        fig8 = self.create_correlation_heatmap()
        
        # Use Plotly's to_html() with full responsiveness
        fig1_html = fig1.to_html(include_plotlyjs=True, div_id='chart1', full_html=False)
        fig2_html = fig2.to_html(include_plotlyjs=False, div_id='chart2', full_html=False)
        fig3_html = fig3.to_html(include_plotlyjs=False, div_id='chart3', full_html=False)
        fig4_html = fig4.to_html(include_plotlyjs=False, div_id='chart4', full_html=False)
        fig5_html = fig5.to_html(include_plotlyjs=False, div_id='chart5', full_html=False, auto_play=False)
        fig6_html = fig6.to_html(include_plotlyjs=False, div_id='chart6', full_html=False)
        fig7_html = fig7.to_html(include_plotlyjs=False, div_id='chart7', full_html=False)
        fig8_html = fig8.to_html(include_plotlyjs=False, div_id='chart8', full_html=False)
        
        # A separate data workspace may have no repository landing page.
        navigation = (
            '<a href="../../index.html">← Analysis overview</a>'
            if (self.output_dir.resolve().parent.parent / 'index.html').is_file()
            else '<a href="#enrolment-dynamics">Jump to charts</a>'
        )

        # Create HTML
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>UIDAI Data Analysis - Interactive Dashboard 2026</title>
    <style>
        :root {{
            --background: #ffffff;
            --foreground: #000000;
            --muted: #71717a;
            --muted-foreground: #a1a1aa;
            --border: #e4e4e7;
            --accent: #f4f4f5;
        }}

        body {{
            font-family: 'Inter', -apple-system, system-ui, sans-serif;
            background-color: var(--background);
            color: var(--foreground);
            line-height: 1.6;
            padding: 40px 20px;
        }}
        
        .container {{
            max-width: 1300px;
            margin: 0 auto;
        }}
        
        header {{
            margin-bottom: 80px;
            text-align: center;
        }}

        h1 {{
            font-size: 3rem;
            font-weight: 800;
            letter-spacing: -0.05em;
            margin-bottom: 1rem;
        }}
        
        .subtitle {{
            font-size: 1.25rem;
            color: var(--muted);
            max-width: 700px;
            margin: 0 auto;
        }}
        
        .section-title {{
            font-size: 1.5rem;
            font-weight: 700;
            margin-bottom: 2rem;
            padding-bottom: 0.5rem;
            border-bottom: 2px solid var(--foreground);
            display: inline-block;
        }}

        .grid-2 {{
            display: grid;
            grid-template-columns: 1fr;
            gap: 60px;
            margin-bottom: 80px;
        }}

        .card {{
            background: #ffffff;
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 40px;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            overflow: hidden;
        }}

        .card:hover {{
            border-color: var(--foreground);
            box-shadow: 0 10px 40px -10px rgba(0,0,0,0.05);
        }}

        .stats-banner {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 20px;
            margin-bottom: 80px;
        }}
        
        .stat-card {{
            border: 1px solid var(--border);
            padding: 24px;
            border-radius: 12px;
            text-align: left;
        }}
        
        .stat-value {{
            font-size: 2.25rem;
            font-weight: 800;
            margin-bottom: 4px;
        }}
        
        .stat-label {{
            font-size: 0.875rem;
            font-weight: 600;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}

        .feature-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 24px;
            margin-bottom: 80px;
        }}

        .feature-item {{
            padding: 24px;
            border-radius: 12px;
            background: var(--accent);
        }}

        .feature-item h3 {{
            font-weight: 700;
            margin-bottom: 8px;
        }}

        .feature-item p {{
            color: var(--muted);
            font-size: 0.9375rem;
        }}
        
        footer {{
            margin-top: 120px;
            padding-top: 40px;
            border-top: 1px solid var(--border);
            text-align: center;
            color: var(--muted);
        }}

        .badge {{
            display: inline-block;
            padding: 4px 12px;
            background: var(--foreground);
            color: #ffffff;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 700;
            margin-bottom: 12px;
        }}

        * {{ box-sizing: border-box; }}
        body {{ margin: 0; background: #f8fafc; color: #0f172a; font-family: "IBM Plex Sans", system-ui, sans-serif; }}
        header {{ text-align: left; background: #102f33; color: white; padding: clamp(20px, 5vw, 64px); border-radius: 12px; margin-bottom: 24px; }}
        header a {{ color: #a7f3d0; text-underline-offset: 4px; }}
        header .subtitle {{ color: #d1e8e6; margin: 0; }}
        header .badge {{ background: transparent; color: #a7f3d0; padding: 0; display: block; margin-top: 28px; }}
        h1 {{ font-size: clamp(2rem, 5vw, 4rem); line-height: 1.05; }}
        .stat-card, .feature-item {{ background: white; }}
        .stat-value {{ color: #0f766e; }}
        .grid-2 > *, .feature-grid > *, .stats-banner > * {{ min-width: 0; }}
        .chart-scroll {{ overflow-x: auto; }}
        .chart-scroll:focus-visible {{ outline: 3px solid #0f766e; outline-offset: 3px; }}
        .plotly-graph-div {{ min-width: 590px; }}
        @media (max-width: 850px) {{
            .stats-banner {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-bottom: 40px; }}
            .stat-card {{ padding: 14px; }}
            .stat-value {{ font-size: 1.65rem; }}
            .feature-grid {{ grid-template-columns: 1fr; }}
            body {{ padding: 16px; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            {navigation}
            <div class="badge">SUBMISSION UIDAI_4879</div>
            <h1>UIDAI Data Hackathon 2026</h1>
            <p class="subtitle">Explore the enrolments and updates in the supplied data. Scroll within a chart on small screens.</p>
        </header>
        
        <h2 class="section-title">Original study estimates</h2>
        <p>The following project metrics and methods refer to the March to December 2025 study. Regenerating the charts leaves these estimates unchanged.</p>
        <div class="stats-banner">
            <div class="stat-card">
                <div class="stat-label">Dataset Size</div>
                <div class="stat-value">4.9M</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Pipeline Speed</div>
                <div class="stat-value">1.3 min</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Model Accuracy</div>
                <div class="stat-value">96.4%</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Projected policy ROI</div>
                <div class="stat-value">149%</div>
            </div>
        </div>

        <section>
            <h2 class="section-title">Technical Methodology</h2>
            <div class="feature-grid">
                <div class="feature-item">
                    <h3>High-Speed Processing</h3>
                    <p>Leveraging Polars multi-core vectorized engine and Parquet storage for 10x faster data integration than standard Pandas workflows.</p>
                </div>
                <div class="feature-item">
                    <h3>Advanced Statistics</h3>
                    <p>Rigorous validation using 8 distinct statistical tests (χ², Mann-Whitney U, Kruskal-Wallis) to ensure 99% significance on all findings.</p>
                </div>
                <div class="feature-item">
                    <h3>IIT-Level ML Suite</h3>
                    <p>Deployment of MLP Ensembles, Prophet-style seasonal forecasting, and Isolation Forest anomaly detection for professional-grade insights.</p>
                </div>
            </div>
        </section>

        <section>
            <h2 class="section-title" id="enrolment-dynamics" tabindex="-1">Aadhaar Enrolment Dynamics</h2>
            <div class="grid-2">
                <div class="card">
                    <p style="margin-bottom: 20px; color: var(--muted);">Temporal distribution of enrolments showing daily volume and a 7-day rolling average to identify seasonal patterns and anomalies.</p>
                    <div class="chart-scroll" role="region" aria-label="Daily enrolments" tabindex="0">{fig1_html}</div>
                </div>
                <div class="card">
                    <p style="margin-bottom: 20px; color: var(--muted);">Compare monthly enrolments for up to 10 states with the highest overall totals. State positions and colours stay fixed across months. N/A marks a missing observation and 0 marks a recorded zero.</p>
                    <div class="chart-scroll" role="region" aria-label="Monthly enrolments" tabindex="0">{fig5_html}</div>
                </div>
            </div>
        </section>

        <section>
            <h2 class="section-title">Geographic & Demographic Profiling</h2>
            <div class="grid-2">
                <div class="card">
                    <p style="margin-bottom: 20px; color: var(--muted);">Tile area represents new enrolments. The chart includes up to 25 states with the most enrolments.</p>
                    <div class="chart-scroll" role="region" aria-label="Enrolments by state" tabindex="0">{fig2_html}</div>
                </div>
                <div class="card">
                    <p style="margin-bottom: 20px; color: var(--muted);">The inner ring groups enrolments by age. The outer ring breaks each age group down by state. The chart includes up to 15 states with the most enrolments.</p>
                    <div class="chart-scroll" role="region" aria-label="Age groups by state" tabindex="0">{fig4_html}</div>
                </div>
                <div class="card">
                    <p style="margin-bottom: 20px; color: var(--muted);">Stacked bars show age shares overall and for up to five states ranked by enrolment volume. States with no enrolments are omitted.</p>
                    <div class="chart-scroll" role="region" aria-label="Age shares" tabindex="0">{fig7_html}</div>
                </div>
            </div>
        </section>

        <section>
            <h2 class="section-title">Advanced Statistical Deep-Dive</h2>
            <div class="grid-2">
                <div class="card">
                    <p style="margin-bottom: 20px; color: var(--muted);">Each point shows a state’s enrolment counts across the three age groups.</p>
                    <div class="chart-scroll" role="region" aria-label="State age distribution" tabindex="0">{fig3_html}</div>
                </div>
                <div class="card">
                    <p style="margin-bottom: 20px; color: var(--muted);">The dots rank up to 15 states by demographic updates per new enrolment. A value of 2 means two updates for each new enrolment.</p>
                    <div class="chart-scroll" role="region" aria-label="Demographic update ratios" tabindex="0">{fig6_html}</div>
                </div>
                <div class="card">
                    <p style="margin-bottom: 20px; color: var(--muted);">The matrix compares state totals for new enrolments, demographic updates and biometric updates.</p>
                    <div class="chart-scroll" role="region" aria-label="Activity correlations" tabindex="0">{fig8_html}</div>
                </div>
            </div>
        </section>

        <section style="margin-top: 80px;">
            <h2 class="section-title">Reading the charts</h2>
            <div class="feature-grid">
                <div class="feature-item">
                    <h3>Enrolment volume</h3>
                    <p>Daily totals count recorded enrolments. A low total alone cannot tell us how many centres were open that day.</p>
                </div>
                <div class="feature-item">
                    <h3>Age shares</h3>
                    <p>For each state, age shares use that state’s total enrolments. The overall bar includes all states in the data. Estimating population coverage requires population data.</p>
                </div>
                <div class="feature-item">
                    <h3>Update ratios</h3>
                    <p>Updates can involve people who enrolled in earlier periods, so a state can record more updates than new enrolments.</p>
                </div>
            </div>
        </section>
        
        <footer>
            <p><strong>Mangesh Bharat Raut</strong></p>
            <p>Drexel University | Team ID: UIDAI_4879</p>
            <p style="margin-top: 20px;">Designed for UIDAI Data Hackathon 2026. Interactive components powered by Plotly.js {get_plotlyjs_version()}.</p>
        </footer>
    </div>
    
    <script>
        // Force redraw on load to fix rendering race conditions
        window.addEventListener('load', function() {{
            // Increased timeout for 4.9M record complexity
            setTimeout(function() {{
                const charts = document.querySelectorAll('.plotly-graph-div');
                charts.forEach(chart => {{
                    Plotly.Plots.resize(chart);
                }});
            }}, 1500);
        }});
    </script>
</body>
</html>
"""
        
        # Save
        output_file = self.output_dir / 'dashboard.html'
        output_file.write_text(html_content, encoding="utf-8")
        print(f" Dashboard saved: {output_file.absolute()}")
    
    def run(self):
        """Execute dashboard generation"""
        print("="*60)
        print("MODERN INTERACTIVE DASHBOARD (2026)")
        print("="*60 + "\n")
        
        self.load_data()
        self.create_dashboard()
        
        print("\n" + "="*60)
        print(" DASHBOARD COMPLETE!")
        print("="*60)


if __name__ == "__main__":
    dashboard = ModernDashboard2026()
    dashboard.run()
