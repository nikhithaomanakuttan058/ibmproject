from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime
import hashlib
import os

app = Flask(__name__)
app.secret_key = 'a_very_secure_and_long_secret_key_for_session_management'

ADMIN_USERNAME = 'admin'
ADMIN_PASSWORD = hashlib.md5('admin123'.encode()).hexdigest()

# Global cache for dataframe and product list (loaded once on startup)
DATA_CACHE = None
PRODUCT_LIST_CACHE = None

def initialize_cache():
    global DATA_CACHE, PRODUCT_LIST_CACHE
    if DATA_CACHE is None:
        print("Loading data from CSV (one-time operation)...")
        DATA_CACHE = load_data()
        PRODUCT_LIST_CACHE = sorted(DATA_CACHE['StockCode'].unique().tolist()) if len(DATA_CACHE) > 0 else []
        print(f"Cache initialized: {len(DATA_CACHE)} rows, {len(PRODUCT_LIST_CACHE)} unique products.") 

# ----------------- DATA FUNCTIONS -----------------

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Remove rows with missing critical fields
    critical_cols = ['InvoiceNo', 'StockCode', 'Quantity', 'InvoiceDate', 'UnitPrice']
    df = df.dropna(subset=critical_cols)
    
    # Ensure numeric types
    df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
    df['UnitPrice'] = pd.to_numeric(df['UnitPrice'], errors='coerce')
    df['CustomerID'] = pd.to_numeric(df['CustomerID'], errors='coerce')
    
    # Drop invalid numeric rows
    df = df[df['Quantity'].notna() & df['UnitPrice'].notna()]
    df = df[(df['UnitPrice'] >= 0) & (df['UnitPrice'] < 100000)]
    
    # Clean text fields
    df['Description'] = df['Description'].astype(str).str.strip()
    df['Country'] = df['Country'].astype(str).str.strip()
    df['InvoiceNo'] = df['InvoiceNo'].astype(str).str.strip()
    df['StockCode'] = df['StockCode'].astype(str).str.strip()
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    return df.reset_index(drop=True)

def load_data():
    if not os.path.exists('data.csv'):
        print("WARNING: 'data.csv' not found. Cannot proceed.")
        return pd.DataFrame()
    
    df = pd.read_csv('data.csv', encoding='latin-1', encoding_errors='ignore')
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], format='%m/%d/%Y %H:%M', errors='coerce')
    df = df[df['InvoiceDate'].notna()]
    df = clean_data(df)
    
    # Feature Engineering
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    df['IsReturn'] = (df['Quantity'] < 0).astype(int)
    df['InvoiceYear'] = df['InvoiceDate'].dt.year
    df['InvoiceMonth'] = df['InvoiceDate'].dt.month
    df['InvoiceDay'] = df['InvoiceDate'].dt.day
    df['InvoiceHour'] = df['InvoiceDate'].dt.hour
    df['DayOfWeek'] = df['InvoiceDate'].dt.day_name()
    
    return df

def analyze_data(df):
    if len(df) == 0:
        return {
            'total_revenue': 0, 'total_transactions': 0, 'aov': 0, 'return_rate': 0,
            'unique_customers': 0, 'repeat_customers': 0,
            'country_revenue': pd.DataFrame({'Country': [], 'revenue': []}),
            'peak_hours': pd.DataFrame({'hour': list(range(24)), 'transactions': [0]*24}),
            'top_products': pd.DataFrame(),
            'customer_spending': pd.Series(dtype=float),
            'monthly_trend': pd.DataFrame(),
            'returned_items': pd.DataFrame(),
            'funnel_data': pd.DataFrame({'stage': [], 'count': []}),
            'spending_tiers': pd.DataFrame({'tier': [], 'customers': []}),
            'day_of_week': pd.DataFrame({'day': [], 'revenue': []})
        }
    
    # Transaction-level
    df_sales = df[df['IsReturn'] == 0].copy()
    df_returns = df[df['IsReturn'] == 1].copy()
    
    total_revenue = df_sales['TotalPrice'].sum()
    total_transactions = df['InvoiceNo'].nunique()
    aov = total_revenue / total_transactions if total_transactions > 0 else 0
    return_rate = (len(df_returns) / len(df)) * 100 if len(df) > 0 else 0
    
    # Customer analysis
    unique_customers = df_sales['CustomerID'].nunique()
    customer_txns = df_sales.groupby('CustomerID')['InvoiceNo'].nunique()
    repeat_customers = (customer_txns > 1).sum()
    customer_spending = df_sales.groupby('CustomerID')['TotalPrice'].sum()
    
    # Country analysis
    country_revenue = df_sales.groupby('Country')['TotalPrice'].sum().reset_index()
    country_revenue.columns = ['Country', 'revenue']
    country_revenue = country_revenue.sort_values('revenue', ascending=False).head(10)
    
    # Time-based: Peak hours
    hour_series = df_sales['InvoiceHour']
    hour_counts = hour_series.value_counts().reindex(range(24), fill_value=0).sort_index()
    peak_hours = hour_counts.reset_index()
    peak_hours.columns = ['hour', 'transactions']
    
    # Monthly trend
    df_sales_copy = df_sales.copy()
    df_sales_copy['YearMonth'] = df_sales_copy['InvoiceDate'].dt.to_period('M')
    monthly_trend = df_sales_copy.groupby('YearMonth')['TotalPrice'].sum().reset_index()
    monthly_trend['YearMonth'] = monthly_trend['YearMonth'].astype(str)
    monthly_trend.columns = ['month', 'revenue']
    
    # Product analysis
    top_products = df_sales.groupby(['StockCode', 'Description']).agg({
        'TotalPrice': 'sum',
        'Quantity': 'sum',
        'InvoiceNo': 'nunique'
    }).reset_index()
    top_products.columns = ['StockCode', 'Description', 'revenue', 'quantity_sold', 'num_orders']
    top_products = top_products.sort_values('revenue', ascending=False).head(20)
    
    # Returned items analysis
    returned_items = df_returns.groupby(['StockCode', 'Description']).agg({
        'Quantity': lambda x: abs(x).sum(),
        'InvoiceNo': 'nunique'
    }).reset_index()
    returned_items.columns = ['StockCode', 'Description', 'quantity_returned', 'num_returns']
    returned_items = returned_items.sort_values('quantity_returned', ascending=False).head(5)
    
    # Sales funnel - customer journey stages
    total_visitors = df['CustomerID'].nunique() if df['CustomerID'].notna().sum() > 0 else 1
    total_customers = df_sales['CustomerID'].nunique()
    total_orders = df_sales['InvoiceNo'].nunique()
    total_items = len(df_sales)
    repeat_cust = (customer_txns > 1).sum()
    
    funnel_data = pd.DataFrame({
        'stage': ['All Customers', 'Made Purchase', 'Multiple Items', 'Repeat Customers'],
        'count': [total_visitors, total_customers, min(total_items, total_customers*10), repeat_cust]
    })
    
    # Customer spending tiers
    spending_tiers = pd.cut(customer_spending, bins=[0, 100, 500, 1000, 5000, float('inf')],
                            labels=['$0-100', '$100-500', '$500-1k', '$1k-5k', '$5k+'])
    tier_dist = spending_tiers.value_counts().reset_index()
    tier_dist.columns = ['tier', 'customers']
    tier_dist = tier_dist.sort_values('tier')
    
    # Day of week analysis
    dow_sales = df_sales.groupby('DayOfWeek')['TotalPrice'].sum().reset_index()
    dow_sales.columns = ['day', 'revenue']
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    dow_sales['day'] = pd.Categorical(dow_sales['day'], categories=day_order, ordered=True)
    dow_sales = dow_sales.sort_values('day')
    
    return {
        'total_revenue': total_revenue,
        'total_transactions': total_transactions,
        'aov': aov,
        'return_rate': return_rate,
        'unique_customers': unique_customers,
        'repeat_customers': repeat_customers,
        'country_revenue': country_revenue,
        'peak_hours': peak_hours,
        'top_products': top_products,
        'customer_spending': customer_spending,
        'monthly_trend': monthly_trend,
        'returned_items': returned_items,
        'funnel_data': funnel_data,
        'spending_tiers': tier_dist,
        'day_of_week': dow_sales
    }

# ----------------- FUN CHARTS -----------------

def material_palette():
    # Material Design color palette - vibrant and modern
    return [
        '#3f51b5',  # Indigo
        '#ff4081',  # Pink
        '#2196f3',  # Blue
        '#4caf50',  # Green
        '#ff9800',  # Orange
        '#9c27b0',  # Purple
        '#f44336',  # Red
        '#00bcd4',  # Cyan
        '#cddc39',  # Lime
        '#673ab7',  # Deep Purple
        '#009688',  # Teal
        '#ffc107',  # Amber
        '#e91e63',  # Pink Deep
        '#03a9f4',  # Light Blue
        '#8bc34a',  # Light Green
        '#ff5722'   # Deep Orange
    ]

def create_fun_chart(df, chart_type, x, y, title, color=None, size=None):
    palette = material_palette()
    
    if chart_type == "bar":
        fig = px.bar(
            df, x=x, y=y, color=color, title=title,
            color_discrete_sequence=palette, text_auto='.2s'
        )
        fig.update_layout(bargap=0.2, bargroupgap=0.1)
        fig.update_traces(marker_line_width=0, textposition='outside')
    elif chart_type == "hbar":
        fig = px.bar(
            df, x=x, y=y, color=color, title=title, orientation='h',
            color_discrete_sequence=palette, text_auto='.2s'
        )
        fig.update_layout(bargap=0.2)
        fig.update_traces(marker_line_width=0, textposition='outside')
    elif chart_type == "scatter":
        fig = px.scatter(
            df, x=x, y=y, color=color, size=size, title=title,
            color_discrete_sequence=palette, opacity=0.8, size_max=60
        )
        fig.update_traces(marker=dict(line=dict(width=2, color='white')))
    elif chart_type == "line":
        fig = px.line(
            df, x=x, y=y, title=title, markers=True,
            color_discrete_sequence=palette
        )
        fig.update_traces(line=dict(width=3), marker=dict(size=8, line=dict(width=2, color='white')))
    else:
        fig = px.histogram(
            df, x=x, title=title, nbins=30,
            color_discrete_sequence=palette
        )
        fig.update_traces(marker_line_width=0)

    # Material Design layout
    fig.update_layout(
        template="plotly_white",
        height=500,
        title_x=0.5,
        title_xanchor='center',
        title_font=dict(size=18, color="rgba(0,0,0,0.87)", family="Roboto, sans-serif"),
        font=dict(family="Roboto, sans-serif", size=12, color="rgba(0,0,0,0.87)"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#fafafa",
        margin=dict(t=60, b=60, l=70, r=40),
        hovermode="closest",
        autosize=True,
        showlegend=True,
        legend=dict(
            orientation='v',
            yanchor='top',
            y=1,
            xanchor='left',
            x=1.02,
            bgcolor='rgba(255,255,255,0.95)',
            bordercolor='rgba(0,0,0,0.12)',
            borderwidth=1,
            font=dict(size=11)
        ),
        modebar=dict(bgcolor='rgba(0,0,0,0)', orientation='v')
    )

    # Material Design axis styling
    fig.update_xaxes(
        tickangle=-45,
        showgrid=True,
        gridcolor='rgba(0,0,0,0.08)',
        gridwidth=1,
        zeroline=False,
        showline=True,
        linecolor='rgba(0,0,0,0.12)',
        linewidth=1,
        tickfont=dict(size=11)
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor='rgba(0,0,0,0.08)',
        gridwidth=1,
        zeroline=True,
        zerolinecolor='rgba(0,0,0,0.12)',
        zerolinewidth=1,
        showline=True,
        linecolor='rgba(0,0,0,0.12)',
        linewidth=1,
        tickfont=dict(size=11)
    )

    # Currency formatting
    if (y == 'revenue' or y == 'quantity_returned'):
        if y == 'revenue':
            fig.update_yaxes(tickprefix='$', separatethousands=True)
    if (x == 'revenue'):
        fig.update_xaxes(tickprefix='$', separatethousands=True)

    return fig


def create_kpi_overview(analysis, title_suffix):
    palette = material_palette()
    metrics = []

    metrics.append({
        'title': 'Total Revenue',
        'value': analysis['total_revenue'],
        'number': {
            'valueformat': ",.2f",
            'prefix': '$',
            'font': {'size': 36, 'color': palette[0]}
        },
        'title_color': palette[0]
    })

    metrics.append({
        'title': 'Total Transactions',
        'value': analysis['total_transactions'],
        'number': {
            'valueformat': ",.0f",
            'font': {'size': 36, 'color': palette[1]}
        },
        'title_color': palette[1]
    })

    metrics.append({
        'title': 'Unique Customers',
        'value': analysis['unique_customers'],
        'number': {
            'valueformat': ",.0f",
            'font': {'size': 36, 'color': palette[2]}
        },
        'title_color': palette[2]
    })

    metrics.append({
        'title': 'Repeat Customers',
        'value': analysis['repeat_customers'],
        'number': {
            'valueformat': ",.0f",
            'font': {'size': 36, 'color': palette[3]}
        },
        'title_color': palette[3]
    })

    metrics.append({
        'title': 'Average Order Value',
        'value': analysis['aov'],
        'number': {
            'valueformat': ",.2f",
            'prefix': '$',
            'font': {'size': 36, 'color': palette[4]}
        },
        'title_color': palette[4]
    })

    metrics.append({
        'title': 'Return Rate',
        'value': analysis['return_rate'],
        'number': {
            'valueformat': ",.2f",
            'suffix': '%',
            'font': {'size': 36, 'color': palette[5]}
        },
        'title_color': palette[5]
    })

    peak_row = None
    if isinstance(analysis['peak_hours'], pd.DataFrame) and not analysis['peak_hours'].empty:
        peak_idx = analysis['peak_hours']['transactions'].idxmax()
        peak_row = analysis['peak_hours'].iloc[peak_idx]

    if peak_row is not None:
        metrics.append({
            'title': f"Peak Hour {int(peak_row['hour'])}:00",
            'value': peak_row['transactions'],
            'number': {
                'valueformat': ",.0f",
                'font': {'size': 36, 'color': palette[6]}
            },
            'title_color': palette[6]
        })

    top_country = None
    if isinstance(analysis['country_revenue'], pd.DataFrame) and not analysis['country_revenue'].empty:
        top_country = analysis['country_revenue'].iloc[0]

    if top_country is not None:
        country_name = str(top_country['Country'])
        metrics.append({
            'title': f"Top Country {country_name}",
            'value': top_country['revenue'],
            'number': {
                'valueformat': ",.2f",
                'prefix': '$',
                'font': {'size': 36, 'color': palette[7]}
            },
            'title_color': palette[7]
        })

    rows = 2
    cols = 4
    fig = make_subplots(rows=rows, cols=cols, specs=[[{"type": "indicator"} for _ in range(cols)] for _ in range(rows)],
                        horizontal_spacing=0.12, vertical_spacing=0.2)

    for idx, metric in enumerate(metrics):
        row = idx // cols + 1
        col = idx % cols + 1
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=float(metric['value']) if metric['value'] is not None else 0,
                number=metric['number'],
                title={'text': metric['title'], 'font': {'size': 16, 'color': metric['title_color']}}
            ),
            row=row,
            col=col
        )

    fig.update_layout(
        template="plotly_white",
        height=600,
        title=f"Key Performance Overview {title_suffix}",
        title_x=0.5,
        title_font=dict(size=18, color="rgba(0,0,0,0.87)", family="Roboto, sans-serif"),
        font=dict(family="Roboto, sans-serif", size=12, color="rgba(0,0,0,0.87)"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#fafafa",
        margin=dict(t=70, b=50, l=40, r=40)
    )

    return fig

# ----------------- ROUTES -----------------

@app.route('/')
def index():
    if 'username' not in session:
        return redirect(url_for('login'))
    return redirect(url_for('dashboard'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'username' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form['username']
        password_hash = hashlib.md5(request.form['password'].encode()).hexdigest()
        if username == ADMIN_USERNAME and password_hash == ADMIN_PASSWORD:
            session['username'] = username
            return redirect(url_for('dashboard'))
        else:
            return render_template('login.html', error='Invalid credentials. (Hint: admin / admin123)')
    return render_template('login.html', error=None)

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

@app.route('/dashboard', methods=['GET', 'POST'])
def dashboard():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    try:
        initialize_cache()
        if DATA_CACHE is None or len(DATA_CACHE) == 0:
            return render_template('error.html', error_message="Data not loaded. Check data.csv exists.")
        
        df = DATA_CACHE.copy()
        
        selected_product = request.form.get('product_id') if request.method == 'POST' else request.args.get('product_id')

        if selected_product and selected_product != "all":
            df = df[df['StockCode'] == selected_product]
            analysis = analyze_data(df)
            title_suffix = f" (Product: {selected_product})"
        else:
            selected_product = "all"
            analysis = analyze_data(df)
            title_suffix = " (All Products)"

        product_list = PRODUCT_LIST_CACHE

        kpi_fig = create_kpi_overview(analysis, title_suffix)

        # Customer Spending Distribution
        spending_fig = create_fun_chart(
            analysis['customer_spending'].reset_index(),
            "hist",
            "TotalPrice",
            None,
            f"Customer Lifetime Value Distribution {title_suffix}"
        )

        # Country Revenue
        country_fig = create_fun_chart(
            analysis['country_revenue'],
            "bar",
            "Country",
            "revenue",
            f"Top Countries by Revenue {title_suffix}",
            color="Country"
        )

        # Peak Hours
        peak_hours_fig = create_fun_chart(
            analysis['peak_hours'],
            "line",
            "hour",
            "transactions",
            f"Purchases by Hour {title_suffix}"
        )

        # Top Products Scatter
        product_fig = create_fun_chart(
            analysis['top_products'],
            "scatter",
            "num_orders",
            "revenue",
            f"Top Products Performance {title_suffix}",
            size="quantity_sold"
        )

        # Monthly Revenue Trend
        monthly_fig = create_fun_chart(
            analysis['monthly_trend'],
            "line",
            "month",
            "revenue",
            f"Monthly Revenue Trend {title_suffix}"
        )
        
        # Sales Funnel
        funnel_fig = px.funnel(
            analysis['funnel_data'],
            x='count',
            y='stage',
            title=f"Sales Funnel {title_suffix}",
            color_discrete_sequence=material_palette()
        )
        funnel_fig.update_layout(
            template="plotly_white", height=500, title_x=0.5,
            title_font=dict(size=18, color="rgba(0,0,0,0.87)", family="Roboto, sans-serif"),
            font=dict(family="Roboto, sans-serif", size=12, color="rgba(0,0,0,0.87)"),
            paper_bgcolor="#ffffff", plot_bgcolor="#fafafa",
            margin=dict(t=60, b=60, l=70, r=40)
        )
        funnel_fig.update_traces(marker=dict(line=dict(width=0)), textposition='inside', textfont=dict(size=13))
        
        # Returned Items
        returned_fig = create_fun_chart(
            analysis['returned_items'],
            "bar",
            "Description",
            "quantity_returned",
            f"Top 5 Most Returned Items {title_suffix}",
            color="Description"
        )
        returned_fig.update_layout(showlegend=False, height=600)
        
        # Spending Tiers
        tiers_fig = px.pie(
            analysis['spending_tiers'],
            values='customers',
            names='tier',
            title=f"Customer Spending Distribution {title_suffix}",
            color_discrete_sequence=material_palette(),
            hole=0.4
        )
        tiers_fig.update_layout(
            template="plotly_white", height=500, title_x=0.5,
            title_font=dict(size=18, color="rgba(0,0,0,0.87)", family="Roboto, sans-serif"),
            font=dict(family="Roboto, sans-serif", size=12, color="rgba(0,0,0,0.87)"),
            paper_bgcolor="#ffffff",
            margin=dict(t=60, b=60, l=40, r=40)
        )
        tiers_fig.update_traces(
            textposition='inside', 
            textfont=dict(size=12, color='white'),
            marker=dict(line=dict(color='white', width=2)),
            pull=[0.05, 0, 0, 0, 0]
        )
        
        # Day of Week
        dow_fig = create_fun_chart(
            analysis['day_of_week'],
            "bar",
            "day",
            "revenue",
            f"Revenue by Day of Week {title_suffix}",
            color="day"
        )

        kpi_html = kpi_fig.to_html(full_html=False, include_plotlyjs='cdn', config={"responsive": True})
        spending_html = spending_fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})
        country_html = country_fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})
        peak_hours_html = peak_hours_fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})
        product_html = product_fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})
        monthly_html = monthly_fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})
        funnel_html = funnel_fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})
        returned_html = returned_fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})
        tiers_html = tiers_fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})
        dow_html = dow_fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})
        
        return render_template(
            'dashboard.html',
            product_list=product_list,
            selected_product=selected_product,
            analysis=analysis,
            kpi_plot=kpi_html,
            spending_plot=spending_html,
            country_plot=country_html,
            peak_hours_plot=peak_hours_html,
            product_plot=product_html,
            monthly_plot=monthly_html,
            funnel_plot=funnel_html,
            returned_plot=returned_html,
            tiers_plot=tiers_html,
            dow_plot=dow_html
        )
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return render_template('error.html', error_message=str(e))

@app.route('/error')
def error_page():
    return render_template('error.html', error_message="An unknown error occurred.")

if __name__ == '__main__':
    # Initialize cache before starting the app
    initialize_cache()
    app.run(debug=True)
