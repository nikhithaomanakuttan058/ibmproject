import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

def clean_data(df):
    critical_cols = ['InvoiceNo', 'StockCode', 'Quantity', 'InvoiceDate', 'UnitPrice']
    df = df.dropna(subset=critical_cols)
    df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
    df['UnitPrice'] = pd.to_numeric(df['UnitPrice'], errors='coerce')
    df['CustomerID'] = pd.to_numeric(df['CustomerID'], errors='coerce')
    df = df[df['Quantity'].notna() & df['UnitPrice'].notna()]
    df = df[(df['UnitPrice'] >= 0) & (df['UnitPrice'] < 100000)]
    df['Description'] = df['Description'].astype(str).str.strip()
    df['Country'] = df['Country'].astype(str).str.strip()
    df['InvoiceNo'] = df['InvoiceNo'].astype(str).str.strip()
    df['StockCode'] = df['StockCode'].astype(str).str.strip()
    df = df.drop_duplicates()
    return df.reset_index(drop=True)

def load_data():
    df = pd.read_csv('data.csv', encoding='latin-1', encoding_errors='ignore')
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], format='%m/%d/%Y %H:%M', errors='coerce')
    df = df[df['InvoiceDate'].notna()]
    df = clean_data(df)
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
        return None
    
    df_sales = df[df['IsReturn'] == 0].copy()
    df_returns = df[df['IsReturn'] == 1].copy()
    
    total_revenue = df_sales['TotalPrice'].sum()
    total_transactions = df['InvoiceNo'].nunique()
    aov = total_revenue / total_transactions if total_transactions > 0 else 0
    return_rate = (len(df_returns) / len(df)) * 100 if len(df) > 0 else 0
    
    unique_customers = df_sales['CustomerID'].nunique()
    customer_txns = df_sales.groupby('CustomerID')['InvoiceNo'].nunique()
    repeat_customers = (customer_txns > 1).sum()
    customer_spending = df_sales.groupby('CustomerID')['TotalPrice'].sum()
    
    country_revenue = df_sales.groupby('Country')['TotalPrice'].sum().reset_index()
    country_revenue.columns = ['Country', 'revenue']
    country_revenue = country_revenue.sort_values('revenue', ascending=False).head(10)
    
    hour_series = df_sales['InvoiceHour']
    hour_counts = hour_series.value_counts().reindex(range(24), fill_value=0).sort_index()
    peak_hours = hour_counts.reset_index()
    peak_hours.columns = ['hour', 'transactions']
    
    df_sales_copy = df_sales.copy()
    df_sales_copy['YearMonth'] = df_sales_copy['InvoiceDate'].dt.to_period('M')
    monthly_trend = df_sales_copy.groupby('YearMonth')['TotalPrice'].sum().reset_index()
    monthly_trend['YearMonth'] = monthly_trend['YearMonth'].astype(str)
    monthly_trend.columns = ['month', 'revenue']
    
    top_products = df_sales.groupby(['StockCode', 'Description']).agg({
        'TotalPrice': 'sum',
        'Quantity': 'sum',
        'InvoiceNo': 'nunique'
    }).reset_index()
    top_products.columns = ['StockCode', 'Description', 'revenue', 'quantity_sold', 'num_orders']
    top_products = top_products.sort_values('revenue', ascending=False).head(20)
    
    # Returned items
    returned_items = df_returns.groupby(['StockCode', 'Description']).agg({
        'Quantity': lambda x: abs(x).sum(),
        'InvoiceNo': 'nunique'
    }).reset_index()
    returned_items.columns = ['StockCode', 'Description', 'quantity_returned', 'num_returns']
    returned_items = returned_items.sort_values('quantity_returned', ascending=False).head(5)
    
    # Sales funnel
    total_visitors = df['CustomerID'].nunique() if df['CustomerID'].notna().sum() > 0 else 1
    total_customers = df_sales['CustomerID'].nunique()
    repeat_cust = (customer_txns > 1).sum()
    funnel_data = pd.DataFrame({
        'stage': ['All Customers', 'Made Purchase', 'Multiple Items', 'Repeat Customers'],
        'count': [total_visitors, total_customers, min(len(df_sales), total_customers*10), repeat_cust]
    })
    
    # Spending tiers
    spending_tiers = pd.cut(customer_spending, bins=[0, 100, 500, 1000, 5000, float('inf')],
                            labels=['$0-100', '$100-500', '$500-1k', '$1k-5k', '$5k+'])
    tier_dist = spending_tiers.value_counts().reset_index()
    tier_dist.columns = ['tier', 'customers']
    tier_dist = tier_dist.sort_values('tier')
    
    # Day of week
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

def material_palette():
    return [
        '#3f51b5', '#ff4081', '#2196f3', '#4caf50', '#ff9800', '#9c27b0',
        '#f44336', '#00bcd4', '#cddc39', '#673ab7', '#009688', '#ffc107',
        '#e91e63', '#03a9f4', '#8bc34a', '#ff5722'
    ]

def create_fun_chart(df, chart_type, x, y, title, color=None, size=None):
    if chart_type == "bar":
        fig = px.bar(df, x=x, y=y, color=color, title=title,
                     color_discrete_sequence=material_palette(), text_auto=True)
        fig.update_layout(bargap=0.15)
    elif chart_type == "hbar":
        fig = px.bar(df, x=x, y=y, color=color, title=title, orientation='h',
                     color_discrete_sequence=material_palette(), text_auto=True)
        fig.update_layout(bargap=0.15)
    elif chart_type == "scatter":
        fig = px.scatter(df, x=x, y=y, color=color, size=size, title=title,
                        color_discrete_sequence=material_palette(), opacity=0.8)
    elif chart_type == "line":
        fig = px.line(df, x=x, y=y, title=title, markers=True,
                     color_discrete_sequence=material_palette())
    else:
        fig = px.histogram(df, x=x, title=title, nbins=40,
                          color_discrete_sequence=material_palette())

    fig.update_layout(
        template="plotly_white", height=500, title_x=0.5, title_xanchor='center',
        title_font=dict(size=20, color="#233042", family="Roboto, Arial, sans-serif", weight=600),
        font=dict(family="Roboto, Arial, sans-serif", size=13, color="#233042"),
        paper_bgcolor="#ffffff", plot_bgcolor="#f8f9fa",
        margin=dict(t=80, b=80, l=80, r=60), hovermode="closest", autosize=True,
        showlegend=True, legend=dict(orientation='v', yanchor='top', y=0.98,
                                     xanchor='right', x=0.98, bgcolor='rgba(255,255,255,0.8)',
                                     bordercolor='#ddd', borderwidth=1)
    )
    
    fig.update_xaxes(tickangle=30, showgrid=True, gridcolor='rgba(200,200,200,0.3)',
                     gridwidth=1, zeroline=False, showline=True, linecolor='#ddd', linewidth=2)
    fig.update_yaxes(showgrid=True, gridcolor='rgba(200,200,200,0.3)', gridwidth=1,
                     zeroline=False, showline=True, linecolor='#ddd', linewidth=2)
    
    if y == 'revenue':
        fig.update_yaxes(tickprefix='$', separatethousands=True)
    if x == 'revenue':
        fig.update_xaxes(tickprefix='$', separatethousands=True)
    
    fig.update_traces(marker_line_width=0.5, marker_line_color='#ffffff')
    return fig

def create_kpi_overview(analysis, title_suffix):
    palette = material_palette()
    metrics = [
        {'title': 'Total Revenue', 'value': analysis['total_revenue'],
         'number': {'valueformat': ",.2f", 'prefix': '$', 'font': {'size': 36, 'color': palette[0]}},
         'title_color': palette[0]},
        {'title': 'Total Transactions', 'value': analysis['total_transactions'],
         'number': {'valueformat': ",.0f", 'font': {'size': 36, 'color': palette[1]}},
         'title_color': palette[1]},
        {'title': 'Unique Customers', 'value': analysis['unique_customers'],
         'number': {'valueformat': ",.0f", 'font': {'size': 36, 'color': palette[2]}},
         'title_color': palette[2]},
        {'title': 'Repeat Customers', 'value': analysis['repeat_customers'],
         'number': {'valueformat': ",.0f", 'font': {'size': 36, 'color': palette[3]}},
         'title_color': palette[3]},
        {'title': 'Average Order Value', 'value': analysis['aov'],
         'number': {'valueformat': ",.2f", 'prefix': '$', 'font': {'size': 36, 'color': palette[4]}},
         'title_color': palette[4]},
        {'title': 'Return Rate', 'value': analysis['return_rate'],
         'number': {'valueformat': ",.2f", 'suffix': '%', 'font': {'size': 36, 'color': palette[5]}},
         'title_color': palette[5]}
    ]
    
    if isinstance(analysis['peak_hours'], pd.DataFrame) and not analysis['peak_hours'].empty:
        peak_idx = analysis['peak_hours']['transactions'].idxmax()
        peak_row = analysis['peak_hours'].iloc[peak_idx]
        metrics.append({
            'title': f"Peak Hour {int(peak_row['hour'])}:00",
            'value': peak_row['transactions'],
            'number': {'valueformat': ",.0f", 'font': {'size': 36, 'color': palette[6]}},
            'title_color': palette[6]
        })
    
    if isinstance(analysis['country_revenue'], pd.DataFrame) and not analysis['country_revenue'].empty:
        top_country = analysis['country_revenue'].iloc[0]
        country_name = str(top_country['Country'])
        metrics.append({
            'title': f"Top Country {country_name}",
            'value': top_country['revenue'],
            'number': {'valueformat': ",.2f", 'prefix': '$', 'font': {'size': 36, 'color': palette[7]}},
            'title_color': palette[7]
        })
    
    rows, cols = 2, 4
    fig = make_subplots(rows=rows, cols=cols,
                        specs=[[{"type": "indicator"} for _ in range(cols)] for _ in range(rows)],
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
            row=row, col=col
        )
    
    fig.update_layout(
        template="plotly_white", height=600,
        title=f"Key Performance Overview {title_suffix}",
        title_x=0.5, title_font=dict(size=20, color="#233042", family="Roboto, Arial, sans-serif", weight=600),
        font=dict(family="Roboto, Arial, sans-serif", size=13, color="#233042"),
        paper_bgcolor="#ffffff", margin=dict(t=90, b=60, l=50, r=50)
    )
    return fig

if __name__ == '__main__':
    print("Loading data...")
    df = load_data()
    print(f"Loaded {len(df)} rows")
    
    print("Analyzing...")
    analysis = analyze_data(df)
    
    if analysis is None:
        print("No data to analyze")
        exit(1)
    
    os.makedirs('charts', exist_ok=True)
    
    print("Generating charts...")
    
    kpi_fig = create_kpi_overview(analysis, "(All Products)")
    kpi_fig.write_html('charts/kpi_overview.html')
    kpi_fig.show()
    
    country_fig = create_fun_chart(analysis['country_revenue'], "bar", "Country", "revenue",
                                    "Top Countries by Revenue", color="Country")
    country_fig.write_html('charts/country_revenue.html')
    country_fig.show()
    
    peak_hours_fig = create_fun_chart(analysis['peak_hours'], "line", "hour", "transactions",
                                       "Purchases by Hour")
    peak_hours_fig.write_html('charts/peak_hours.html')
    peak_hours_fig.show()
    
    product_fig = create_fun_chart(analysis['top_products'], "scatter", "num_orders", "revenue",
                                    "Top Products Performance", size="quantity_sold")
    product_fig.write_html('charts/top_products.html')
    product_fig.show()
    
    monthly_fig = create_fun_chart(analysis['monthly_trend'], "line", "month", "revenue",
                                    "Monthly Revenue Trend")
    monthly_fig.write_html('charts/monthly_trend.html')
    monthly_fig.show()
    
    spending_fig = create_fun_chart(analysis['customer_spending'].reset_index(), "hist",
                                     "TotalPrice", None, "Customer Lifetime Value Distribution")
    spending_fig.write_html('charts/customer_spending.html')
    spending_fig.show()
    
    # Sales funnel
    funnel_fig = px.funnel(analysis['funnel_data'], x='count', y='stage',
                          title="Sales Funnel", color_discrete_sequence=material_palette())
    funnel_fig.update_layout(template="plotly_white", height=500, title_x=0.5,
                            title_font=dict(size=20, color="#233042"),
                            font=dict(size=13, color="#233042"))
    funnel_fig.write_html('charts/sales_funnel.html')
    funnel_fig.show()
    
    # Returned items
    returned_fig = create_fun_chart(analysis['returned_items'], "bar", "Description",
                                    "quantity_returned", "Top 5 Most Returned Items", color="Description")
    returned_fig.update_layout(showlegend=False, height=600)
    returned_fig.write_html('charts/returned_items.html')
    returned_fig.show()
    
    # Spending tiers
    tiers_fig = px.pie(analysis['spending_tiers'], values='customers', names='tier',
                      title="Customer Spending Distribution", color_discrete_sequence=material_palette(), hole=0.4)
    tiers_fig.update_layout(template="plotly_white", height=500, title_x=0.5,
                           title_font=dict(size=20, color="#233042"))
    tiers_fig.write_html('charts/spending_tiers.html')
    tiers_fig.show()
    
    # Day of week
    dow_fig = create_fun_chart(analysis['day_of_week'], "bar", "day", "revenue",
                               "Revenue by Day of Week", color="day")
    dow_fig.write_html('charts/day_of_week.html')
    dow_fig.show()
    
    print("\nCharts saved to 'charts/' folder and displayed")
    print(f"Total Revenue: ${analysis['total_revenue']:,.2f}")
    print(f"Total Transactions: {analysis['total_transactions']:,}")
    print(f"Unique Customers: {analysis['unique_customers']:,}")

