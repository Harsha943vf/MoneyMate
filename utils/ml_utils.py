import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from models import db, Transaction, Category

def get_transaction_data(user_id, days=90):
    """Get transaction data for the specified user and time period"""
    # Calculate start date
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=days)
    
    # Query transactions
    transactions = Transaction.query.filter(
        Transaction.user_id == user_id,
        Transaction.date >= start_date,
        Transaction.date <= end_date
    ).order_by(Transaction.date).all()
    
    # Convert to DataFrame
    data = []
    for t in transactions:
        data.append({
            'date': t.date,
            'amount': t.amount,
            'type': t.type,
            'category': t.category.name,
            'category_id': t.category_id
        })
    
    df = pd.DataFrame(data)
    
    # If no data, return empty DataFrame with expected columns
    if df.empty:
        return pd.DataFrame(columns=['date', 'amount', 'type', 'category', 'category_id'])
    
    return df

def predict_spending(user_id):
    """Predict future spending using past data"""
    # Get transaction data
    df = get_transaction_data(user_id)
    
    # Filter for expenses only
    expenses_df = df[df['type'] == 'expense']
    
    if len(expenses_df) < 10:
        return {
            'status': 'error',
            'message': 'Not enough data for prediction. Need at least 10 expense transactions.'
        }
    
    # Aggregate by day
    expenses_df['date'] = pd.to_datetime(expenses_df['date'])
    daily_expenses = expenses_df.groupby(expenses_df['date'].dt.date)['amount'].sum().reset_index()
    daily_expenses['day_index'] = range(len(daily_expenses))
    
    # Prepare data for prediction
    X = daily_expenses['day_index'].values.reshape(-1, 1)
    y = daily_expenses['amount'].values
    
    # Train linear regression model
    model = LinearRegression()
    model.fit(X, y)
    
    # Predict next 7 days
    next_days = np.array(range(len(daily_expenses), len(daily_expenses) + 7)).reshape(-1, 1)
    predictions = model.predict(next_days)
    
    # Ensure predictions are positive
    predictions = np.maximum(predictions, 0)
    
    # Prepare result
    last_date = daily_expenses['date'].iloc[-1]
    forecast_dates = [(last_date + timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(7)]
    
    result = {
        'status': 'success',
        'dates': forecast_dates,
        'predictions': predictions.tolist(),
        'total_predicted': round(sum(predictions), 2),
        'average_predicted': round(np.mean(predictions), 2),
        'method': 'linear_regression'
    }
    
    # Try ARIMA if enough data points
    if len(daily_expenses) >= 14:
        try:
            # Fit ARIMA model
            arima_model = ARIMA(y, order=(1, 1, 1))
            arima_result = arima_model.fit()
            
            # Forecast next 7 days
            arima_forecast = arima_result.forecast(steps=7)
            
            # Ensure predictions are positive
            arima_forecast = np.maximum(arima_forecast, 0)
            
            result['arima_predictions'] = arima_forecast.tolist()
            result['arima_total'] = round(sum(arima_forecast), 2)
            result['arima_average'] = round(np.mean(arima_forecast), 2)
            result['method'] = 'arima'
        except Exception as e:
            # Fall back to linear regression if ARIMA fails
            pass
    
    return result

def detect_anomalies(user_id):
    """Detect anomalous spending patterns"""
    # Get transaction data
    df = get_transaction_data(user_id)
    
    # Filter for expenses only
    expenses_df = df[df['type'] == 'expense']
    
    if len(expenses_df) < 10:
        return {
            'status': 'error',
            'message': 'Not enough data for anomaly detection. Need at least 10 expense transactions.'
        }
    
    # Prepare data for anomaly detection
    X = expenses_df[['amount']].values
    
    # Train isolation forest model
    model = IsolationForest(contamination=0.05, random_state=42)
    expenses_df['anomaly'] = model.fit_predict(X)
    
    # Get anomalous transactions (anomaly == -1)
    anomalies = expenses_df[expenses_df['anomaly'] == -1]
    
    # Prepare result
    result = {
        'status': 'success',
        'count': len(anomalies),
        'anomalies': []
    }
    
    for _, row in anomalies.iterrows():
        result['anomalies'].append({
            'date': row['date'].strftime('%Y-%m-%d'),
            'amount': row['amount'],
            'category': row['category']
        })
    
    # Sort by amount descending
    result['anomalies'] = sorted(result['anomalies'], key=lambda x: x['amount'], reverse=True)
    
    return result

def suggest_savings_plan(user_id):
    """Suggest savings plan based on spending patterns"""
    # Get transaction data
    df = get_transaction_data(user_id, days=180)  # Use more historical data
    
    # Filter for expenses only
    expenses_df = df[df['type'] == 'expense']
    income_df = df[df['type'] == 'income']
    
    if len(expenses_df) < 10 or len(income_df) < 2:
        return {
            'status': 'error',
            'message': 'Not enough data for savings plan. Need more transaction history.'
        }
    
    # Calculate monthly income and expenses
    expenses_df['date'] = pd.to_datetime(expenses_df['date'])
    income_df['date'] = pd.to_datetime(income_df['date'])
    
    expenses_df['month'] = expenses_df['date'].dt.strftime('%Y-%m')
    income_df['month'] = income_df['date'].dt.strftime('%Y-%m')
    
    monthly_expenses = expenses_df.groupby('month')['amount'].sum()
    monthly_income = income_df.groupby('month')['amount'].sum()
    
    # Calculate average monthly income and expenses
    avg_monthly_income = monthly_income.mean()
    avg_monthly_expenses = monthly_expenses.mean()
    
    # Calculate discretionary vs. essential spending
    essential_categories = ['Food', 'Housing', 'Transportation', 'Utilities', 'Healthcare']
    
    essential_spending = expenses_df[expenses_df['category'].isin(essential_categories)].groupby('month')['amount'].sum().mean()
    discretionary_spending = avg_monthly_expenses - essential_spending
    
    # Calculate potential savings
    potential_savings = avg_monthly_income - avg_monthly_expenses
    safe_savings_rate = potential_savings / avg_monthly_income if avg_monthly_income > 0 else 0
    
    # Suggest savings plan
    result = {
        'status': 'success',
        'avg_monthly_income': round(avg_monthly_income, 2),
        'avg_monthly_expenses': round(avg_monthly_expenses, 2),
        'essential_spending': round(essential_spending, 2),
        'discretionary_spending': round(discretionary_spending, 2),
        'potential_savings': round(potential_savings, 2),
        'savings_rate': round(safe_savings_rate * 100, 1),  # as percentage
        'suggestions': []
    }
    
    # Add suggestions based on spending patterns
    if safe_savings_rate < 0.1:
        result['suggestions'].append({
            'type': 'warning',
            'message': 'Your current savings rate is below 10%. Consider reducing discretionary spending.'
        })
    
    # Identify top spending categories
    category_spending = expenses_df.groupby('category')['amount'].sum().sort_values(ascending=False)
    top_categories = category_spending.head(3)
    
    for category, amount in top_categories.items():
        result['suggestions'].append({
            'type': 'insight',
            'message': f'You spent ${amount:.2f} on {category}. This is one of your top spending categories.'
        })
    
    # Suggest savings goals
    if potential_savings > 0:
        emergency_fund = avg_monthly_expenses * 3
        months_to_emergency = round(emergency_fund / potential_savings, 1) if potential_savings > 0 else float('inf')
        
        result['suggestions'].append({
            'type': 'goal',
            'message': f'Emergency Fund: Save ${emergency_fund:.2f} (3 months of expenses) in approximately {months_to_emergency} months.'
        })
    
    # Suggest budget adjustments
    if discretionary_spending > 0.4 * avg_monthly_expenses:
        reduction = discretionary_spending * 0.1  # Suggest 10% reduction
        result['suggestions'].append({
            'type': 'budget',
            'message': f'Consider reducing discretionary spending by ${reduction:.2f} per month to increase savings.'
        })
    
    return result