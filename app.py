import os
import csv
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash
from io import StringIO
from models import db
from models import User, Category, Transaction, Goal, UserQuery
from utils.ml_utils import predict_spending, detect_anomalies, suggest_savings_plan
from utils.agent import FinanceAgent

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'moneymate-secret-key')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///moneymate.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize extensions
db.init_app(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# Add template context processors
@app.context_processor
def inject_now():
    return {'now': datetime.now()}

# Add custom Jinja2 filters
@app.template_filter('nl2br')
def nl2br(value):
    """Convert newlines to <br> tags"""
    if value:
        return value.replace('\n', '<br>')
    return value

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Create database tables
# Flask 2.0+ removed before_first_request, using with app.app_context() instead
def create_tables():
    db.create_all()
    
    # Create default categories if none exist
    if Category.query.count() == 0:
        default_categories = [
            # Income categories
            {'name': 'Salary', 'type': 'income'},
            {'name': 'Freelance', 'type': 'income'},
            {'name': 'Investments', 'type': 'income'},
            {'name': 'Gifts', 'type': 'income'},
            # Expense categories
            {'name': 'Food', 'type': 'expense'},
            {'name': 'Housing', 'type': 'expense'},
            {'name': 'Transportation', 'type': 'expense'},
            {'name': 'Entertainment', 'type': 'expense'},
            {'name': 'Utilities', 'type': 'expense'},
            {'name': 'Healthcare', 'type': 'expense'},
            {'name': 'Shopping', 'type': 'expense'},
            {'name': 'Education', 'type': 'expense'}
        ]
        
        # Add default admin user
        admin = User.query.filter_by(username='admin').first()
        if not admin:
            admin = User(username='admin', email='admin@moneymate.com')
            admin.set_password('admin123')
            db.session.add(admin)
            db.session.commit()
        
        # Add categories for admin
        for category in default_categories:
            cat = Category(name=category['name'], type=category['type'], user_id=admin.id)
            db.session.add(cat)
        
        db.session.commit()

# Authentication routes
@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            next_page = request.args.get('next')
            return redirect(next_page or url_for('dashboard'))
        else:
            flash('Invalid username or password', 'danger')
    
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if password != confirm_password:
            flash('Passwords do not match', 'danger')
            return render_template('signup.html')
        
        existing_user = User.query.filter((User.username == username) | (User.email == email)).first()
        if existing_user:
            flash('Username or email already exists', 'danger')
            return render_template('signup.html')
        
        new_user = User(username=username, email=email)
        new_user.set_password(password)
        
        db.session.add(new_user)
        db.session.commit()
        
        # Create default categories for the new user
        default_categories = [
            # Income categories
            {'name': 'Salary', 'type': 'income'},
            {'name': 'Freelance', 'type': 'income'},
            {'name': 'Investments', 'type': 'income'},
            {'name': 'Gifts', 'type': 'income'},
            # Expense categories
            {'name': 'Food', 'type': 'expense'},
            {'name': 'Housing', 'type': 'expense'},
            {'name': 'Transportation', 'type': 'expense'},
            {'name': 'Entertainment', 'type': 'expense'},
            {'name': 'Utilities', 'type': 'expense'},
            {'name': 'Healthcare', 'type': 'expense'},
            {'name': 'Shopping', 'type': 'expense'},
            {'name': 'Education', 'type': 'expense'}
        ]
        
        for category in default_categories:
            cat = Category(name=category['name'], type=category['type'], user_id=new_user.id)
            db.session.add(cat)
        
        db.session.commit()
        
        flash('Account created successfully! Please log in.', 'success')
        return redirect(url_for('login'))
    
    return render_template('signup.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# Dashboard and main routes
@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return render_template('index.html')

@app.route('/dashboard')
@login_required
def dashboard():
    # Get date range for filtering
    period = request.args.get('period', 'month')
    today = datetime.now().date()
    
    if period == 'week':
        start_date = today - timedelta(days=today.weekday())
    elif period == 'month':
        start_date = today.replace(day=1)
    elif period == 'year':
        start_date = today.replace(month=1, day=1)
    elif period == 'all':
        start_date = datetime.min.date()
    else:  # Default to month
        start_date = today.replace(day=1)
    
    # Get transactions for the period
    transactions = Transaction.query.filter(
        Transaction.user_id == current_user.id,
        Transaction.date >= start_date
    ).order_by(Transaction.date.desc()).all()
    
    # Calculate totals
    total_income = sum(t.amount for t in transactions if t.type == 'income')
    total_expense = sum(t.amount for t in transactions if t.type == 'expense')
    net_balance = total_income - total_expense
    
    # Get category breakdown
    income_by_category = {}
    expense_by_category = {}
    
    for transaction in transactions:
        category_name = transaction.category.name
        if transaction.type == 'income':
            if category_name in income_by_category:
                income_by_category[category_name] += transaction.amount
            else:
                income_by_category[category_name] = transaction.amount
        else:  # expense
            if category_name in expense_by_category:
                expense_by_category[category_name] += transaction.amount
            else:
                expense_by_category[category_name] = transaction.amount
    
    # Get recent transactions
    recent_transactions = transactions[:5]
    
    # Get spending forecast if enough data
    forecast = None
    if len(transactions) > 10:
        try:
            forecast = predict_spending(current_user.id)
        except Exception as e:
            app.logger.error(f"Forecast error: {str(e)}")
    
    # Get anomalies if enough data
    anomalies = None
    if len(transactions) > 10:
        try:
            anomalies = detect_anomalies(current_user.id)
        except Exception as e:
            app.logger.error(f"Anomaly detection error: {str(e)}")
    
    # Get savings goals
    goals = Goal.query.filter_by(user_id=current_user.id).all()
    
    return render_template(
        'dashboard.html',
        transactions=recent_transactions,
        total_income=total_income,
        total_expense=total_expense,
        net_balance=net_balance,
        income_by_category=income_by_category,
        expense_by_category=expense_by_category,
        period=period,
        forecast=forecast,
        anomalies=anomalies,
        goals=goals
    )

# Transaction routes
@app.route('/transactions')
@login_required
def transactions():
    # Get filter parameters
    transaction_type = request.args.get('type', 'all')
    category_id = request.args.get('category', 'all')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    # Build query
    query = Transaction.query.filter_by(user_id=current_user.id)
    
    if transaction_type != 'all':
        query = query.filter_by(type=transaction_type)
    
    if category_id != 'all':
        query = query.filter_by(category_id=int(category_id))
    
    if start_date:
        query = query.filter(Transaction.date >= datetime.strptime(start_date, '%Y-%m-%d').date())
    
    if end_date:
        query = query.filter(Transaction.date <= datetime.strptime(end_date, '%Y-%m-%d').date())
    
    # Get transactions
    transactions = query.order_by(Transaction.date.desc()).all()
    
    # Get categories for filter dropdown
    categories = Category.query.filter_by(user_id=current_user.id).all()
    
    return render_template(
        'transactions.html',
        transactions=transactions,
        categories=categories,
        selected_type=transaction_type,
        selected_category=category_id,
        start_date=start_date,
        end_date=end_date
    )

@app.route('/transactions/add', methods=['GET', 'POST'])
@login_required
def add_transaction():
    if request.method == 'POST':
        amount = float(request.form.get('amount'))
        description = request.form.get('description')
        date_str = request.form.get('date')
        transaction_type = request.form.get('type')
        category_id = int(request.form.get('category_id'))
        
        # Validate category belongs to user
        category = Category.query.filter_by(id=category_id, user_id=current_user.id).first()
        if not category:
            flash('Invalid category', 'danger')
            return redirect(url_for('add_transaction'))
        
        # Create transaction
        transaction = Transaction(
            amount=amount,
            description=description,
            date=datetime.strptime(date_str, '%Y-%m-%d').date(),
            type=transaction_type,
            category_id=category_id,
            user_id=current_user.id
        )
        
        db.session.add(transaction)
        db.session.commit()
        
        flash('Transaction added successfully', 'success')
        return redirect(url_for('transactions'))
    
    # Get categories for the form
    income_categories = Category.query.filter_by(user_id=current_user.id, type='income').all()
    expense_categories = Category.query.filter_by(user_id=current_user.id, type='expense').all()
    
    return render_template(
        'add_transaction.html',
        income_categories=income_categories,
        expense_categories=expense_categories,
        today=datetime.now().strftime('%Y-%m-%d')
    )

@app.route('/transactions/edit/<int:transaction_id>', methods=['GET', 'POST'])
@login_required
def edit_transaction(transaction_id):
    transaction = Transaction.query.filter_by(id=transaction_id, user_id=current_user.id).first_or_404()
    
    if request.method == 'POST':
        amount = float(request.form.get('amount'))
        description = request.form.get('description')
        date_str = request.form.get('date')
        transaction_type = request.form.get('type')
        category_id = int(request.form.get('category_id'))
        
        # Validate category belongs to user
        category = Category.query.filter_by(id=category_id, user_id=current_user.id).first()
        if not category:
            flash('Invalid category', 'danger')
            return redirect(url_for('edit_transaction', transaction_id=transaction_id))
        
        # Update transaction
        transaction.amount = amount
        transaction.description = description
        transaction.date = datetime.strptime(date_str, '%Y-%m-%d').date()
        transaction.type = transaction_type
        transaction.category_id = category_id
        
        db.session.commit()
        
        flash('Transaction updated successfully', 'success')
        return redirect(url_for('transactions'))
    
    # Get categories for the form
    income_categories = Category.query.filter_by(user_id=current_user.id, type='income').all()
    expense_categories = Category.query.filter_by(user_id=current_user.id, type='expense').all()
    
    return render_template(
        'edit_transaction.html',
        transaction=transaction,
        income_categories=income_categories,
        expense_categories=expense_categories
    )

@app.route('/transactions/delete/<int:transaction_id>', methods=['POST'])
@login_required
def delete_transaction(transaction_id):
    transaction = Transaction.query.filter_by(id=transaction_id, user_id=current_user.id).first_or_404()
    
    db.session.delete(transaction)
    db.session.commit()
    
    flash('Transaction deleted successfully', 'success')
    return redirect(url_for('transactions'))

# Category routes
@app.route('/categories')
@login_required
def categories():
    income_categories = Category.query.filter_by(user_id=current_user.id, type='income').all()
    expense_categories = Category.query.filter_by(user_id=current_user.id, type='expense').all()
    
    return render_template(
        'categories.html',
        income_categories=income_categories,
        expense_categories=expense_categories
    )

@app.route('/categories/add', methods=['GET', 'POST'])
@login_required
def add_category():
    if request.method == 'POST':
        name = request.form.get('name')
        category_type = request.form.get('type')
        
        # Check if category already exists
        existing = Category.query.filter_by(name=name, user_id=current_user.id).first()
        if existing:
            flash('Category already exists', 'danger')
            return redirect(url_for('add_category'))
        
        # Create category
        category = Category(name=name, type=category_type, user_id=current_user.id)
        
        db.session.add(category)
        db.session.commit()
        
        flash('Category added successfully', 'success')
        return redirect(url_for('categories'))
    
    return render_template('add_category.html')

@app.route('/categories/edit/<int:category_id>', methods=['GET', 'POST'])
@login_required
def edit_category(category_id):
    category = Category.query.filter_by(id=category_id, user_id=current_user.id).first_or_404()
    
    if request.method == 'POST':
        name = request.form.get('name')
        category_type = request.form.get('type')
        
        # Check if category already exists
        existing = Category.query.filter_by(name=name, user_id=current_user.id).first()
        if existing and existing.id != category_id:
            flash('Category already exists', 'danger')
            return redirect(url_for('edit_category', category_id=category_id))
        
        # Update category
        category.name = name
        category.type = category_type
        
        db.session.commit()
        
        flash('Category updated successfully', 'success')
        return redirect(url_for('categories'))
    
    return render_template('edit_category.html', category=category)

@app.route('/categories/delete/<int:category_id>', methods=['POST'])
@login_required
def delete_category(category_id):
    category = Category.query.filter_by(id=category_id, user_id=current_user.id).first_or_404()
    
    # Check if category has transactions
    if Transaction.query.filter_by(category_id=category_id).first():
        flash('Cannot delete category with transactions', 'danger')
        return redirect(url_for('categories'))
    
    db.session.delete(category)
    db.session.commit()
    
    flash('Category deleted successfully', 'success')
    return redirect(url_for('categories'))

# Goal routes
@app.route('/goals')
@login_required
def goals():
    goals = Goal.query.filter_by(user_id=current_user.id).all()
    
    # Get savings plan if enough data
    savings_plan = None
    transactions = Transaction.query.filter_by(user_id=current_user.id).all()
    if len(transactions) > 10:
        try:
            savings_plan = suggest_savings_plan(current_user.id)
        except Exception as e:
            app.logger.error(f"Savings plan error: {str(e)}")
    
    # Get current date for deadline calculations
    current_date = datetime.now().date()
    
    return render_template('goals.html', goals=goals, savings_plan=savings_plan, current_date=current_date)

@app.route('/goals/add', methods=['GET', 'POST'])
@login_required
def add_goal():
    if request.method == 'POST':
        name = request.form.get('name')
        target_amount = float(request.form.get('target_amount'))
        current_amount = float(request.form.get('current_amount', 0))
        deadline_str = request.form.get('deadline')
        description = request.form.get('description')
        
        # Check if goal already exists
        existing = Goal.query.filter_by(name=name, user_id=current_user.id).first()
        if existing:
            flash('Goal already exists', 'danger')
            return redirect(url_for('add_goal'))
        
        # Create goal
        goal = Goal(
            name=name,
            target_amount=target_amount,
            current_amount=current_amount,
            deadline=datetime.strptime(deadline_str, '%Y-%m-%d').date() if deadline_str else None,
            description=description,
            user_id=current_user.id
        )
        
        db.session.add(goal)
        db.session.commit()
        
        flash('Goal added successfully', 'success')
        return redirect(url_for('goals'))
    
    return render_template('add_goal.html', today=datetime.now().strftime('%Y-%m-%d'))

@app.route('/goals/edit/<int:goal_id>', methods=['GET', 'POST'])
@login_required
def edit_goal(goal_id):
    goal = Goal.query.filter_by(id=goal_id, user_id=current_user.id).first_or_404()
    
    if request.method == 'POST':
        name = request.form.get('name')
        target_amount = float(request.form.get('target_amount'))
        current_amount = float(request.form.get('current_amount', 0))
        deadline_str = request.form.get('deadline')
        description = request.form.get('description')
        
        # Check if goal already exists
        existing = Goal.query.filter_by(name=name, user_id=current_user.id).first()
        if existing and existing.id != goal_id:
            flash('Goal already exists', 'danger')
            return redirect(url_for('edit_goal', goal_id=goal_id))
        
        # Update goal
        goal.name = name
        goal.target_amount = target_amount
        goal.current_amount = current_amount
        goal.deadline = datetime.strptime(deadline_str, '%Y-%m-%d').date() if deadline_str else None
        goal.description = description
        
        db.session.commit()
        
        flash('Goal updated successfully', 'success')
        return redirect(url_for('goals'))
    
    return render_template('edit_goal.html', goal=goal)

@app.route('/goals/delete/<int:goal_id>', methods=['POST'])
@login_required
def delete_goal(goal_id):
    goal = Goal.query.filter_by(id=goal_id, user_id=current_user.id).first_or_404()
    
    db.session.delete(goal)
    db.session.commit()
    
    flash('Goal deleted successfully', 'success')
    return redirect(url_for('goals'))

@app.route('/goals/add_funds/<int:goal_id>', methods=['POST'])
@login_required
def add_funds_to_goal(goal_id):
    goal = Goal.query.filter_by(id=goal_id, user_id=current_user.id).first_or_404()
    
    amount = float(request.form.get('amount', 0))
    if amount <= 0:
        flash('Please enter a valid amount', 'danger')
        return redirect(url_for('goals'))
    
    # Update goal's current amount
    goal.current_amount += amount
    db.session.commit()
    
    flash(f'Added ${amount:.2f} to {goal.name}', 'success')
    return redirect(url_for('goals'))

# Export routes
@app.route('/export/transactions')
@login_required
def export_transactions():
    # Get filter parameters
    transaction_type = request.args.get('type', 'all')
    category_id = request.args.get('category', 'all')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    # Build query
    query = Transaction.query.filter_by(user_id=current_user.id)
    
    if transaction_type != 'all':
        query = query.filter_by(type=transaction_type)
    
    if category_id != 'all':
        query = query.filter_by(category_id=int(category_id))
    
    if start_date:
        query = query.filter(Transaction.date >= datetime.strptime(start_date, '%Y-%m-%d').date())
    
    if end_date:
        query = query.filter(Transaction.date <= datetime.strptime(end_date, '%Y-%m-%d').date())
    
    # Get transactions
    transactions = query.order_by(Transaction.date.desc()).all()
    
    # Create CSV
    output = StringIO()
    writer = csv.writer(output)
    
    # Write header
    writer.writerow(['Date', 'Type', 'Category', 'Description', 'Amount'])
    
    # Write data
    for transaction in transactions:
        writer.writerow([
            transaction.date.strftime('%Y-%m-%d'),
            transaction.type,
            transaction.category.name,
            transaction.description,
            transaction.amount
        ])
    
    # Prepare response
    output.seek(0)
    return send_file(
        output,
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'moneymate_transactions_{datetime.now().strftime("%Y%m%d")}.csv'
    )

# AI Assistant routes
@app.route('/assistant')
@login_required
def assistant():
    queries = UserQuery.query.filter_by(user_id=current_user.id).order_by(UserQuery.created_at.desc()).all()
    
    # Calculate monthly stats for the financial snapshot
    today = datetime.now().date()
    first_day_current_month = today.replace(day=1)
    
    # Get income for current month
    income_transactions = Transaction.query.filter(
        Transaction.user_id == current_user.id,
        Transaction.type == 'income',
        Transaction.date >= first_day_current_month
    ).all()
    
    # Get expenses for current month
    expense_transactions = Transaction.query.filter(
        Transaction.user_id == current_user.id,
        Transaction.type == 'expense',
        Transaction.date >= first_day_current_month
    ).all()
    
    # Calculate totals
    monthly_stats = {
        'income': sum(t.amount for t in income_transactions),
        'expenses': sum(t.amount for t in expense_transactions)
    }
    
    # Get top expense category
    if expense_transactions:
        category_totals = {}
        for t in expense_transactions:
            category_name = t.category.name
            if category_name in category_totals:
                category_totals[category_name] += t.amount
            else:
                category_totals[category_name] = t.amount
        
        top_category = max(category_totals.items(), key=lambda x: x[1]) if category_totals else None
        monthly_stats['top_category'] = top_category[0] if top_category else 'None'
    else:
        monthly_stats['top_category'] = 'None'
    
    # Get active goals count
    active_goals = Goal.query.filter_by(user_id=current_user.id).count()
    monthly_stats['active_goals'] = active_goals
    
    return render_template('assistant.html', queries=queries, monthly_stats=monthly_stats)

@app.route('/assistant/query', methods=['POST'])
@login_required
def assistant_query():
    query_text = request.form.get('query')
    
    if not query_text:
        flash('Please enter a question', 'warning')
        return redirect(url_for('assistant'))
    
    # Create query record
    query = UserQuery(query_text=query_text, user_id=current_user.id)
    db.session.add(query)
    db.session.commit()
    
    try:
        # Process query with agent
        agent = FinanceAgent(current_user.id)
        response = agent.process_query(query_text)
        
        # Update query with response
        query.response = response
        db.session.commit()
        
        # If it's an AJAX request, return JSON
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'response': response})
        
        # Otherwise redirect back to assistant page
        return redirect(url_for('assistant'))
    except Exception as e:
        app.logger.error(f"Error processing query: {str(e)}")
        flash('Sorry, there was an error processing your question. Please try again.', 'danger')
        return redirect(url_for('assistant'))

# API routes for charts
@app.route('/api/chart/income-expense')
@login_required
def api_income_expense_chart():
    # Get date range for filtering
    period = request.args.get('period', 'month')
    today = datetime.now().date()
    
    if period == 'week':
        start_date = today - timedelta(days=today.weekday())
        date_format = '%a'  # Weekday name
    elif period == 'month':
        start_date = today.replace(day=1)
        date_format = '%d'  # Day of month
    elif period == 'year':
        start_date = today.replace(month=1, day=1)
        date_format = '%b'  # Month name
    elif period == 'all':
        start_date = datetime.min.date()
        date_format = '%Y-%m'  # Year-month
    else:  # Default to month
        start_date = today.replace(day=1)
        date_format = '%d'  # Day of month
    
    # Get transactions for the period
    transactions = Transaction.query.filter(
        Transaction.user_id == current_user.id,
        Transaction.date >= start_date
    ).order_by(Transaction.date).all()
    
    # Prepare data for chart
    data = {}
    
    for transaction in transactions:
        date_key = transaction.date.strftime(date_format)
        
        if date_key not in data:
            data[date_key] = {'income': 0, 'expense': 0}
        
        if transaction.type == 'income':
            data[date_key]['income'] += transaction.amount
        else:  # expense
            data[date_key]['expense'] += transaction.amount
    
    # Convert to lists for Chart.js
    labels = list(data.keys())
    income_data = [data[label]['income'] for label in labels]
    expense_data = [data[label]['expense'] for label in labels]
    
    return jsonify({
        'labels': labels,
        'datasets': [
            {
                'label': 'Income',
                'data': income_data,
                'backgroundColor': 'rgba(75, 192, 192, 0.2)',
                'borderColor': 'rgba(75, 192, 192, 1)',
                'borderWidth': 1
            },
            {
                'label': 'Expense',
                'data': expense_data,
                'backgroundColor': 'rgba(255, 99, 132, 0.2)',
                'borderColor': 'rgba(255, 99, 132, 1)',
                'borderWidth': 1
            }
        ]
    })

@app.route('/api/chart/category-breakdown')
@login_required
def api_category_breakdown():
    # Get date range for filtering
    period = request.args.get('period', 'month')
    chart_type = request.args.get('type', 'expense')  # 'income' or 'expense'
    today = datetime.now().date()
    
    if period == 'week':
        start_date = today - timedelta(days=today.weekday())
    elif period == 'month':
        start_date = today.replace(day=1)
    elif period == 'year':
        start_date = today.replace(month=1, day=1)
    elif period == 'all':
        start_date = datetime.min.date()
    else:  # Default to month
        start_date = today.replace(day=1)
    
    # Get transactions for the period and type
    transactions = Transaction.query.filter(
        Transaction.user_id == current_user.id,
        Transaction.date >= start_date,
        Transaction.type == chart_type
    ).all()
    
    # Prepare data for chart
    data = {}
    
    for transaction in transactions:
        category_name = transaction.category.name
        
        if category_name not in data:
            data[category_name] = 0
        
        data[category_name] += transaction.amount
    
    # Convert to lists for Chart.js
    labels = list(data.keys())
    values = list(data.values())
    
    # Generate colors
    colors = [
        'rgba(255, 99, 132, 0.8)',
        'rgba(54, 162, 235, 0.8)',
        'rgba(255, 206, 86, 0.8)',
        'rgba(75, 192, 192, 0.8)',
        'rgba(153, 102, 255, 0.8)',
        'rgba(255, 159, 64, 0.8)',
        'rgba(199, 199, 199, 0.8)',
        'rgba(83, 102, 255, 0.8)',
        'rgba(40, 159, 64, 0.8)',
        'rgba(210, 199, 199, 0.8)',
        'rgba(78, 52, 199, 0.8)',
        'rgba(225, 109, 64, 0.8)'
    ]
    
    # Repeat colors if needed
    while len(colors) < len(labels):
        colors.extend(colors)
    
    colors = colors[:len(labels)]
    
    return jsonify({
        'labels': labels,
        'datasets': [{
            'data': values,
            'backgroundColor': colors,
            'borderWidth': 1
        }]
    })

if __name__ == '__main__':
    with app.app_context():
        create_tables()
    app.run(debug=True)