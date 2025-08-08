import re
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from models import db, Transaction, Category, Goal
from .ml_utils import predict_spending, detect_anomalies, suggest_savings_plan

class FinanceAgent:
    def __init__(self, user_id):
        self.user_id = user_id
        self.patterns = {
            'spending_last_month': r'(how much|what) did I spend last month',
            'spending_category': r'(how much|what) did I spend on (.+)',
            'income_last_month': r'(how much|what) (income|money) did I (make|earn|receive) last month',
            'savings_plan': r'(suggest|recommend|create) a (savings|saving) plan',
            'budget_advice': r'(budget|budgeting) (advice|help|tips|suggestion)',
            'spending_forecast': r'(forecast|predict) (my|future) spending',
            'anomalies': r'(unusual|anomalous|strange) (spending|transactions|expenses)',
            'balance': r'(what is|how much) (my|current) balance',
            'top_expenses': r'(what are|show me) (my|the) top (expenses|spending)',
            'compare_months': r'compare (spending|expenses) (between|with) (\w+) and (\w+)',
            'goal_progress': r'(how am I doing|progress) (on|with|towards) (my|the) (.+) goal',
            'help': r'(help|commands|what can you do)',
            'investment_advice': r'(investment|investing) (advice|suggestions|recommendations)',
            'debt_analysis': r'(analyze|check) (my|) debt',
            'emergency_fund': r'(emergency fund|rainy day) (advice|status|check)',
            'recurring_expenses': r'(recurring|monthly|regular) (expenses|payments|bills)',
            'spending_habits': r'(analyze|check) (my|) spending habits'
        }
    
    def process_query(self, query_text):
        """Process a natural language query and return a response"""
        query_text = query_text.lower().strip()
        
        # Check for matches against patterns
        for intent, pattern in self.patterns.items():
            if re.search(pattern, query_text):
                method_name = f'handle_{intent}'
                if hasattr(self, method_name):
                    return getattr(self, method_name)(query_text)
        
        # Default response if no pattern matches
        return self.handle_unknown(query_text)
    
    def handle_spending_last_month(self, query_text):
        """Handle queries about last month's spending"""
        # Calculate last month's date range
        today = datetime.now().date()
        first_day_last_month = today.replace(day=1) - timedelta(days=1)
        first_day_last_month = first_day_last_month.replace(day=1)
        last_day_last_month = today.replace(day=1) - timedelta(days=1)
        
        # Query transactions
        expenses = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.type == 'expense',
            Transaction.date >= first_day_last_month,
            Transaction.date <= last_day_last_month
        ).all()
        
        total_spent = sum(t.amount for t in expenses)
        month_name = first_day_last_month.strftime('%B %Y')
        
        # Get category breakdown
        category_totals = {}
        for expense in expenses:
            category_name = expense.category.name
            if category_name in category_totals:
                category_totals[category_name] += expense.amount
            else:
                category_totals[category_name] = expense.amount
        
        # Sort categories by amount
        sorted_categories = sorted(category_totals.items(), key=lambda x: x[1], reverse=True)
        
        # Build response
        response = f"In {month_name}, you spent a total of ${total_spent:.2f}.\n\n"
        
        if sorted_categories:
            response += "Top spending categories:\n"
            for category, amount in sorted_categories[:3]:
                percentage = (amount / total_spent) * 100 if total_spent > 0 else 0
                response += f"- {category}: ${amount:.2f} ({percentage:.1f}%)\n"
        
        return response
    
    def handle_spending_category(self, query_text):
        """Handle queries about spending in a specific category"""
        # Extract category name from query
        match = re.search(r'(how much|what) did I spend on (.+)', query_text)
        if not match:
            return "I couldn't understand which category you're asking about. Please specify a category, like 'how much did I spend on food'."

        category_name = match.group(2).strip().capitalize()

        # Find matching category
        category = Category.query.filter(
            Category.user_id == self.user_id,
            Category.name.ilike(f'{category_name}')
        ).first()

        if not category:
            # Try a broader search if the first one fails
            categories = Category.query.filter(
                Category.user_id == self.user_id,
                Category.name.ilike(f'%{category_name}%')
            ).all()

            if not categories:
                return f"I couldn't find a category matching '{category_name}'."
            if len(categories) > 1:
                possible_matches = ', '.join([c.name for c in categories])
                return f"I found multiple possible matches for '{category_name}': {possible_matches}. Please be more specific."
            category = categories[0]

        # Calculate date ranges
        today = datetime.now().date()
        this_month_start = today.replace(day=1)
        last_month_end = this_month_start - timedelta(days=1)
        last_month_start = last_month_end.replace(day=1)

        # Query transactions for this month and last month
        this_month_expenses = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.category_id == category.id,
            Transaction.type == 'expense',
            Transaction.date >= this_month_start
        ).all()

        last_month_expenses = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.category_id == category.id,
            Transaction.type == 'expense',
            Transaction.date >= last_month_start,
            Transaction.date <= last_month_end
        ).all()

        this_month_total = sum(t.amount for t in this_month_expenses)
        last_month_total = sum(t.amount for t in last_month_expenses)

        # Build response
        response = f"Spending on {category.name}:\n"
        response += f"- This month: ${this_month_total:.2f}\n"
        response += f"- Last month: ${last_month_total:.2f}\n"

        # Calculate change
        if last_month_total > 0:
            change = ((this_month_total - last_month_total) / last_month_total) * 100
            direction = "increase" if change > 0 else "decrease"
            response += f"- {abs(change):.1f}% {direction} from last month\n"

        return response
        
        # Calculate date ranges
        today = datetime.now().date()
        this_month_start = today.replace(day=1)
        last_month_end = this_month_start - timedelta(days=1)
        last_month_start = last_month_end.replace(day=1)
        
        # Query transactions for this month and last month
        results = {}
        
        for category in categories:
            # This month
            this_month_expenses = Transaction.query.filter(
                Transaction.user_id == self.user_id,
                Transaction.category_id == category.id,
                Transaction.type == 'expense',
                Transaction.date >= this_month_start
            ).all()
            
            # Last month
            last_month_expenses = Transaction.query.filter(
                Transaction.user_id == self.user_id,
                Transaction.category_id == category.id,
                Transaction.type == 'expense',
                Transaction.date >= last_month_start,
                Transaction.date <= last_month_end
            ).all()
            
            results[category.name] = {
                'this_month': sum(t.amount for t in this_month_expenses),
                'last_month': sum(t.amount for t in last_month_expenses)
            }
        
        # Build response
        response = ""
        for category_name, data in results.items():
            response += f"Spending on {category_name}:\n"
            response += f"- This month: ${data['this_month']:.2f}\n"
            response += f"- Last month: ${data['last_month']:.2f}\n"
            
            # Calculate change
            if data['last_month'] > 0:
                change = ((data['this_month'] - data['last_month']) / data['last_month']) * 100
                direction = "increase" if change > 0 else "decrease"
                response += f"- {abs(change):.1f}% {direction} from last month\n"
            
            response += "\n"
        
        return response
    
    def handle_income_last_month(self, query_text):
        """Handle queries about last month's income"""
        # Calculate last month's date range
        today = datetime.now().date()
        first_day_last_month = today.replace(day=1) - timedelta(days=1)
        first_day_last_month = first_day_last_month.replace(day=1)
        last_day_last_month = today.replace(day=1) - timedelta(days=1)
        
        # Query transactions
        incomes = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.type == 'income',
            Transaction.date >= first_day_last_month,
            Transaction.date <= last_day_last_month
        ).all()
        
        total_income = sum(t.amount for t in incomes)
        month_name = first_day_last_month.strftime('%B %Y')
        
        # Get category breakdown
        category_totals = {}
        for income in incomes:
            category_name = income.category.name
            if category_name in category_totals:
                category_totals[category_name] += income.amount
            else:
                category_totals[category_name] = income.amount
        
        # Sort categories by amount
        sorted_categories = sorted(category_totals.items(), key=lambda x: x[1], reverse=True)
        
        # Build response
        response = f"In {month_name}, you earned a total of ${total_income:.2f}.\n\n"
        
        if sorted_categories:
            response += "Income sources:\n"
            for category, amount in sorted_categories:
                percentage = (amount / total_income) * 100 if total_income > 0 else 0
                response += f"- {category}: ${amount:.2f} ({percentage:.1f}%)\n"
        
        return response
    
    def handle_savings_plan(self, query_text):
        """Handle queries about savings plans"""
        # Use the ML utility to suggest a savings plan
        plan = suggest_savings_plan(self.user_id)
        
        if plan['status'] == 'error':
            return f"I can't suggest a savings plan yet: {plan['message']}"
        
        # Build response
        response = "Here's a personalized savings plan based on your financial data:\n\n"
        
        response += f"Monthly Income: ${plan['avg_monthly_income']:.2f}\n"
        response += f"Monthly Expenses: ${plan['avg_monthly_expenses']:.2f}\n"
        response += f"Essential Spending: ${plan['essential_spending']:.2f}\n"
        response += f"Discretionary Spending: ${plan['discretionary_spending']:.2f}\n\n"
        
        response += f"Potential Monthly Savings: ${plan['potential_savings']:.2f}\n"
        response += f"Current Savings Rate: {plan['savings_rate']}%\n\n"
        
        response += "Recommendations:\n"
        for suggestion in plan['suggestions']:
            response += f"- {suggestion['message']}\n"
        
        return response
    
    def handle_budget_advice(self, query_text):
        """Handle queries about budgeting advice"""
        # Calculate current month's spending
        today = datetime.now().date()
        first_day_current_month = today.replace(day=1)
        
        # Query transactions
        expenses = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.type == 'expense',
            Transaction.date >= first_day_current_month
        ).all()
        
        incomes = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.type == 'income',
            Transaction.date >= first_day_current_month
        ).all()
        
        total_spent = sum(t.amount for t in expenses)
        total_income = sum(t.amount for t in incomes)
        
        # Get category breakdown
        category_totals = {}
        for expense in expenses:
            category_name = expense.category.name
            if category_name in category_totals:
                category_totals[category_name] += expense.amount
            else:
                category_totals[category_name] = expense.amount
        
        # Sort categories by amount
        sorted_categories = sorted(category_totals.items(), key=lambda x: x[1], reverse=True)
        
        # Build response
        response = "Here's some budgeting advice based on your spending patterns:\n\n"
        
        # 50/30/20 rule
        response += "The 50/30/20 rule suggests:\n"
        response += "- 50% of income on needs (essential expenses)\n"
        response += "- 30% on wants (discretionary spending)\n"
        response += "- 20% on savings and debt repayment\n\n"
        
        if total_income > 0:
            # Calculate current month's progress
            days_in_month = (today.replace(month=today.month % 12 + 1, day=1) - timedelta(days=1)).day
            days_passed = today.day
            month_progress = days_passed / days_in_month
            
            spending_progress = total_spent / total_income
            
            response += f"This month's progress ({days_passed}/{days_in_month} days):\n"
            response += f"- Income: ${total_income:.2f}\n"
            response += f"- Spending: ${total_spent:.2f} ({(spending_progress * 100):.1f}% of income)\n"
            
            if spending_progress > month_progress:
                response += "⚠️ You're spending faster than your monthly income rate.\n\n"
            else:
                response += "✅ Your spending is currently on track.\n\n"
            
            # Top spending categories
            if sorted_categories:
                response += "Top spending categories this month:\n"
                for category, amount in sorted_categories[:3]:
                    percentage = (amount / total_spent) * 100 if total_spent > 0 else 0
                    response += f"- {category}: ${amount:.2f} ({percentage:.1f}%)\n"
                response += "\n"
            
            # Personalized advice
            if spending_progress > 0.8 and month_progress < 0.8:
                response += "Advice: Consider slowing down your spending for the rest of the month.\n"
            
            if sorted_categories and sorted_categories[0][1] > 0.4 * total_spent:
                response += f"Advice: Your spending on {sorted_categories[0][0]} is quite high. Consider if there are ways to reduce this category.\n"
        else:
            response += "I don't have enough income data for this month to provide personalized advice.\n"
        
        return response
    
    def handle_spending_forecast(self, query_text):
        """Handle queries about spending forecasts"""
        # Use the ML utility to predict spending
        forecast = predict_spending(self.user_id)
        
        if forecast['status'] == 'error':
            return f"I can't forecast your spending yet: {forecast['message']}"
        
        # Build response
        response = "Here's your spending forecast for the next 7 days:\n\n"
        
        response += f"Total predicted spending: ${forecast['total_predicted']}\n"
        response += f"Daily average: ${forecast['average_predicted']}\n\n"
        
        response += "Daily breakdown:\n"
        for i, (date, prediction) in enumerate(zip(forecast['dates'], forecast['predictions'])):
            response += f"- {date}: ${prediction:.2f}\n"
        
        return response
    
    def handle_anomalies(self, query_text):
        """Handle queries about anomalous spending"""
        # Use the ML utility to detect anomalies
        anomalies = detect_anomalies(self.user_id)
        
        if anomalies['status'] == 'error':
            return f"I can't detect anomalies yet: {anomalies['message']}"
        
        # Build response
        if anomalies['count'] == 0:
            return "Good news! I didn't detect any unusual spending patterns in your recent transactions."
        
        response = f"I found {anomalies['count']} potentially unusual transactions:\n\n"
        
        for anomaly in anomalies['anomalies']:
            response += f"- {anomaly['date']}: ${anomaly['amount']:.2f} on {anomaly['category']}\n"
        
        response += "\nThese transactions stand out because they differ significantly from your typical spending patterns."
        
        return response
    
    def handle_balance(self, query_text):
        """Handle queries about current balance"""
        # Calculate all-time totals
        incomes = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.type == 'income'
        ).all()
        
        expenses = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.type == 'expense'
        ).all()
        
        total_income = sum(t.amount for t in incomes)
        total_expenses = sum(t.amount for t in expenses)
        balance = total_income - total_expenses
        
        # Calculate this month's totals
        today = datetime.now().date()
        first_day_current_month = today.replace(day=1)
        
        month_incomes = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.type == 'income',
            Transaction.date >= first_day_current_month
        ).all()
        
        month_expenses = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.type == 'expense',
            Transaction.date >= first_day_current_month
        ).all()
        
        month_income = sum(t.amount for t in month_incomes)
        month_expenses = sum(t.amount for t in month_expenses)
        month_balance = month_income - month_expenses
        
        # Build response
        response = f"Your current balance is ${balance:.2f}\n\n"
        
        response += f"This month:\n"
        response += f"- Income: ${month_income:.2f}\n"
        response += f"- Expenses: ${month_expenses:.2f}\n"
        response += f"- Net: ${month_balance:.2f}\n\n"
        
        response += f"All time:\n"
        response += f"- Total Income: ${total_income:.2f}\n"
        response += f"- Total Expenses: ${total_expenses:.2f}\n"
        
        return response
    
    def handle_top_expenses(self, query_text):
        """Handle queries about top expenses"""
        # Extract time period from query
        period = 'month'  # default
        if 'week' in query_text:
            period = 'week'
        elif 'year' in query_text:
            period = 'year'
        elif 'all' in query_text or 'ever' in query_text:
            period = 'all'
        
        # Calculate date range
        today = datetime.now().date()
        
        if period == 'week':
            start_date = today - timedelta(days=today.weekday())
            period_name = 'this week'
        elif period == 'month':
            start_date = today.replace(day=1)
            period_name = 'this month'
        elif period == 'year':
            start_date = today.replace(month=1, day=1)
            period_name = 'this year'
        elif period == 'all':
            start_date = datetime.min.date()
            period_name = 'all time'
        
        # Query transactions
        expenses = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.type == 'expense',
            Transaction.date >= start_date
        ).order_by(Transaction.amount.desc()).limit(10).all()
        
        # Build response
        if not expenses:
            return f"You don't have any expenses recorded for {period_name}."
        
        response = f"Your top expenses for {period_name}:\n\n"
        
        for i, expense in enumerate(expenses, 1):
            response += f"{i}. ${expense.amount:.2f} on {expense.category.name} ({expense.date.strftime('%Y-%m-%d')})"  
            if expense.description:
                response += f": {expense.description}"
            response += "\n"
        
        return response
    
    def handle_compare_months(self, query_text):
        """Handle queries comparing spending between months"""
        # Extract month names from query
        match = re.search(r'compare (spending|expenses) (between|with) (\w+) and (\w+)', query_text)
        if not match:
            return "I couldn't understand which months you want to compare. Please use the format 'compare spending between [month] and [month]'."

        month1_name = match.group(3).strip().lower()
        month2_name = match.group(4).strip().lower()
        
        # Convert month names to numbers
        month_dict = {
            'january': 1, 'february': 2, 'march': 3, 'april': 4, 'may': 5, 'june': 6,
            'july': 7, 'august': 8, 'september': 9, 'october': 10, 'november': 11, 'december': 12,
            'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'jun': 6, 'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
        }
        
        month1_num = month_dict.get(month1_name.lower())
        month2_num = month_dict.get(month2_name.lower())
        
        if not month1_num or not month2_num:
            return "I couldn't recognize one of the month names. Please use full month names like 'January' or abbreviations like 'Jan'."
        
        # Calculate date ranges (assume current year)
        year = datetime.now().year
        
        # Adjust year for each month individually
        current_month = datetime.now().month
        year1 = year
        year2 = year

        if month1_num > current_month:
            year1 -= 1
        if month2_num > current_month:
            year2 -= 1

        # Handle cases where the comparison spans across the new year
        if month1_num > month2_num:
            if year1 == year2:
                year1 -=1 # E.g., compare Dec and Jan of the same year number

        month1_start = datetime(year1, month1_num, 1).date()
        if month1_num == 12:
            month1_end = datetime(year1 + 1, 1, 1).date() - timedelta(days=1)
        else:
            month1_end = datetime(year1, month1_num + 1, 1).date() - timedelta(days=1)

        month2_start = datetime(year2, month2_num, 1).date()
        if month2_num == 12:
            month2_end = datetime(year2 + 1, 1, 1).date() - timedelta(days=1)
        else:
            month2_end = datetime(year2, month2_num + 1, 1).date() - timedelta(days=1)
        
        month1_start = datetime(year, month1_num, 1).date()
        if month1_num == 12:
            month1_end = datetime(year + 1, 1, 1).date() - timedelta(days=1)
        else:
            month1_end = datetime(year, month1_num + 1, 1).date() - timedelta(days=1)
        
        month2_start = datetime(year, month2_num, 1).date()
        if month2_num == 12:
            month2_end = datetime(year + 1, 1, 1).date() - timedelta(days=1)
        else:
            month2_end = datetime(year, month2_num + 1, 1).date() - timedelta(days=1)
        
        # Query transactions for both months
        month1_expenses = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.type == 'expense',
            Transaction.date >= month1_start,
            Transaction.date <= month1_end
        ).all()
        
        month2_expenses = Transaction.query.filter(
            Transaction.user_id == self.user_id,
            Transaction.type == 'expense',
            Transaction.date >= month2_start,
            Transaction.date <= month2_end
        ).all()
        
        # Calculate totals
        month1_total = sum(t.amount for t in month1_expenses)
        month2_total = sum(t.amount for t in month2_expenses)
        
        # Get category breakdown for both months
        month1_categories = {}
        month2_categories = {}
        all_categories = set()
        
        for expense in month1_expenses:
            category_name = expense.category.name
            all_categories.add(category_name)
            if category_name in month1_categories:
                month1_categories[category_name] += expense.amount
            else:
                month1_categories[category_name] = expense.amount
        
        for expense in month2_expenses:
            category_name = expense.category.name
            all_categories.add(category_name)
            if category_name in month2_categories:
                month2_categories[category_name] += expense.amount
            else:
                month2_categories[category_name] = expense.amount
        
        # Build response
        month1_name_full = month1_start.strftime('%B %Y')
        month2_name_full = month2_start.strftime('%B %Y')
        
        response = f"Comparing expenses between {month1_name_full} and {month2_name_full}:\n\n"
        
        response += f"{month1_name_full}: ${month1_total:.2f}\n"
        response += f"{month2_name_full}: ${month2_total:.2f}\n"
        
        if month1_total > 0 and month2_total > 0:
            change = ((month2_total - month1_total) / month1_total) * 100
            direction = "increase" if change > 0 else "decrease"
            response += f"Overall: {abs(change):.1f}% {direction} from {month1_name_full} to {month2_name_full}\n\n"
        else:
            response += "\n"
        
        # Category comparison
        response += "Category comparison:\n"
        
        for category in sorted(all_categories):
            month1_amount = month1_categories.get(category, 0)
            month2_amount = month2_categories.get(category, 0)
            
            response += f"{category}:\n"
            response += f"- {month1_name_full}: ${month1_amount:.2f}\n"
            response += f"- {month2_name_full}: ${month2_amount:.2f}\n"
            
            if month1_amount > 0 and month2_amount > 0:
                change = ((month2_amount - month1_amount) / month1_amount) * 100
                direction = "increase" if change > 0 else "decrease"
                response += f"- {abs(change):.1f}% {direction}\n"
            
            response += "\n"
        
        return response
    
    def handle_goal_progress(self, query_text):
        """Handle queries about goal progress"""
        # Extract goal name from query
        match = re.search(r'(how am I doing|progress) (on|with|towards) (my|the) (\w+) goal', query_text)
        if not match:
            # Show all goals
            goals = Goal.query.filter_by(user_id=self.user_id).all()
            
            if not goals:
                return "You don't have any savings goals set up yet."
            
            response = "Here's your progress on all savings goals:\n\n"
            
            for goal in goals:
                progress_pct = (goal.current_amount / goal.target_amount) * 100 if goal.target_amount > 0 else 0
                remaining = goal.target_amount - goal.current_amount
                
                response += f"{goal.name}:\n"
                response += f"- Target: ${goal.target_amount:.2f}\n"
                response += f"- Current: ${goal.current_amount:.2f}\n"
                response += f"- Progress: {progress_pct:.1f}%\n"
                response += f"- Remaining: ${remaining:.2f}\n"
                
                if goal.deadline:
                    days_remaining = (goal.deadline - datetime.now().date()).days
                    if days_remaining > 0:
                        response += f"- Deadline: {goal.deadline.strftime('%Y-%m-%d')} ({days_remaining} days remaining)\n"
                        
                        # Calculate required daily savings
                        daily_required = remaining / days_remaining if days_remaining > 0 else 0
                        response += f"- Required daily savings: ${daily_required:.2f}\n"
                    else:
                        response += f"- Deadline: {goal.deadline.strftime('%Y-%m-%d')} (passed)\n"
                
                response += "\n"
            
            return response
        
        goal_name = match.group(4).capitalize()
        
        # Find matching goals
        goals = Goal.query.filter(
            Goal.user_id == self.user_id,
            Goal.name.ilike(f'%{goal_name}%')
        ).all()
        
        if not goals:
            return f"I couldn't find a goal matching '{goal_name}'."
        
        # Build response for each matching goal
        response = ""
        
        for goal in goals:
            progress_pct = (goal.current_amount / goal.target_amount) * 100 if goal.target_amount > 0 else 0
            remaining = goal.target_amount - goal.current_amount
            
            response += f"Progress on {goal.name}:\n"
            response += f"- Target: ${goal.target_amount:.2f}\n"
            response += f"- Current: ${goal.current_amount:.2f}\n"
            response += f"- Progress: {progress_pct:.1f}%\n"
            response += f"- Remaining: ${remaining:.2f}\n"
            
            if goal.deadline:
                days_remaining = (goal.deadline - datetime.now().date()).days
                if days_remaining > 0:
                    response += f"- Deadline: {goal.deadline.strftime('%Y-%m-%d')} ({days_remaining} days remaining)\n"
                    
                    # Calculate required daily savings
                    daily_required = remaining / days_remaining if days_remaining > 0 else 0
                    response += f"- Required daily savings: ${daily_required:.2f}\n"
                else:
                    response += f"- Deadline: {goal.deadline.strftime('%Y-%m-%d')} (passed)\n"
            
            if goal.description:
                response += f"- Description: {goal.description}\n"
            
            response += "\n"
        
        return response
    
    def handle_help(self, query_text):
        """Handle help queries"""
        response = "I can help you with the following:\n\n"
        
        response += "📊 Transaction Analysis:\n"
        response += "- How much did I spend last month?\n"
        response += "- How much did I spend on [category]?\n"
        response += "- What income did I receive last month?\n"
        response += "- What is my current balance?\n"
        response += "- What are my top expenses?\n"
        response += "- Compare spending between [month] and [month]\n\n"
        
        response += "💰 Financial Planning:\n"
        response += "- Suggest a savings plan\n"
        response += "- Analyze my spending habits\n"
        response += "- Check my recurring expenses\n"
        response += "- Give me investment advice\n\n"
        
        response += "🛡️ Risk Management:\n"
        response += "- Analyze my debt situation\n"
        response += "- Check my emergency fund\n"
        response += "- Detect unusual spending\n"
        response += "- Forecast future expenses\n"
        response += "- Give me budgeting advice\n"
        response += "- How am I doing on my [goal] goal?\n\n"
        
        response += "🧠 AI Insights:\n"
        response += "- Forecast my future spending\n"
        response += "- Show me unusual spending\n\n"
        
        response += "Just ask me any of these questions in a natural way!"
        
        return response
    
    def handle_investment_advice(self, query_text):
        """Handle investment advice queries"""
        # Get user's financial data
        df = get_transaction_data(self.user_id)
        income_df = df[df['type'] == 'income']
        expenses_df = df[df['type'] == 'expense']
        
        if len(income_df) < 2 or len(expenses_df) < 10:
            return "I need more transaction history to provide personalized investment advice. Please continue tracking your income and expenses."
        
        # Calculate monthly averages
        monthly_income = income_df.groupby(pd.to_datetime(income_df['date']).dt.strftime('%Y-%m'))['amount'].sum().mean()
        monthly_expenses = expenses_df.groupby(pd.to_datetime(expenses_df['date']).dt.strftime('%Y-%m'))['amount'].sum().mean()
        monthly_savings = monthly_income - monthly_expenses
        
        # Generate advice based on financial situation
        response = "Based on your financial data, here's my investment advice:\n\n"
        
        if monthly_savings <= 0:
            response += "🚨 Priority: Build Emergency Fund\n"
            response += "- Focus on reducing expenses before investing\n"
            response += "- Aim to save at least 10% of your income\n"
            response += "- Consider a high-yield savings account for emergency fund\n"
        else:
            savings_rate = (monthly_savings / monthly_income) * 100
            response += f"💰 Current Savings Rate: {savings_rate:.1f}%\n\n"
            
            response += "Recommended Investment Strategy:\n"
            if savings_rate < 15:
                response += "- Start with low-risk investments (index funds, ETFs)\n"
                response += "- Focus on increasing your savings rate\n"
                response += "- Consider employer retirement matching if available\n"
            elif savings_rate < 25:
                response += "- Diversify investments across stocks and bonds\n"
                response += "- Maximize retirement account contributions\n"
                response += "- Consider dollar-cost averaging strategy\n"
            else:
                response += "- Consider more diverse investment options\n"
                response += "- Look into real estate or other alternative investments\n"
                response += "- Consider consulting a financial advisor\n"
        
        return response

    def handle_debt_analysis(self, query_text):
        """Handle debt analysis queries"""
        # Get transaction data
        df = get_transaction_data(self.user_id)
        income_df = df[df['type'] == 'income']
        expenses_df = df[df['type'] == 'expense']
        
        if len(income_df) < 2 or len(expenses_df) < 10:
            return "I need more transaction history to analyze your debt situation. Please continue tracking your transactions."
        
        # Calculate monthly averages
        monthly_income = income_df.groupby(pd.to_datetime(income_df['date']).dt.strftime('%Y-%m'))['amount'].sum().mean()
        monthly_expenses = expenses_df.groupby(pd.to_datetime(expenses_df['date']).dt.strftime('%Y-%m'))['amount'].sum().mean()
        
        # Calculate debt-related metrics
        debt_expenses = expenses_df[expenses_df['category'].str.lower().str.contains('debt|loan|mortgage|credit')]
        monthly_debt = debt_expenses.groupby(pd.to_datetime(debt_expenses['date']).dt.strftime('%Y-%m'))['amount'].sum().mean()
        
        if monthly_debt == 0:
            return "I don't see any debt-related expenses in your transactions. Make sure to categorize your debt payments correctly."
        
        # Calculate debt ratios
        debt_to_income = (monthly_debt / monthly_income) * 100
        debt_to_expenses = (monthly_debt / monthly_expenses) * 100
        
        response = "📊 Debt Analysis Summary:\n\n"
        response += f"Monthly Debt Payments: ${monthly_debt:.2f}\n"
        response += f"Debt-to-Income Ratio: {debt_to_income:.1f}%\n"
        response += f"Debt-to-Expenses Ratio: {debt_to_expenses:.1f}%\n\n"
        
        # Provide recommendations
        if debt_to_income > 43:
            response += "⚠️ Your debt-to-income ratio is high. Consider:\n"
            response += "- Debt consolidation options\n"
            response += "- Creating a debt repayment plan\n"
            response += "- Reducing non-essential expenses\n"
        elif debt_to_income > 28:
            response += "⚠️ Your debt level is moderate. Consider:\n"
            response += "- Paying more than minimum payments\n"
            response += "- Building an emergency fund\n"
            response += "- Avoiding new debt\n"
        else:
            response += "✅ Your debt level appears manageable. Consider:\n"
            response += "- Maintaining current debt management strategy\n"
            response += "- Building savings for future goals\n"
            response += "- Investing extra funds\n"
        
        return response

    def handle_emergency_fund(self, query_text):
        """Handle emergency fund queries"""
        # Get transaction data
        df = get_transaction_data(self.user_id)
        expenses_df = df[df['type'] == 'expense']
        
        if len(expenses_df) < 10:
            return "I need more transaction history to analyze your emergency fund needs. Please continue tracking your expenses."
        
        # Calculate monthly expenses
        monthly_expenses = expenses_df.groupby(pd.to_datetime(expenses_df['date']).dt.strftime('%Y-%m'))['amount'].sum().mean()
        
        # Calculate emergency fund targets
        min_target = monthly_expenses * 3
        max_target = monthly_expenses * 6
        
        response = "🎯 Emergency Fund Analysis:\n\n"
        response += f"Average Monthly Expenses: ${monthly_expenses:.2f}\n"
        response += f"Recommended Emergency Fund: ${min_target:.2f} - ${max_target:.2f}\n\n"
        
        response += "Emergency Fund Guidelines:\n"
        response += "- Aim for 3-6 months of expenses\n"
        response += "- Keep funds easily accessible\n"
        response += "- Consider high-yield savings account\n\n"
        
        response += "Building Your Emergency Fund:\n"
        response += "1. Start with a small goal (1 month of expenses)\n"
        response += "2. Set up automatic monthly transfers\n"
        response += "3. Use windfalls (tax returns, bonuses) to boost savings\n"
        response += "4. Review and adjust contribution as income changes\n"
        
        return response

    def handle_recurring_expenses(self, query_text):
        """Handle recurring expenses queries"""
        # Get transaction data
        df = get_transaction_data(self.user_id)
        expenses_df = df[df['type'] == 'expense']
        
        if len(expenses_df) < 10:
            return "I need more transaction history to analyze your recurring expenses. Please continue tracking your transactions."
        
        # Group by category and calculate statistics
        category_stats = expenses_df.groupby('category').agg({
            'amount': ['count', 'mean', 'sum']
        }).reset_index()
        
        # Identify potential recurring expenses (frequent transactions with similar amounts)
        recurring = category_stats[category_stats['amount']['count'] >= 3]
        recurring = recurring[recurring['amount']['mean'] > 0]
        
        response = "📅 Recurring Expenses Analysis:\n\n"
        
        if len(recurring) == 0:
            return "I couldn't identify any clear recurring expenses. Continue tracking your transactions for better analysis."
        
        total_recurring = recurring['amount']['sum'].sum()
        response += f"Total Recurring Expenses: ${total_recurring:.2f}\n\n"
        
        response += "Monthly Recurring Expenses by Category:\n"
        for _, row in recurring.iterrows():
            category = row['category']
            monthly_avg = row['amount']['mean']
            frequency = row['amount']['count']
            response += f"- {category}: ${monthly_avg:.2f} (occurs {frequency} times)\n"
        
        response += "\nRecommendations:\n"
        response += "1. Review subscriptions and memberships\n"
        response += "2. Look for bundling opportunities\n"
        response += "3. Negotiate better rates with providers\n"
        response += "4. Cancel unused or unnecessary services\n"
        
        return response

    def handle_spending_habits(self, query_text):
        """Handle spending habits analysis queries"""
        # Get transaction data
        df = get_transaction_data(self.user_id)
        expenses_df = df[df['type'] == 'expense']
        
        if len(expenses_df) < 10:
            return "I need more transaction history to analyze your spending habits. Please continue tracking your expenses."
        
        # Analyze spending patterns
        expenses_df['date'] = pd.to_datetime(expenses_df['date'])
        expenses_df['day_of_week'] = expenses_df['date'].dt.day_name()
        expenses_df['week_of_month'] = expenses_df['date'].dt.day // 7 + 1
        
        # Daily spending patterns
        daily_patterns = expenses_df.groupby('day_of_week').agg({
            'amount': ['count', 'mean', 'sum']
        }).reset_index()
        
        # Category breakdown
        category_breakdown = expenses_df.groupby('category')['amount'].sum().sort_values(ascending=False)
        total_spending = category_breakdown.sum()
        
        response = "🔍 Spending Habits Analysis:\n\n"
        
        # Top spending categories
        response += "Top Spending Categories:\n"
        for category, amount in category_breakdown.head(3).items():
            percentage = (amount / total_spending) * 100
            response += f"- {category}: ${amount:.2f} ({percentage:.1f}%)\n"
        
        # Daily patterns
        response += "\nSpending Patterns by Day:\n"
        for _, row in daily_patterns.iterrows():
            day = row['day_of_week']
            avg_amount = row['amount']['mean']
            count = row['amount']['count']
            response += f"- {day}: ${avg_amount:.2f} avg ({count} transactions)\n"
        
        # Identify potential areas for improvement
        response += "\nInsights & Recommendations:\n"
        
        # Check for high-frequency small purchases
        small_purchases = expenses_df[expenses_df['amount'] < 20]
        if len(small_purchases) > len(expenses_df) * 0.3:
            response += "- High number of small purchases - consider bundling or reducing frequency\n"
        
        # Check for weekend vs weekday spending
        weekend_spending = expenses_df[expenses_df['day_of_week'].isin(['Saturday', 'Sunday'])]['amount'].mean()
        weekday_spending = expenses_df[~expenses_df['day_of_week'].isin(['Saturday', 'Sunday'])]['amount'].mean()
        if weekend_spending > weekday_spending * 1.5:
            response += "- Weekend spending significantly higher - consider setting weekend budget\n"
        
        # Check for end-of-month spending
        last_week_spending = expenses_df[expenses_df['week_of_month'] == 4]['amount'].mean()
        other_weeks_spending = expenses_df[expenses_df['week_of_month'] != 4]['amount'].mean()
        if last_week_spending < other_weeks_spending * 0.5:
            response += "- Spending drops significantly at month end - consider better budget distribution\n"
        
        return response

    def handle_unknown(self, query_text):
        """Handle unknown queries"""
        return "I'm not sure how to answer that. Try asking about your spending, income, savings goals, investments, debt, or emergency fund. Type 'help' to see what I can do."