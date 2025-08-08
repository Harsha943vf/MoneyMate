import random
from datetime import datetime, timedelta
from app import app, db, User, Transaction, Category, Goal

def seed_data():
    with app.app_context():
        # Check if data already exists
        if Transaction.query.count() > 0:
            print("Database already seeded.")
            return

        # Get user and categories
        user = User.query.first()
        if not user:
            print("No user found. Please create a user first.")
            return

        categories = {c.name: c.id for c in Category.query.filter_by(user_id=user.id).all()}

        # Define transaction data
        transactions = []
        today = datetime.now().date()

        # Generate income transactions
        for i in range(6):
            transactions.append({
                'user_id': user.id,
                'date': today - timedelta(days=i*30),
                'type': 'income',
                'amount': random.uniform(3000, 5000),
                'description': 'Salary',
                'category_id': categories.get('Salary')
            })

        # Generate expense transactions
        expense_categories = {
            'Food': (50, 200),
            'Transportation': (20, 100),
            'Housing': (1000, 1500),
            'Utilities': (100, 300),
            'Entertainment': (30, 150),
            'Healthcare': (50, 500),
            'Shopping': (50, 400)
        }

        for i in range(180):
            date = today - timedelta(days=i)
            # Add 1 to 3 expenses per day
            for _ in range(random.randint(1, 3)):
                category_name = random.choice(list(expense_categories.keys()))
                min_amount, max_amount = expense_categories[category_name]
                transactions.append({
                    'user_id': user.id,
                    'date': date,
                    'type': 'expense',
                    'amount': random.uniform(min_amount, max_amount),
                    'description': f'{category_name} purchase',
                    'category_id': categories.get(category_name)
                })

        # Create Transaction objects
        for t_data in transactions:
            if t_data['category_id']:
                transaction = Transaction(
                    user_id=t_data['user_id'],
                    date=t_data['date'],
                    type=t_data['type'],
                    amount=round(t_data['amount'], 2),
                    description=t_data['description'],
                    category_id=t_data['category_id']
                )
                db.session.add(transaction)

        # Create a sample goal
        if Goal.query.filter_by(user_id=user.id).count() == 0:
            goal = Goal(
                user_id=user.id,
                name='Vacation Fund',
                target_amount=5000,
                current_amount=750,
                deadline=today + timedelta(days=365)
            )
            db.session.add(goal)

        # Commit to database
        db.session.commit()
        print("Database seeded successfully!")

if __name__ == '__main__':
    seed_data()