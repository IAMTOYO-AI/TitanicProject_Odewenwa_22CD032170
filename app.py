import os
from flask import Flask, render_template, request, jsonify
from model import TitanicSurvivalModel

# Application Instance
voyage_app = Flask(__name__)

# Core Model Logic
safety_monitor = TitanicSurvivalModel()

def initialize_engine():
    """Confirms model health and availability"""
    ready = safety_monitor.load_model()
    if not ready:
        print("Model file not detected. Commencing training...")
        from model import train_and_save_model
        train_and_save_model()
        safety_monitor.load_model()

initialize_engine()

@voyage_app.route('/')
def main_view():
    """Displays the passenger entry portal"""
    return render_template('index.html')

@voyage_app.route('/get-survival-odds', methods=['POST'])
def run_simulation():
    """Calculates survival probability based on passenger demographics"""
    try:
        raw_input = request.get_json()
        
        # Mapping inputs to clear variables
        p_stats = {
            'pclass': int(raw_input.get('pclass', 0)),
            'sex': str(raw_input.get('sex', '')).lower(),
            'age': float(raw_input.get('age', 0)),
            'sibsp': int(raw_input.get('sibsp', 0)),
            'parch': int(raw_input.get('parch', 0)),
            'fare': float(raw_input.get('fare', 0)),
            'embarked': str(raw_input.get('embarked', '')).upper()
        }

        # Data Validation Suite
        validation_rules = [
            (p_stats['pclass'] in [1, 2, 3], "Invalid ticket class (Must be 1, 2, or 3)"),
            (p_stats['sex'] in ['male', 'female'], "Biological sex must be specified"),
            (0 <= p_stats['age'] <= 100, "Age must be a valid number between 0 and 100"),
            (p_stats['fare'] >= 0, "Ticket fare cannot be a negative value"),
            (p_stats['embarked'] in ['S', 'C', 'Q'], "Embarkation point must be S, C, or Q")
        ]

        for condition, error_msg in validation_rules:
            if not condition:
                return jsonify({'status': 'invalid', 'message': error_msg}), 400

        # Inference Execution
        is_survivor, chance = safety_monitor.predict(**p_stats)

        return jsonify({
            'status': 'success',
            'outcome': {
                'survived_status': bool(is_survivor),
                'probability_score': round(float(chance * 100), 2),
                'verdict': 'Survivor identified ✓' if is_survivor else 'Casualty predicted ✗',
                'meta_data': p_stats
            }
        })

    except Exception as failure:
        return jsonify({'status': 'error', 'message': str(failure)}), 500

if __name__ == '__main__':
    # Local runtime configuration
    voyage_app.run(host='0.0.0.0', port=5005, debug=False)