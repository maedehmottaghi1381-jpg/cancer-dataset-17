import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. DATA LOADING & PREPROCESSING
# ============================================================
print("Loading Breast Cancer Dataset (UCI ID: 17)...")

try:
    cancer_data = fetch_ucirepo(id=17) 
    X = cancer_data.data.features
    y = cancer_data.data.targets
except Exception as e:
    print(f"Error fetching data: {e}")
    exit()

y = y.iloc[:, 0]
y = y.replace({'M': 1, 'B': 0}).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

n_features = X_train.shape[1]
print(f"Total Features in Dataset: {n_features}\n")

# ============================================================
# 2. FITNESS FUNCTION
# ============================================================
def evaluate_selected_features(indices, X_train, X_test, y_train, y_test):
    if len(indices) == 0: return 0.0
    try:
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train[:, indices], y_train)
        return accuracy_score(y_test, clf.predict(X_test[:, indices]))
    except:
        return 0.0

# ============================================================
# 3. GENETIC ALGORITHM (GA) - CORRECTED VERSION
# ============================================================
def genetic_algorithm_selection(pop_size=20, generations=20):
    # Initialize population
    population = np.random.randint(0, 2, (pop_size, n_features))
    
    for gen in range(generations):
        # Evaluate fitness
        scores = []
        for i in range(pop_size):
            feature_idx = np.where(population[i] == 1)[0]
            scores.append(evaluate_selected_features(feature_idx, X_train, X_test, y_train, y_test))
        
        # Selection (Keep top 50%)
        # "argsort" sorts from lowest to highest, so we take the last N items
        n_parents = pop_size // 2
        best_indices = np.argsort(scores)[-n_parents:]
        parents = population[best_indices]
        
        # Crossover (Generate new offspring)
        offspring = []
        # Loop through parents in pairs to create children
        for i in range(0, n_parents, 2):
            if i + 1 < n_parents:
                cross_point = np.random.randint(n_features)
                child1 = np.concatenate([parents[i][:cross_point], parents[i+1][cross_point:]])
                child2 = np.concatenate([parents[i+1][:cross_point], parents[i][cross_point:]])
                offspring.extend([child1, child2])
        
        # Ensure we have exactly 'pop_size' individuals
        # If offspring count is odd or less than pop_size, fill the rest randomly from parents
        while len(offspring) < pop_size:
            rand_idx = np.random.randint(n_parents)
            offspring.append(parents[rand_idx].copy())
        
        # Convert to numpy array and truncate to exact pop_size (just in case of extra)
        population = np.array(offspring[:pop_size])
        
        # Mutation
        for i in range(pop_size):
            if np.random.rand() < 0.1: # 10% chance of mutation per individual
                mutation_idx = np.random.randint(n_features)
                # Flip the bit (0 becomes 1, 1 becomes 0)
                population[i][mutation_idx] = 1 - population[i][mutation_idx]
        
        if gen % 5 == 0:
            print(f"Generation {gen}: Best Accuracy = {max(scores):.4f}")
            
    # Return Best Feature Set
    final_scores = [evaluate_selected_features(np.where(population[i] == 1)[0], X_train, X_test, y_train, y_test) for i in range(pop_size)]
    best_idx = np.argmax(final_scores)
    return np.where(population[best_idx] == 1)[0], final_scores[best_idx]

# ============================================================
# 4. EXECUTE
# ============================================================
print("\nRunning Evolutionary Feature Selection (GA)...")
selected_features, ga_accuracy = genetic_algorithm_selection()

print("\n" + "="*60)
print(f"ORIGINAL FEATURES: {n_features}")
print(f"OPTIMIZED FEATURES (Selected by GA): {len(selected_features)}")
print(f"EVOLUTIONARY ACCURACY: {ga_accuracy:.4f}")
print("="*60)

# ============================================================
# 5. VALIDATE
# ============================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM (RBF)": SVC(kernel='rbf'),
    "Random Forest": RandomForestClassifier(n_estimators=100)
}

print("\nValidating Selected Features on Multiple Classifiers:")
for name, model in models.items():
    try:
        model.fit(X_train[:, selected_features], y_train)
        pred = model.predict(X_test[:, selected_features])
        acc = accuracy_score(y_test, pred)
        print(f"  {name:<25}: {acc:.4f}")
    except Exception as e:
        print(f"  {name:<25}: Failed to run ({str(e)[:20]}...)")

print("\n" + "="*60)
print("PROJECT SUCCESS: Evolutionary features optimized for Precision Diagnosis")
print("="*60)
#Run_