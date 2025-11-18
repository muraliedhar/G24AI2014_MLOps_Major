from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib, os

def main():
    X, y = fetch_olivetti_faces(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
    clf = DecisionTreeClassifier().fit(Xtr, ytr)

    os.makedirs("model", exist_ok=True)
    joblib.dump({"model": clf, "X_test": Xte, "y_test": yte}, "model/savedmodel.pth")
    print("Model saved to model/savedmodel.pth")

if __name__ == "__main__":
    main()