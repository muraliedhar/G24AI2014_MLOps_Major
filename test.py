import joblib

def main():
    d = joblib.load("model/savedmodel.pth")
    print("Accuracy =", d["model"].score(d["X_test"], d["y_test"]))

if __name__ == "__main__":
    main()