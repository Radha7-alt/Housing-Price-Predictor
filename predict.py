import numpy as np
from joblib import load

def main():
    model = load("Dragon.joblib")

    # ✅ SCALED features (prepared_data[0]-style)
    features = np.array([[-0.43942006,  3.12628155, -1.12165014, -0.27288841,
                          -1.42262747, -0.239959,  -1.31238772,  2.61111401,
                          -1.0016859,  -0.5778192, -0.97491834,  0.41164221,
                          -0.86091034]])

    pred = model.predict(features)
    print("Predicted House Price:", pred[0])

if __name__ == "__main__":
    main()
