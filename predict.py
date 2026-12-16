import torch
import numpy as np
from model import SeverityClassifier
from datautils import GLOBAL_FEATURES

# Load trained model
model = SeverityClassifier(input_dim=len(GLOBAL_FEATURES))
model.load_state_dict(torch.load("global_model.pth", map_location="cpu"))
model.eval()


def prepare_input(age, gender, family_history, jaundice, answers):
    """
    Convert user inputs into model feature vector
    """

    features = {col: 0 for col in GLOBAL_FEATURES}

    if "age" in features:
        features["age"] = age

    if "sex" in features:
        features["sex"] = 1 if gender == "Female" else 0

    if "family_mem_with_asd" in features:
        features["family_mem_with_asd"] = 1 if family_history == "Yes" else 0

    if "jaundice" in features:
        features["jaundice"] = 1 if jaundice == "Yes" else 0

    # Add questionnaire answers A1–A10
    for i in range(1, 11):
        col = f"a{i}_score"
        if col in features:
            features[col] = answers[i-1]

    return np.array(list(features.values()), dtype=np.float32)


def predict_severity(age, gender, family_history, jaundice, answers):
    """
    Model evaluates behavioral patterns.
    Severity is determined using clinical scoring.
    """

    input_data = prepare_input(age, gender, family_history, jaundice, answers)

    with torch.no_grad():
        output = model(torch.tensor(input_data).unsqueeze(0))

        # 🔥 Convert to probabilities
        probs = torch.softmax(output, dim=1)

    # ================= TERMINAL PRINTS =================
    print("\n=========== MODEL OUTPUT ===========")
    print("Raw Output (Logits):", output.numpy())
    print("Probabilities:", probs.numpy())

    predicted_class = torch.argmax(probs, dim=1).item()

    severity_map = {
        0: "Mild",
        1: "Moderate",
        2: "Severe",
        3: "Very Severe"
    }

    model_severity = severity_map[predicted_class]

    print("Predicted Class Index:", predicted_class)
    print("Model Severity:", model_severity)

    # ================= YOUR ORIGINAL LOGIC (UNCHANGED) =================
    total_score = sum(answers)

    if total_score <= 3:
        severity = "Mild"
    elif total_score <= 5:
        severity = "Moderate"
    elif total_score <= 7:
        severity = "Severe"
    else:
        severity = "Very Severe"

    print("Final Displayed Severity:", severity)
    print("====================================\n")

    return severity


# =========================================================
# EXPLAINABLE AI — DETECT BEHAVIOR PATTERNS
# =========================================================
def detect_patterns(answers):
    """
    Identify behavioral patterns from questionnaire answers
    """

    patterns = []

    # Social interaction
    if answers[0] == 1 or answers[1] == 1 or answers[4] == 1:
        patterns.append("Social Interaction Difficulty")

    # Communication delay
    if answers[3] == 1:
        patterns.append("Communication Delay")

    # Repetitive behaviors
    if answers[2] == 1 or answers[9] == 1:
        patterns.append("Repetitive Behavior Traits")

    # Sensory sensitivity
    if answers[5] == 1 or answers[7] == 1:
        patterns.append("Sensory Sensitivity")

    # Learning & cognitive
    if answers[6] == 1 or answers[8] == 1:
        patterns.append("Learning & Cognitive Challenges")

    return patterns