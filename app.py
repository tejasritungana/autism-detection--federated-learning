import streamlit as st
import tempfile
import datetime
import random
import base64

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors

from predict import predict_severity, detect_patterns

# ================= PAGE =================
st.set_page_config(page_title="Autism Severity Screening", layout="centered")

# ================= BACKGROUND =================
def set_bg_image(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}

    .main-card {{
        background: rgba(255,255,255,0.94);
        padding: 30px;
        border-radius: 20px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.25);
    }}

    .center {{
        text-align:center;
    }}
    /* FORCE ALL UI TEXT TO PURE BLACK */
    html, body, [class*="css"] {{
        color: #000000 !important;
}}

    label, p, div, span {{
        color: #000000 !important;
}}

    h1, h2, h3, h4, h5, h6 {{
        color: #000000 !important;
}}

    .stRadio label,
    .stTextInput label,
    .stNumberInput label,
    .stMarkdown,
    .stSelectbox label {{
        color: #000000 !important;
}}


    .stButton>button {{
        background: linear-gradient(90deg,#36d1dc,#5b86e5);
        color:white;
        border-radius:12px;
        height:45px;
        font-size:16px;
        border:none;
    }}
    </style>
    """, unsafe_allow_html=True)

set_bg_image("bg_image.jpg")



st.markdown("<h1 class='center'>🏥 CareFed Autism Stage Detection System</h1>", unsafe_allow_html=True)
st.markdown("<p class='center'>🧾 Autism Severity Screening</p>", unsafe_allow_html=True)

def yes_no(question, key):
    return 1 if st.radio(question, ["No", "Yes"], key=key) == "Yes" else 0

date = datetime.datetime.now().strftime("%d-%m-%Y")
report_id = f"ASD-{datetime.datetime.strftime(datetime.datetime.now(),'%Y%m%d%H%M%S')}-{random.randint(100,999)}"

# ================= PERSONAL INFO =================
st.header(" Personal Information ")

name = st.text_input("Child Name")
age = st.number_input("Age", 1, 50, 5)
gender = st.radio("Gender", ["Male", "Female"])

family_history = yes_no("Family history of Autism?", "fh")
jaundice = yes_no("Jaundice at birth?", "jd")

# ================= BEHAVIOR =================
st.header("🧠 Behavioral Assessment")
st.info("Please answer based on the child's typical behavior.")

A1 = yes_no(
    "Does the child avoid making eye contact during conversations or interactions?",
    "A1"
)

A2 = yes_no(
    "Does the child struggle to interact or engage socially with others?",
    "A2"
)

A3 = yes_no(
    "Does the child repeat the same movements or actions (e.g., hand flapping, rocking)?",
    "A3"
)

A4 = yes_no(
    "Does the child have delayed speech development or difficulty speaking clearly?",
    "A4"
)

A5 = yes_no(
    "Does the child fail to respond when their name is called?",
    "A5"
)

A6 = yes_no(
    "Is the child overly sensitive to sounds, lights, textures, or touch?",
    "A6"
)

A7 = yes_no(
    "Does the child have difficulty engaging in pretend or imaginative play?",
    "A7"
)

A8 = yes_no(
    "Does the child show unusual reactions to sensory experiences (e.g., covering ears, avoiding textures)?",
    "A8"
)

A9 = yes_no(
    "Does the child experience learning difficulties compared to peers of the same age?",
    "A9"
)

A10 = yes_no(
    "Does the child show an intense focus on specific objects or repetitive interests?",
    "A10"
)
# ================= BUTTON =================
if st.button("Generate Report"):

    answers = [A1,A2,A3,A4,A5,A6,A7,A8,A9,A10]

    severity = predict_severity(age, gender, family_history, jaundice, answers)
    patterns = detect_patterns(answers)

    # ================= SEVERITY DISPLAY =================
    color_map = {
        "Mild": "#27ae60",
        "Moderate": "#f39c12",
        "Severe": "#e74c3c",
        "Very Severe": "#8e0e00"
    }

    st.markdown(f"""
    <div style='background:{color_map.get(severity)};
    padding:20px;border-radius:15px;text-align:center'>
    <h2 style='color:white;'>Predicted Severity: {severity}</h2>
    </div>
    """, unsafe_allow_html=True)

    st.write("Date:", date)
    st.write("Report ID:", report_id)

    severity_info = {
        "Mild": "Minor behavioral differences. Early support can improve development.",
        "Moderate": "Noticeable challenges in communication and social interaction.",
        "Severe": "Significant support needed for communication and behavior.",
        "Very Severe": "Intensive support and specialized care recommended."
    }

    st.info(severity_info.get(severity, ""))

    # ================= BEHAVIOR INSIGHTS =================
    st.subheader("🧠 Detected Behavior Patterns")

    if patterns:
        for p in patterns:
            st.markdown(f"""
            <div style="
                background-color:#f4f6f7;
                padding:12px;
                border-radius:10px;
                margin-bottom:8px;
                border-left:6px solid #3498db;">
                🧩 {p}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.write("No major behavioral patterns detected")

    # ================= KEY OBSERVATIONS =================
    st.subheader("📊 Key Observations")

    if patterns:
        st.write(
            f"The responses suggest concerns related to {', '.join(patterns[:3])}. "
            "Early support and structured guidance can improve developmental outcomes."
        )
    else:
        st.write("No significant behavioral concerns detected.")

    # ================= RECOMMENDATIONS =================
    st.subheader("🩺 Recommended Next Steps")

    recommendations = {
        "Mild": [
            "Encourage social interaction through play.",
            "Maintain structured daily routines.",
            "Use visual aids for communication.",
            "Monitor developmental milestones.",
            "Engage in interactive storytelling."
        ],
        "Moderate": [
            "Consult a pediatric specialist.",
            "Begin speech therapy.",
            "Introduce social skills training.",
            "Use visual schedules at home.",
            "Support structured learning routines."
        ],
        "Severe": [
            "Seek developmental assessment immediately.",
            "Start behavioral therapy (ABA).",
            "Create sensory-friendly environments.",
            "Use assistive communication tools.",
            "Enroll in specialized education programs."
        ],
        "Very Severe": [
            "Immediate clinical evaluation required.",
            "Continuous therapy and support needed.",
            "Provide structured and supervised care.",
            "Consult multidisciplinary specialists.",
            "Ensure a safe and predictable environment."
        ]
    }

    for rec in recommendations.get(severity, []):
        st.write("•", rec)

    # ================= PARENT GUIDANCE =================
    st.subheader("👨‍👩‍👧 Guidance for Parents")

    parent_guidance = {
        "Mild": [
            "Spend quality time playing interactive games together.",
            "Encourage eye contact during conversations.",
            "Use simple language while communicating.",
            "Praise positive social behavior.",
            "Create a calm and supportive home environment."
        ],
        "Moderate": [
            "Break instructions into small steps.",
            "Use visual cues to support communication.",
            "Encourage the child to express needs verbally.",
            "Maintain consistent daily routines.",
            "Provide supervised social interaction opportunities."
        ],
        "Severe": [
            "Use gestures or communication boards.",
            "Reduce loud noises and overwhelming stimuli.",
            "Provide a predictable daily schedule.",
            "Allow extra time for responses.",
            "Celebrate small improvements."
        ],
        "Very Severe": [
            "Maintain a quiet, structured environment.",
            "Use consistent routines to build security.",
            "Communicate using simple words or visuals.",
            "Ensure safety through supervision.",
            "Provide emotional reassurance regularly."
        ]
    }

    for tip in parent_guidance.get(severity, []):
        st.write("•", tip)

    # ================= PDF REPORT =================
    pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")

    doc = SimpleDocTemplate(
        pdf.name,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=30
    )

    styles = getSampleStyleSheet()

    title_style = styles["Heading1"]
    heading_style = styles["Heading2"]
    normal_style = styles["Normal"]

    elements = []

    elements.append(Paragraph("<para align='center'><b>Autism Screening Report</b></para>", title_style))
    elements.append(Spacer(1, 25))

    info_data = [
        ["Report ID", report_id],
        ["Date", date],
        ["Child Name", name],
        ["Age", age],
        ["Severity", severity],
    ]

    table = Table(info_data, colWidths=[150, 350])

    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
        ('BACKGROUND', (1,0), (1,0), colors.lightblue),
        ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
        ('BACKGROUND', (0,0), (0,-1), colors.whitesmoke),
        ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
        ('PADDING', (0,0), (-1,-1), 6),
    ]))

    elements.append(table)
    elements.append(Spacer(1, 25))

    elements.append(Paragraph("Severity Description", heading_style))
    elements.append(Spacer(1, 8))
    elements.append(Paragraph(severity_info.get(severity, ""), normal_style))
    elements.append(Spacer(1, 20))

    elements.append(Paragraph("Detected Patterns", heading_style))
    elements.append(Spacer(1, 8))

    if patterns:
        for p in patterns:
            elements.append(Paragraph(f"• {p}", normal_style))
    else:
        elements.append(Paragraph("No major patterns detected.", normal_style))

    elements.append(Spacer(1, 20))

    elements.append(Paragraph("Recommendations", heading_style))
    elements.append(Spacer(1, 8))

    for rec in recommendations.get(severity, []):
        elements.append(Paragraph(f"• {rec}", normal_style))

    elements.append(Spacer(1, 20))

    elements.append(Paragraph("Parent Guidance", heading_style))
    elements.append(Spacer(1, 8))

    for tip in parent_guidance.get(severity, []):
        elements.append(Paragraph(f"• {tip}", normal_style))

    elements.append(Spacer(1, 30))

    elements.append(Paragraph(
        "<i>This screening tool is for informational purposes only and does not replace professional medical diagnosis.</i>",
        styles["Italic"]
    ))

    doc.build(elements)

    with open(pdf.name, "rb") as f:
        st.download_button("📄 Download Report", f, file_name="Autism_Report.pdf")

st.markdown('</div>', unsafe_allow_html=True)
