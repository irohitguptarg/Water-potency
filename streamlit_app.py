import streamlit as st
from predictor import predict, FEATURES, MEDIANS, THRESHOLD

st.set_page_config(page_title="Water Potability Checker", page_icon="💧")
st.title("Water Potability Checker")
st.write("Enter the water measurements and the model will say whether the sample "
         "would be labeled potable in the training dataset.")

values = {}
left, right = st.columns(2)
for i, name in enumerate(FEATURES):
    median = float(MEDIANS[name])
    step = 1.0 if median > 50 else 0.1
    with (left if i % 2 == 0 else right):
        values[name] = st.number_input(name, min_value=0.0, value=round(median, 2),step=step)

unknown = st.multiselect("Measurements I don't have", FEATURES,
                         help="These are filled with the training median.")
for name in unknown:
    values[name] = None

if st.button("Check water", type="primary"):
    result = predict(values)
    if result["potable"]:
        st.success("Labeled **potable** by the model")
    else:
        st.error("Labeled **not potable** by the model")
    st.metric("Probability of potable", f"{result['probability']:.1%}")
    st.progress(result["probability"])
    st.caption(f"Decision threshold: {THRESHOLD}. ""Samples at or above it are labeled potable.")

