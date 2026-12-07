from __future__ import annotations

import streamlit as st

from src.dashboard import ui

ui.setup("Data and limits", "What the models were trained on and where they can be wrong. Read this before trusting a result.", "📚")
ui.sidebar_status()
info = ui.need_api(ui.api().model)
c1, c2 = st.columns(2)
with c1:
    st.markdown("#### What the labels mean")
    st.markdown(f"- {ui.pill('Reflective', ui.TEAL)} the sign shows clear retro-reflective material.\n"
                f"- {ui.pill('Non-Reflective', ui.ORANGE)} the sign is faded, damaged or not reflective: **this is the class that needs action**.",
                unsafe_allow_html=True)
    st.markdown("#### Getting good results")
    st.markdown("- Photograph the sign face on, in daylight, with the sign filling a reasonable part of the picture.\n"
                "- Far-away or tiny signs are found less often. Lower the confidence and look at the 'review' flags.\n"
                "- Very small signs may be seen but not classified; the count is shown under the picture.\n"
                "- Phone photos are rotated upright and solid black borders are cut automatically, as in training.")
with c2:
    st.markdown("#### Known caveats of the released model")
    for c in info.get("caveats") or ["none recorded"]:
        st.markdown(f"- {c}")
    st.markdown("#### Data version")
    ui.key_values(info.get("dataset"), "No dataset information in the model card.")
st.markdown("#### Responsible use")
st.info("The result is decision support. A Non-Reflective detection or a low score should be confirmed by a person before maintenance is ordered, "
        "and an empty result does not prove there is no sign.")
