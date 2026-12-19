elif page == "History":
    hero()
    st.markdown('<div class="section-title">Recent translations</div>', unsafe_allow_html=True)
    if st.session_state.history:
        frame = pd.DataFrame(st.session_state.history)
        st.dataframe(frame, hide_index=True, use_container_width=True)
        st.download_button("Download history CSV", frame.to_csv(index=False).encode("utf-8-sig"), "nexus_history.csv", "text/csv")
        if st.button("Clear history"):
            st.session_state.history = []; st.rerun()
    else:
        st.info("Translations you run in this session will appear here.")

# ============================================================
# ABOUT
# ============================================================
elif page == "About":
    hero()
    st.markdown("""
    ### About Nexus NMT
    Nexus NMT is a bidirectional English–Amharic neural machine translation model.
    It uses a custom encoder–decoder Transformer implemented in PyTorch and trained
    from scratch, rather than fine-tuning pretrained weights.

    - **105.6M** total trainable parameters (approximately 44M Transformer core)
    - **2.9M** cleaned parallel sentence pairs
    - **5** completed epochs; final checkpoint at step **543,278**
    - Public evaluation on **10,000** held-out sentences
    """)
    st.markdown("[Hugging Face model](https://huggingface.co/samuel-nexus/nexus-nmt-en-am) · [GitHub](https://github.com/samuelgemechisa6751-design/Nexus-NMT) · [Live demo](https://nexus-nmt-app.streamlit.app)")

st.markdown('<div class="footer">NEXUS NMT · English ⇄ Amharic · Epoch 5 · Step 543,278 · Built with PyTorch and Streamlit · 🇪🇹</div>', unsafe_allow_html=True)
