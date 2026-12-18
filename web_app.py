st.session_state.result = result
            st.session_state.fresh = True
            # ✅ Duplicate guard
            if not st.session_state.history or st.session_state.history[-1]["src"] != user_input:
                st.session_state.history.append({"src": user_input, "tgt": result})
                st.session_state.history = st.session_state.history[-20:]
            st.rerun()

    # History
    st.markdown('<div class="hist-title">🕘 Recent Translations</div>', unsafe_allow_html=True)
    if st.session_state.history:
        st.download_button(
            "⬇️ Download all recent translations",
            data=history_csv(),
            file_name="nexus_nmt_history.csv",
            mime="text/csv",
            key="download_history_main",
        )
    hist = st.session_state.history
    if not hist:
        st.markdown('<div class="hist-card hist-empty">✨ Your translations will appear here. Translate something to get started!</div>', unsafe_allow_html=True)
    else:
        for i in reversed(range(max(0, len(hist) - 5), len(hist))):
            h_left, h_right = st.columns([9, 1], vertical_alignment="center")
            with h_left:
                st.markdown(f'<div class="hist-card"><div class="hist-src">{html.escape(hist[i]["src"])}</div><div class="hist-tgt">{html.escape(str(hist[i]["tgt"]))}</div></div>', unsafe_allow_html=True)
            with h_right:
                with st.container(key=f"hist_{i}"): st.button("↺", key=f"rebtn_{i}", on_click=load_history, args=(i,), help="Use again")
        _, h_mid, _ = st.columns([2, 1, 2])
        with h_mid:
            with st.container(key="clrhist"): st.button("Clear history", key="clear_hist", on_click=clear_history, use_container_width=True)
