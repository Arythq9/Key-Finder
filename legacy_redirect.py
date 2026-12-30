"""Standalone entry point for the original KeyFinder address."""
import streamlit as st

DESTINATION = "https://keyfinder.streamlit.app/"
LEGACY_HOST = "key-finder-tp2yf4so3gijji6ijy8anl.streamlit.app"

st.set_page_config(page_title="KeyFinder", layout="wide")
st.html(
    f"""
    <style>
      .stMainBlockContainer {{padding:0 !important;max-width:none !important}}
      #kf-entry {{background:#101216;color:#f0f4f7;min-height:100dvh}}
      #kf-entry a {{color:#b6fa43;font-weight:700}}
      #kf-entry nav {{padding:12px 10px;text-align:center;font-size:14px}}
      #kf-entry iframe {{display:block;border:0;width:100%;height:calc(100dvh - 52px)}}
    </style>
    <section id="kf-entry" lang="ja">
      <nav>URLが変わりました。<a href="{DESTINATION}" target="_blank" rel="noopener noreferrer">新しいURLで開く ↗</a></nav>
      <div id="kf-view"></div>
    </section>
    <script>
    (() => {{
      if (window.location.hostname !== "{LEGACY_HOST}") return;
      try {{
        window.top.location.href = "{DESTINATION}";
      }} catch (error) {{
        // Use the public Streamlit embed when top-level navigation is restricted.
        const view = document.getElementById("kf-view");
        if (!view || view.firstElementChild) return;
        const app = document.createElement("iframe");
        app.title = "KeyFinder";
        app.src = "{DESTINATION}?embed=true";
        view.appendChild(app);
      }}
    }})();
    </script>
    """,
    unsafe_allow_javascript=True,
)
