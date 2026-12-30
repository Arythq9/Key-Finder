"""Standalone landing page for the former KeyFinder address."""
import streamlit as st

DESTINATION = "https://keyfinder.streamlit.app/"
LEGACY_HOST = "key-finder-tp2yf4so3gijji6ijy8anl.streamlit.app"

st.set_page_config(page_title="KeyFinder ｜ URLが変わりました", layout="centered")
st.html(
    f"""
    <main lang="ja" style="background:#15191e;color:#f7f9fb;border-radius:18px;padding:clamp(20px,5vw,44px)">
      <strong style="color:#b6fa43;font-size:1.4rem">KeyFinder</strong>
      <h1 style="color:inherit;font-size:1.5rem">新しいサイトに移動します</h1>
      <p id="kf-notice">自動で移動しない場合は、下のボタンを押してください。</p>
      <a href="{DESTINATION}" target="_top" style="display:block;text-align:center;background:#b6fa43;color:#101416;border-radius:10px;padding:14px;text-decoration:none;font-weight:700">KeyFinderを開く →</a>
      <p style="margin:18px 0 0;color:#c4ccd4">ブックマークは keyfinder.streamlit.app に更新してください。</p>
    </main>
    <script>
    (() => {{
      if (window.location.hostname !== "{LEGACY_HOST}") return;
      const notice = document.getElementById("kf-notice");
      const fallback = (reason) => {{
        if (notice) notice.textContent = "自動移動できない場合は、下のボタンを押してください。 (" + reason + ")";
      }};
      try {{
        window.top.location.href = "{DESTINATION}";
        window.setTimeout(() => fallback("再試行"), 5000);
      }} catch (error) {{
        fallback(error.name === "SecurityError" ? "ブラウザの制限" : "移動エラー");
      }}
    }})();
    </script>
    """,
    unsafe_allow_javascript=True,
)
