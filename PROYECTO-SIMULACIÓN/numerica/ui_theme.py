import streamlit as st

CSS = """
<style>
/* ====== Layout general ====== */
.block-container {
  padding-top: 1.0rem;
  padding-bottom: 2rem;
  max-width: 1400px;
}
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }

/* ====== Tipografía ====== */
h1, h2, h3 { letter-spacing: -0.02em; }
.mn-muted { opacity: 0.82; }

/* ====== Card principal ====== */
.mn-card {
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(255,255,255,0.03);
  border-radius: 18px;
  padding: 18px 18px 14px 18px;
  box-shadow: 0 10px 30px rgba(0,0,0,0.18);
}

/* ====== Badges ====== */
.mn-badge {
  display: inline-block;
  padding: 6px 10px;
  border-radius: 999px;
  font-size: 0.85rem;
  font-weight: 600;
  border: 1px solid rgba(255,255,255,0.14);
  background: rgba(255,255,255,0.05);
  margin-right: 6px;
  white-space: nowrap;
}
.mn-ok   { border-color: rgba(64, 255, 160, 0.28); background: rgba(64,255,160,0.08); }
.mn-warn { border-color: rgba(255, 200, 64, 0.28); background: rgba(255,200,64,0.08); }
.mn-err  { border-color: rgba(255, 64, 64, 0.28); background: rgba(255,64,64,0.08); }

/* ====== KPIs ====== */
.mn-kpi {
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(255,255,255,0.03);
  border-radius: 16px;
  padding: 14px 14px;
  height: 100%;
}
.mn-kpi .label { font-size: 0.85rem; opacity: 0.8; }
.mn-kpi .value { font-size: 1.25rem; font-weight: 800; margin-top: 6px; }

/* ====== Step blocks (paso a paso) ====== */
.mn-step {
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(255,255,255,0.03);
  border-radius: 16px;
  padding: 14px 14px;
  margin-bottom: 10px;
}
.mn-step-title {
  font-weight: 800;
  font-size: 1.02rem;
  margin-bottom: 6px;
}
.mn-step-sub {
  opacity: 0.86;
  font-size: 0.92rem;
  margin-bottom: 8px;
}
.mn-mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
  font-size: 0.92rem;
  opacity: 0.95;
}

/* ====== Dataframe rounding ====== */
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }

/* ====== Tabs nicer spacing ====== */
div[data-testid="stTabs"] { margin-top: 10px; }

/* ====== Small separators ====== */
hr { border-top: 1px solid rgba(255,255,255,0.10); }
</style>
"""

def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)

def card(title: str, subtitle: str = "", badges=None):
    badges = badges or []
    badges_html = "".join([f'<span class="mn-badge {cls}">{txt}</span>' for (txt, cls) in badges])
    st.markdown(
        f"""
        <div class="mn-card">
          <div style="display:flex; justify-content:space-between; gap:12px; align-items:flex-start;">
            <div>
              <h2 style="margin:0 0 6px 0;">{title}</h2>
              <div class="mn-muted">{subtitle}</div>
            </div>
            <div style="text-align:right; white-space:nowrap;">{badges_html}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )

def badge_row(items):
    html = "".join([f'<span class="mn-badge {cls}">{txt}</span>' for (txt, cls) in items])
    st.markdown(html, unsafe_allow_html=True)

def kpi(label: str, value: str):
    st.markdown(
        f"""
        <div class="mn-kpi">
          <div class="label">{label}</div>
          <div class="value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

def step_block(title: str, subtitle: str = "", body_md: str = ""):
    st.markdown(
        f"""
        <div class="mn-step">
          <div class="mn-step-title">{title}</div>
          <div class="mn-step-sub">{subtitle}</div>
          <div class="mn-mono">{body_md}</div>
        </div>
        """,
        unsafe_allow_html=True
    )
