import streamlit as st

CSS = """
<style>
/* ====== Layout general ====== */
.block-container {
  padding-top: 1.5rem;
  padding-bottom: 2rem;
  max-width: 1400px;
}
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }

/* ====== Tipografía ====== */
body, p, div, span, label, input, textarea, select, li {
  font-size: 1.25rem !important;
  line-height: 1.8 !important;
}

h1 { 
  font-size: 3.2rem !important;
  letter-spacing: -0.02em;
  margin-bottom: 1.5rem !important;
}

h2 { 
  font-size: 2.5rem !important;
  letter-spacing: -0.02em;
  margin-bottom: 1.2rem !important;
  margin-top: 2rem !important;
}

h3 { 
  font-size: 1.9rem !important;
  letter-spacing: -0.02em;
  margin-bottom: 1rem !important;
  margin-top: 1.5rem !important;
  font-weight: 700 !important;
}

.mn-muted { 
  opacity: 0.82;
  font-size: 1.2rem !important;
}

/* Fórmulas matemáticas más grandes */
.katex, .katex-display {
  font-size: 1.3em !important;
}

.katex-display {
  margin: 1.5em 0 !important;
}

/* Listas más espaciadas */
ul, ol {
  padding-left: 2rem !important;
  margin: 1rem 0 !important;
}

li {
  margin-bottom: 0.8rem !important;
}

strong {
  font-weight: 700 !important;
}

/* ====== Card principal ====== */
.mn-card {
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(255,255,255,0.03);
  border-radius: 18px;
  padding: 24px 24px 20px 24px;
  box-shadow: 0 10px 30px rgba(0,0,0,0.18);
  margin-bottom: 20px;
}

/* ====== Badges ====== */
.mn-badge {
  display: inline-block;
  padding: 8px 14px;
  border-radius: 999px;
  font-size: 1.0rem !important;
  font-weight: 600;
  border: 1px solid rgba(255,255,255,0.14);
  background: rgba(255,255,255,0.05);
  margin-right: 8px;
  white-space: nowrap;
  line-height: 1.4 !important;
}
.mn-ok   { border-color: rgba(64, 255, 160, 0.28); background: rgba(64,255,160,0.08); }
.mn-warn { border-color: rgba(255, 200, 64, 0.28); background: rgba(255,200,64,0.08); }
.mn-err  { border-color: rgba(255, 64, 64, 0.28); background: rgba(255,64,64,0.08); }

/* ====== KPIs ====== */
.mn-kpi {
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(255,255,255,0.03);
  border-radius: 16px;
  padding: 18px 18px;
  height: 100%;
}
.mn-kpi .label { 
  font-size: 1.05rem !important; 
  opacity: 0.8;
  margin-bottom: 8px;
  line-height: 1.5 !important;
}
.mn-kpi .value { 
  font-size: 1.6rem !important; 
  font-weight: 800; 
  margin-top: 8px;
  line-height: 1.3 !important;
}

/* ====== Step blocks (paso a paso) ====== */
.mn-step {
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(255,255,255,0.03);
  border-radius: 16px;
  padding: 18px 18px;
  margin-bottom: 14px;
}
.mn-step-title {
  font-weight: 800;
  font-size: 1.3rem !important;
  margin-bottom: 10px;
  line-height: 1.4 !important;
}
.mn-step-sub {
  opacity: 0.86;
  font-size: 1.1rem !important;
  margin-bottom: 12px;
  line-height: 1.6 !important;
}
.mn-mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
  font-size: 1.05rem !important;
  opacity: 0.95;
  line-height: 1.7 !important;
  white-space: pre-wrap;
  word-wrap: break-word;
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
