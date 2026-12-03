"""Design tokens, CSS and small HTML components. Light, static layout with no sidebar; responsive to phone width."""
import html
from typing import Sequence, Tuple

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Public+Sans:wght@400;500;600;700&display=swap');
:root{
  /* colour */
  --ink:#16251C; --muted:#55655A; --line:#DCE4DC; --canvas:#FFFFFF; --tint:#F3F6F2;
  --forest:#1B5E3A; --forest-soft:#E6F1E8; --amber:#8A4B08; --amber-soft:#FDF0DC; --track:#E4EBE4;
  /* 8-pt spacing scale */
  --s1:.5rem; --s2:1rem; --s3:1.5rem; --s4:2rem; --r:12px;
}
html, body, .stApp, .stApp button, .stApp input, .stApp textarea, .stApp select{
  font-family:'Public Sans',system-ui,-apple-system,'Segoe UI',sans-serif;}
.stApp [data-testid="stIconMaterial"], .stApp .material-symbols-rounded{
  font-family:'Material Symbols Rounded','Material Symbols Outlined' !important;}
/* Streamlit pulls markdown blocks up by 1rem; our HTML blocks opt out so the 16px gap between elements holds */
.tl-root{margin-bottom:0 !important;}
[data-testid="stMarkdownContainer"]:has(> .tl-root){margin-bottom:0 !important;}
.stApp{background:var(--canvas); color:var(--ink);}
.block-container{max-width:1120px; padding:var(--s4) var(--s3) 4rem;}
.block-container [data-testid="stVerticalBlock"]{gap:var(--s2);}

/* static layout: no sidebar, no Streamlit chrome */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"],
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"]{display:none !important;}
[data-testid="stHeader"]{background:transparent; height:0;}

/* header */
.tl-hero{display:flex; align-items:center; gap:var(--s2); margin-bottom:var(--s1);}
.tl-mark{flex:none; width:48px; height:48px; border-radius:var(--r); background:var(--forest); display:grid; place-items:center;}
.tl-hero h1{font-size:1.75rem; line-height:1.2; margin:0; padding:0; color:var(--ink); font-weight:700; letter-spacing:-.01em;}

/* mode bar */
.st-key-modebar{background:var(--tint); border:1px solid var(--line); border-radius:var(--r); padding:var(--s2) var(--s3);}
.tl-field{font-size:.9375rem; font-weight:600; color:var(--ink);}

/* section headings & text */
.tl-h{font-size:1.0625rem; font-weight:600; color:var(--ink); line-height:1.35; margin:0;}
.tl-sub{color:var(--muted); font-size:.9rem; line-height:1.5;}
.tl-h + .tl-sub{margin-top:.25rem;}

/* cards */
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:var(--r);}
.tl-card{border:1px solid var(--line); border-radius:var(--r); padding:var(--s3); background:var(--canvas);}
.tl-result{background:var(--forest-soft); border-color:#C6DCCB;}
.tl-species{font-family:'Fraunces',Georgia,serif; font-size:2rem; font-weight:600; line-height:1.2; color:var(--ink);
  margin:var(--s1) 0; word-break:break-word;}
.tl-row{display:flex; flex-wrap:wrap; align-items:center; gap:var(--s1) var(--s2); color:var(--muted); font-size:.95rem;}
.tl-row strong{color:var(--ink); font-variant-numeric:tabular-nums;}
.tl-empty{border:1.5px dashed #C3CFC4; border-radius:var(--r); background:var(--tint); padding:var(--s4) var(--s3);
  min-height:300px; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; gap:var(--s1);}
.tl-empty .tl-sub{max-width:36ch;}

/* metrics */
.tl-grid{display:grid; grid-template-columns:repeat(var(--n,4),minmax(0,1fr)); gap:var(--s2);}
.tl-metric{border:1px solid var(--line); border-radius:var(--r); padding:var(--s2); background:var(--canvas);}
.tl-metric .l{font-size:.85rem; color:var(--muted); font-weight:500; line-height:1.4;}
.tl-metric .v{font-size:1.375rem; font-weight:700; color:var(--ink); line-height:1.3; margin-top:.25rem;
  font-variant-numeric:tabular-nums; word-break:break-word;}

/* badges */
.tl-badge{display:inline-block; padding:.2rem .65rem; border-radius:999px; font-size:.8125rem; font-weight:600; line-height:1.4;}
.tl-badge.fast{background:#fff; color:var(--forest); border:1px solid #B5D3BC;}
.tl-badge.esc{background:var(--amber-soft); color:var(--amber); border:1px solid #F1D4A6;}

/* probability bars */
.tl-bars{display:flex; flex-direction:column; gap:var(--s2);}
.tl-bar-row{display:flex; justify-content:space-between; gap:var(--s2); font-size:.95rem; margin-bottom:.35rem;}
.tl-bar-row .n{color:var(--ink); overflow:hidden; text-overflow:ellipsis; white-space:nowrap;}
.tl-bar-row .p{color:var(--muted); font-variant-numeric:tabular-nums;}
.tl-bar.first .n{font-weight:600;} .tl-bar.first .p{color:var(--ink); font-weight:600;}
.tl-track{height:8px; border-radius:999px; background:var(--track); overflow:hidden;}
.tl-fill{height:100%; border-radius:999px; background:var(--forest);}
.tl-bar:not(.first) .tl-fill{background:#7FB08E;}

/* widgets */
[data-testid="stImage"]{width:100% !important;}
[data-testid="stImage"] img{width:100% !important; height:auto; max-height:420px; object-fit:contain; border-radius:var(--s1);}
[data-baseweb="tab-list"]{overflow-x:auto; scrollbar-width:none; gap:var(--s1); border-bottom:1px solid var(--line);}
[data-baseweb="tab-list"]::-webkit-scrollbar{display:none;}
[data-baseweb="tab"]{min-height:44px; padding:0 var(--s2); font-weight:600;}
button[kind="primary"], .stDownloadButton button{border-radius:10px; font-weight:600; min-height:44px;}
[data-testid="stFileUploader"] section{border-radius:var(--r); border:1.5px dashed #C3CFC4; background:var(--tint);}
[data-testid="stExpander"]{border:0;}
[data-testid="stExpander"] details{border:1px solid var(--line); border-radius:var(--r);}
:focus-visible{outline:2px solid var(--forest) !important; outline-offset:2px;}

@media (max-width:768px){
  .block-container{padding:var(--s2) var(--s2) 3rem;}
  .tl-hero h1{font-size:1.4rem;} .tl-mark{width:40px; height:40px;}
  .st-key-modebar{padding:var(--s2);}
  .tl-species{font-size:1.6rem;}
  .tl-grid{grid-template-columns:repeat(2,minmax(0,1fr));}
  .tl-metric:last-child:nth-child(odd){grid-column:1/-1;}
  .tl-empty{min-height:200px;}
  .stDownloadButton, .stDownloadButton button{width:100%;}
}
</style>
"""

TREE = ('<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 22v-6"/>'
        '<path d="M12 16c-3.5 0-6-2.2-6-5 0-1.6.8-3 2-3.9C8.4 4.9 10 3 12 3s3.6 1.9 4 4.1c1.2.9 2 2.3 2 3.9 0 2.8-2.5 5-6 5z"/></svg>')


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def pretty(name: str) -> str:
    return name.replace("_", " ").strip().title()


def header(title: str) -> None:
    st.markdown(f'<div class="tl-root tl-hero"><div class="tl-mark">{TREE}</div><h1>{html.escape(title)}</h1></div>',
                unsafe_allow_html=True)


def field_label(text: str) -> None:
    st.markdown(f'<div class="tl-root tl-field">{html.escape(text)}</div>', unsafe_allow_html=True)


def section(title: str, hint: str = "") -> None:
    sub = f'<div class="tl-sub">{html.escape(hint)}</div>' if hint else ""
    st.markdown(f'<div class="tl-root"><div class="tl-h">{html.escape(title)}</div>{sub}</div>', unsafe_allow_html=True)


def empty_state(title: str, text: str) -> None:
    st.markdown(f'<div class="tl-root tl-empty"><div class="tl-h">{html.escape(title)}</div>'
                f'<div class="tl-sub">{html.escape(text)}</div></div>', unsafe_allow_html=True)


def metric_grid(items: Sequence[Tuple[str, str]]) -> None:
    cells = "".join(f'<div class="tl-metric"><div class="l">{html.escape(l)}</div>'
                    f'<div class="v">{html.escape(str(v))}</div></div>' for l, v in items)
    st.markdown(f'<div class="tl-root tl-grid" style="--n:{len(items)}">{cells}</div>', unsafe_allow_html=True)


def result_card(species: str, confidence: float, escalated: bool, reason: str) -> None:
    badge = ('<span class="tl-badge esc">Escalated to L3a + L3b</span>' if escalated
             else '<span class="tl-badge fast">Fast path</span>')
    st.markdown(
        f'<div class="tl-root tl-card tl-result"><div class="tl-sub">Predicted species</div>'
        f'<div class="tl-species">{html.escape(pretty(species))}</div>'
        f'<div class="tl-row"><span><strong>{confidence:.1%}</strong> confidence</span>{badge}</div>'
        f'<div class="tl-sub" style="margin-top:var(--s1)">Routing: {html.escape(reason)}</div></div>',
        unsafe_allow_html=True)


def prob_bars(rows: Sequence[Tuple[str, float]]) -> None:
    out = [f'<div class="tl-bar{" first" if i == 0 else ""}"><div class="tl-bar-row">'
           f'<span class="n">{html.escape(pretty(n))}</span><span class="p">{p:.2%}</span></div>'
           f'<div class="tl-track"><div class="tl-fill" style="width:{max(p, 0.004) * 100:.1f}%"></div></div></div>'
           for i, (n, p) in enumerate(rows)]
    st.markdown(f'<div class="tl-root tl-bars">{"".join(out)}</div>', unsafe_allow_html=True)
