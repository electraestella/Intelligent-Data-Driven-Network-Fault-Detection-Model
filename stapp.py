import os
import io
import datetime
import numpy as np
import joblib
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Network Fault Detection System",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# The global CSS 
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.nfds-header {
    background: linear-gradient(135deg, #0a0f1e 0%, #0d1f3c 60%, #0a2a4a 100%);
    border-bottom: 2px solid #00d4ff;
    padding: 2rem 2.5rem 1.5rem;
    border-radius: 12px;
    margin-bottom: 2rem;
}
.nfds-header h1 { font-size:1.9rem; font-weight:700; color:#ffffff; margin:0 0 0.3rem 0; letter-spacing:-0.5px; }
.nfds-header p  { color:#7ecfea; font-size:0.9rem; margin:0; }
.nfds-badge {
    display:inline-block; background:#00d4ff22; color:#00d4ff;
    border:1px solid #00d4ff55; font-family:'JetBrains Mono',monospace;
    font-size:0.7rem; padding:2px 10px; border-radius:20px;
    margin-bottom:0.8rem; letter-spacing:1px;
}
.section-label {
    font-size:0.72rem; font-weight:600; letter-spacing:1.5px;
    text-transform:uppercase; color:#00d4ff; margin-bottom:1rem;
}
.diag-normal {
    background:linear-gradient(90deg,#0a2a1a,#0d3d1f);
    border-left:5px solid #00e676; padding:1.2rem 1.5rem;
    border-radius:8px; margin-bottom:1.5rem;
}
.diag-fault {
    background:linear-gradient(90deg,#2a0a0a,#3d0d0d);
    border-left:5px solid #ff3d3d; padding:1.2rem 1.5rem;
    border-radius:8px; margin-bottom:1.5rem;
}
.diag-title { font-size:1.4rem; font-weight:700; margin:0 0 0.3rem 0; }
.diag-sub   { font-size:0.85rem; opacity:0.75; margin:0; }

.cause-card {
    background:#0d1f3c; border:1px solid #1e3a5f; border-radius:8px;
    padding:0.9rem 1.1rem; margin-bottom:0.6rem;
    font-size:0.88rem; color:#c8dff0; line-height:1.5;
}
.cause-card strong {
    color:#ff9d3d; display:block; font-size:0.75rem;
    text-transform:uppercase; letter-spacing:0.8px; margin-bottom:0.3rem;
}
.fix-card {
    background:#0a1f14; border:1px solid #1a3d28; border-radius:8px;
    padding:0.9rem 1.1rem; margin-bottom:0.6rem;
    font-size:0.88rem; color:#c8f0d8; line-height:1.5;
}
.fix-card strong {
    color:#00e676; display:block; font-size:0.75rem;
    text-transform:uppercase; letter-spacing:0.8px; margin-bottom:0.3rem;
}
.severity-critical { background:#ff3d3d22; color:#ff3d3d; border:1px solid #ff3d3d55; padding:3px 12px; border-radius:20px; font-size:0.75rem; font-weight:600; }
.severity-warning  { background:#ff9d3d22; color:#ff9d3d; border:1px solid #ff9d3d55; padding:3px 12px; border-radius:20px; font-size:0.75rem; font-weight:600; }
.severity-ok       { background:#00e67622; color:#00e676; border:1px solid #00e67655; padding:3px 12px; border-radius:20px; font-size:0.75rem; font-weight:600; }

div[data-testid="stDownloadButton"] button {
    background:linear-gradient(135deg,#00d4ff,#0077ff);
    color:#000; font-weight:700; border:none;
    border-radius:8px; padding:0.6rem 1.5rem;
    width:100%; font-size:0.9rem;
}
</style>
""", unsafe_allow_html=True)

# ── Normal ranges ─────────────────────────────────────────────────────────────
NORMAL_RANGES = {
    "Bandwidth":   (50.0, 100.0),
    "Throughput":  (40.0, 100.0),
    "Congestion":  (0.0,  20.0),
    "Packet Loss": (0.0,  1.0),
    "Latency":     (1.0,  30.0),
    "Jitter":      (0.0,  5.0),
}
UNITS = {
    "Bandwidth":   "Mbps",
    "Throughput":  "Mbps",
    "Congestion":  "%",
    "Packet Loss": "%",
    "Latency":     "ms",
    "Jitter":      "ms",
}

# ── Dynamic diagnosis engine ──────────────────────────────────────────────────
def diagnose(prediction, bandwidth, throughput, congestion,
             packet_loss, latency, jitter):
    causes, fixes = [], []

    if prediction == 0:
        causes = [
            ("All parameters within normal bounds",
             "Bandwidth, throughput, congestion, packet loss, CPU usage, and jitter "
             "are all reading within expected healthy thresholds."),
            ("No anomalous traffic patterns detected",
             "The Random Forest model found no feature combination associated "
             "with historical fault signatures in the training data."),
        ]
        fixes = [
            ("Continue monitoring",
             "Schedule automated polling every 5-15 minutes to catch early drift "
             "before it escalates into a fault."),
            ("Maintain firmware and patch cycles",
             "Ensure routers, switches, and NICs are running current firmware to "
             "prevent latent vulnerabilities from surfacing as performance faults."),
        ]
        return causes, fixes

    _, bw_hi  = NORMAL_RANGES["Bandwidth"]
    _, tp_hi  = NORMAL_RANGES["Throughput"]
    _, cg_hi  = NORMAL_RANGES["Congestion"]
    _, pl_hi  = NORMAL_RANGES["Packet Loss"]
    _, lt_hi = NORMAL_RANGES["Latency"]
    _, jt_hi  = NORMAL_RANGES["Jitter"]

    if congestion > cg_hi and packet_loss > pl_hi:
        causes.append((
            f"Severe congestion ({congestion:.1f}%) causing packet loss ({packet_loss:.2f}%)",
            "Network buffers on intermediate routers are overflowing. Packets are "
            "being dropped because arrival rate exceeds the link's forwarding capacity. "
            "This is a classic congestion-collapse pattern."
        ))
        fixes.append((
            "Implement Active Queue Management (AQM)",
            "Deploy RED (Random Early Detection) or CoDel on congested router interfaces "
            "to proactively drop packets before buffers fill completely, preventing collapse."
        ))

    if congestion > cg_hi and packet_loss <= pl_hi:
        causes.append((
            f"High congestion ({congestion:.1f}%) without packet loss yet",
            "Network utilisation is elevated but buffers have not overflowed. "
            "If left unaddressed, packet loss will follow as demand continues to grow."
        ))
        fixes.append((
            "Apply traffic shaping before congestion worsens",
            "Use QoS policies to rate-limit low-priority traffic (e.g. streaming, backups) "
            "and preserve headroom for critical services."
        ))

    if bandwidth < bw_hi * 0.5:
        causes.append((
            f"Low available bandwidth ({bandwidth:.1f} Mbps - below 50% of normal)",
            "Either the physical link is degraded, the ISP is throttling, or competing "
            "traffic is consuming capacity. Low bandwidth forces throughput down and "
            "increases queuing delay."
        ))
        fixes.append((
            "Identify bandwidth consumers with flow analysis",
            "Run NetFlow or sFlow on the uplink to identify top talkers. "
            "Rate-limit or reschedule bulk transfers (backups, OS updates) to off-peak hours."
        ))

    if throughput < bandwidth * 0.5:
        causes.append((
            f"Throughput ({throughput:.1f} Mbps) is less than 50% of bandwidth ({bandwidth:.1f} Mbps)",
            "A large gap between bandwidth and throughput indicates protocol overhead, "
            "retransmissions due to packet loss, or application-layer bottlenecks "
            "such as small TCP window sizes."
        ))
        fixes.append((
            "Tune TCP parameters and check for retransmissions",
            "Increase TCP receive window size (net.core.rmem_max on Linux). "
            "Use 'netstat -s' to check retransmission rate - high retransmits confirm "
            "that packet loss is the throughput killer."
        ))

    if jitter > jt_hi * 5:
        causes.append((
            f"Severe jitter ({jitter:.1f} ms - {jitter/jt_hi:.0f}x above normal)",
            "Highly variable packet delay points to an unstable physical link, "
            "wireless interference, or an overloaded router introducing "
            "non-deterministic queuing delays."
        ))
        fixes.append((
            "Inspect physical layer and wireless spectrum",
            "Run a cable test with a TDR on copper links. For wireless, use a spectrum "
            "analyser to identify interfering channels and switch the AP to a clean 5 GHz channel."
        ))
    elif jitter > jt_hi:
        causes.append((
            f"Elevated jitter ({jitter:.1f} ms)",
            "Moderate jitter is often caused by competing traffic bursts sharing "
            "the same queue, or a VPN/tunnel adding variable encapsulation overhead."
        ))
        fixes.append((
            "Enable per-class queuing (DSCP/WFQ)",
            "Mark latency-sensitive traffic (VoIP, video) with DSCP EF and configure "
            "Weighted Fair Queuing to serve that class with minimal delay."
        ))
        
        
    if latency > lt_hi * 5:
        causes.append((
            f"Critical latency ({latency:.1f} ms — {latency/lt_hi:.0f}x above normal)",
            "Latency this high indicates severe congestion on intermediate hops, "
            "a routing loop, or a distant endpoint with no CDN. TCP timeouts and "
            "application errors will occur at this level."))
        fixes.append((
            "Run traceroute to identify the high-latency hop",
            "Use 'tracert' (Windows) or 'traceroute' (Linux) to find which hop is "
            "introducing the delay. If it is a WAN link, engage your ISP. "
            "If it is internal, check for routing loops with 'show ip route'."))
    elif latency > lt_hi:
        causes.append((
            f"Elevated latency ({latency:.1f} ms)",
            "Latency above 30ms suggests moderate congestion, a suboptimal routing path, "
            "or QoS misconfiguration deprioritising time-sensitive traffic."))
    fixes.append((
        "Review QoS policies and routing path",
        "Ensure latency-sensitive traffic is marked with DSCP EF. "
        "Check if traffic is taking a suboptimal route and consider adding a "
        "static route or adjusting OSPF/BGP metrics to prefer a shorter path."
    ))


    if packet_loss > pl_hi * 10:
        causes.append((
            f"Critical packet loss ({packet_loss:.2f}%)",
            "Loss at this level causes TCP to enter slow-start repeatedly, "
            "collapsing throughput. Likely causes include a faulty NIC, "
            "a bad cable segment, or active DoS/DDoS traffic."
        ))
        fixes.append((
            "Run physical diagnostics and check for attack traffic",
            "Replace the suspect cable or NIC. Use 'show interfaces' (Cisco) or "
            "'ip -s link' (Linux) to confirm error counters are rising. "
            "If DDoS is confirmed, engage upstream provider for blackhole routing."
        ))

    if not causes:
        causes.append((
            "Anomalous parameter combination detected",
            "The model identified a combination of parameter values that matches "
            "fault patterns in the training data, though no single parameter is "
            "critically out of range. Monitor closely for progression."
        ))
        fixes.append((
            "Run a full network diagnostic sweep",
            "Capture a 5-minute packet trace with Wireshark and review for "
            "retransmissions, resets, and unusual protocol behaviour."
        ))

    return causes, fixes


# ── Load model & scaler ───────────────────────────────────────────────────────
BASE_DIR = r"C:\Users\user\Downloads\FinalProject Model"

@st.cache_resource

def load_artifacts():
    
    m = r"C:\Users\user\Downloads\FinalProject Model\intelligent_network_fault_model.pkl"
    
    if not os.path.exists(m):
        return None
    
    return joblib.load(m)

model = load_artifacts()

    
#     m = os.path.join(BASE_DIR, "model.pkl")
#     s = os.path.join(BASE_DIR, "scaler.pkl")
#     if not os.path.exists(m) or not os.path.exists(s):
#         return None, None
#     return joblib.load(m), joblib.load(s)

# model, scaler = load_artifacts()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="nfds-header">
    <h1>Intelligent Network Fault Detection Model System</h1>
    <p>Enter live network parameters to receive an instant diagnosis, root-cause analysis, and recommended corrective actions.</p>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error("model.pkl or scaler.pkl not found. Run python train_model.py first.")
    st.stop()

# ── Inputs ────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Network Parameters</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
with c1:
    bandwidth  = st.number_input("Bandwidth (Mbps)",  min_value=0.0, max_value=1000.0, value=75.0, step=0.5)
    throughput = st.number_input("Throughput (Mbps)", min_value=0.0, max_value=1000.0, value=65.0, step=0.5)
with c2:
    congestion  = st.number_input("Congestion (%)",  min_value=0.0, max_value=100.0, value=15.0, step=0.5)
    packet_loss = st.number_input("Packet Loss (%)", min_value=0.0, max_value=100.0, value=0.5,  step=0.1)
with c3:
    latency = st.number_input("Latency (ms)", min_value=0.0, max_value=2000.0, value=20.0, step=1.0)
    jitter  = st.number_input("Jitter (ms)",  min_value=0.0, max_value=500.0,  value=3.0,  step=0.5)

st.markdown("<br>", unsafe_allow_html=True)
run = st.button("Run Fault Analysis", use_container_width=True)

# ── Analysis ──────────────────────────────────────────────────────────────────
if run:
    param_names  = ["Bandwidth", "Throughput", "Congestion", "Packet Loss", "Latency", "Jitter"]
    param_values = [bandwidth, throughput, congestion, packet_loss, latency, jitter]

    input_data   = np.array([param_values])
    prediction = int(model.predict(input_data)[0])
    probs = model.predict_proba(input_data)[0]
    confidence   = probs[prediction] * 100
    timestamp    = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    is_fault     = prediction == 1

    causes, fixes = diagnose(prediction, bandwidth, throughput,
                              congestion, packet_loss, latency, jitter)

    if not is_fault:
        severity_html = '<span class="severity-ok">NORMAL</span>'
        diag_class    = "diag-normal"
        diag_title    = "Normal Operation"
        diag_color    = "#00e676"
    elif confidence >= 80:
        severity_html = '<span class="severity-critical">CRITICAL FAULT</span>'
        diag_class    = "diag-fault"
        diag_title    = "Anomaly Detected"
        diag_color    = "#ff3d3d"
    else:
        severity_html = '<span class="severity-warning">POSSIBLE FAULT</span>'
        diag_class    = "diag-fault"
        diag_title    = "Anomaly Detected"
        diag_color    = "#ff9d3d"

    st.markdown(f"""
    <div class="{diag_class}">
        <div style="display:flex;align-items:center;gap:1rem;flex-wrap:wrap;">
            <p class="diag-title" style="color:{diag_color};">{diag_title}</p>
            {severity_html}
        </div>
        <p class="diag-sub">Model confidence: <strong>{confidence:.1f}%</strong> &nbsp;|&nbsp; Analysed at: {timestamp}</p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.3, 1])
    DARK_BG = "#060d1a"
    PANEL   = "#0d1f3c"

    with left:
        # Chart 1 — Confidence
        st.markdown('<div class="section-label">Model Confidence</div>', unsafe_allow_html=True)
        fig1, ax1 = plt.subplots(figsize=(6, 2.2))
        fig1.patch.set_facecolor(DARK_BG); ax1.set_facecolor(PANEL)
        c_labels = ["Normal", "Anomaly"]
        c_colors = ["#00e676" if prediction == 0 else "#1a3d28",
                    "#ff3d3d" if prediction == 1 else "#3d1a1a"]
        c_bars = ax1.barh(c_labels, probs * 100, color=c_colors, height=0.4)
        for bar, val in zip(c_bars, probs):
            ax1.text(bar.get_width()+1, bar.get_y()+bar.get_height()/2,
                     f"{val*100:.1f}%", va="center", color="white", fontsize=9)
        ax1.set_xlim(0, 118); ax1.set_xlabel("Confidence (%)", color="#7ecfea", fontsize=8)
        ax1.tick_params(colors="white", labelsize=9); ax1.spines[:].set_visible(False)
        fig1.tight_layout(); st.pyplot(fig1); plt.close(fig1)

        # Chart 2 — Health deviation
        st.markdown('<div class="section-label">Parameter Health Deviation</div>', unsafe_allow_html=True)
        health = []
        for val, (lo, hi) in zip(param_values, NORMAL_RANGES.values()):
            health.append(0.0 if val <= hi else min((val - hi) / hi, 1.0))
        bar_colors2 = ["#00e676" if s==0 else ("#ff9d3d" if s<0.5 else "#ff3d3d") for s in health]
        fig2, ax2 = plt.subplots(figsize=(6, 2.8))
        fig2.patch.set_facecolor(DARK_BG); ax2.set_facecolor(PANEL)
        ax2.bar(param_names, health, color=bar_colors2, width=0.5, zorder=3)
        ax2.axhline(0.3, color="#ff9d3d", linestyle="--", linewidth=1, label="Warning", zorder=4)
        ax2.axhline(0.7, color="#ff3d3d", linestyle="--", linewidth=1, label="Critical", zorder=4)
        ax2.set_ylim(0, 1.15); ax2.set_ylabel("Deviation (0=healthy)", color="#7ecfea", fontsize=8)
        ax2.tick_params(colors="white", labelsize=7.5)
        ax2.set_xticklabels(param_names, rotation=18, ha="right", color="white")
        ax2.legend(facecolor=PANEL, labelcolor="white", fontsize=7, framealpha=0.8)
        ax2.spines[:].set_visible(False); ax2.yaxis.grid(True, color="#1e3a5f", linewidth=0.5, zorder=0)
        fig2.tight_layout(); st.pyplot(fig2); plt.close(fig2)

        # Chart 3 — Values vs normal
        st.markdown('<div class="section-label">Your Values vs Normal Range</div>', unsafe_allow_html=True)
        x = np.arange(len(param_names))
        norms = [hi for (_, hi) in NORMAL_RANGES.values()]
        fig3, ax3 = plt.subplots(figsize=(6, 2.8))
        fig3.patch.set_facecolor(DARK_BG); ax3.set_facecolor(PANEL)
        ax3.bar(x-0.18, param_values, 0.32, label="Your values", color="#00d4ff", zorder=3)
        ax3.bar(x+0.18, norms, 0.32, label="Normal upper limit", color="#1e3a5f", zorder=3)
        ax3.set_xticks(x)
        ax3.set_xticklabels(param_names, rotation=18, ha="right", fontsize=7.5, color="white")
        ax3.tick_params(colors="white", labelsize=8); ax3.set_ylabel("Value", color="#7ecfea", fontsize=8)
        ax3.legend(facecolor=PANEL, labelcolor="white", fontsize=7, framealpha=0.8)
        ax3.spines[:].set_visible(False); ax3.yaxis.grid(True, color="#1e3a5f", linewidth=0.5, zorder=0)
        fig3.tight_layout(); st.pyplot(fig3); plt.close(fig3)

        # Chart 4 — Feature importance
        st.markdown('<div class="section-label">Feature Importance (Model)</div>', unsafe_allow_html=True)
        imp = model.feature_importances_
        s_idx = np.argsort(imp)[::-1]
        s_names = [param_names[i] for i in s_idx]
        s_vals  = [imp[i] for i in s_idx]
        fig4, ax4 = plt.subplots(figsize=(6, 2.5))
        fig4.patch.set_facecolor(DARK_BG); ax4.set_facecolor(PANEL)
        grad = ["#7b2fff","#5b4fff","#3d7fff","#00aaff","#00d4ff","#00e6c8"][:len(s_names)]
        ax4.bar(s_names, s_vals, color=grad, width=0.5, zorder=3)
        ax4.set_ylabel("Importance", color="#7ecfea", fontsize=8)
        ax4.tick_params(colors="white", labelsize=7.5)
        ax4.set_xticklabels(s_names, rotation=18, ha="right", color="white")
        ax4.spines[:].set_visible(False); ax4.yaxis.grid(True, color="#1e3a5f", linewidth=0.5, zorder=0)
        fig4.tight_layout(); st.pyplot(fig4); plt.close(fig4)

    with right:
        st.markdown('<div class="section-label">Root Cause Analysis</div>', unsafe_allow_html=True)
        for title, detail in causes:
            st.markdown(f'<div class="cause-card"><strong>{title}</strong>{detail}</div>',
                        unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Recommended Corrective Actions</div>', unsafe_allow_html=True)
        for title, detail in fixes:
            st.markdown(f'<div class="fix-card"><strong>{title}</strong>{detail}</div>',
                        unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Parameter Summary</div>', unsafe_allow_html=True)
        summary_df = pd.DataFrame({
            "Parameter": [f"{n} ({UNITS[n]})" for n in param_names],
            "Value":     [round(v, 2) for v in param_values],
            "Normal Max":[NORMAL_RANGES[n][1] for n in param_names],
            "Status":    ["OK" if v <= NORMAL_RANGES[n][1] else "ABNORMAL"
                          for v, n in zip(param_values, param_names)],
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        # Download report
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Export Report</div>', unsafe_allow_html=True)

        lines = []
        lines.append("=" * 60)
        lines.append("  INTELLIGENT NETWORK FAULT DETECTION MODEL SYSTEM")
        lines.append("  Diagnostic Report")
        lines.append("=" * 60)
        lines.append(f"  Timestamp : {timestamp}")
        lines.append(f"  Result    : {'ANOMALY DETECTED' if is_fault else 'NORMAL OPERATION'}")
        lines.append(f"  Confidence: {confidence:.1f}%")
        lines.append("")
        lines.append("NETWORK PARAMETERS")
        lines.append("-" * 40)
        for n, v in zip(param_names, param_values):
            hi  = NORMAL_RANGES[n][1]
            tag = "OK" if v <= hi else "ABNORMAL"
            lines.append(f"  {n:<14} {v:>8.2f} {UNITS[n]:<5}  [{tag}]  (normal max: {hi})")
        lines.append("")
        lines.append("ROOT CAUSE ANALYSIS")
        lines.append("-" * 40)
        for i, (t, d) in enumerate(causes, 1):
            lines.append(f"  {i}. {t}")
            lines.append(f"     {d}")
            lines.append("")
        lines.append("RECOMMENDED CORRECTIVE ACTIONS")
        lines.append("-" * 40)
        for i, (t, d) in enumerate(fixes, 1):
            lines.append(f"  {i}. {t}")
            lines.append(f"     {d}")
            lines.append("")
        lines.append("=" * 60)
        lines.append("  Generated by: Intelligent Network Fault Detection Model System")
        lines.append("  Rivers State University of Science and Technology")
        lines.append("=" * 60)
        report_txt = "\n".join(lines)

        st.download_button(
            label="Download Diagnostic Report (.txt)",
            data=report_txt,
            file_name=f"network_fault_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True,
        )