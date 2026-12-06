
import streamlit as st


def load_theme():

    st.markdown(
        """
        <style>

        /* =========================================
           IEOS — GLOBAL DESIGN SYSTEM
        ========================================= */

        :root {
            --bg: #07111f;
            --bg-secondary: #0b1929;
            --panel: #101f33;
            --panel-light: #172b43;
            --border: #29445f;

            --cyan: #42d9f5;
            --blue: #5596ff;
            --green: #39d99b;
            --red: #ff6262;
            --orange: #ffb454;

            --text: #edf5ff;
            --muted: #91a6bf;

            --radius: 14px;
            --transition: 0.2s ease;
        }

        /* =========================================
           GLOBAL
        ========================================= */

        html, body, [class*="css"] {
            font-family:
                Inter,
                "Segoe UI",
                Arial,
                sans-serif;
        }

        .stApp {
            background:
                radial-gradient(
                    ellipse at 85% 0%,
                    rgba(38, 135, 180, 0.14),
                    transparent 38%
                ),
                linear-gradient(
                    140deg,
                    #07111f,
                    #0b192a 60%,
                    #07111f
                );

            color: var(--text);
        }

        .block-container {
            max-width: 1500px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3, h4 {
            color: var(--text) !important;
            font-weight: 750 !important;
            letter-spacing: -0.5px;
        }

        h1 {
            font-size: clamp(1.8rem, 3vw, 2.5rem) !important;
        }

        h2 {
            font-size: 1.65rem !important;
        }

        h3 {
            font-size: 1.25rem !important;
        }

        p, label, span {
            letter-spacing: 0.1px;
        }

        [data-testid="stHeader"] {
            background: rgba(7, 17, 31, 0.94);
        }

        /* =========================================
           SIDEBAR
        ========================================= */

        [data-testid="stSidebar"] {
            background:
                linear-gradient(
                    180deg,
                    #101f33,
                    #091423
                );

            border-right: 1px solid var(--border);
        }

        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1rem;
        }

        [data-testid="stSidebar"] a {
            border-radius: 9px;
            transition: var(--transition);
        }

        [data-testid="stSidebar"] a:hover {
            background: rgba(66, 217, 245, 0.12);
        }

        [data-testid="stSidebar"] h3 {
            font-size: 12px;
            letter-spacing: 1.5px;
            color: var(--cyan) !important;
        }

        .sidebar-brand {
            padding: 15px 5px 23px;
            border-bottom: 1px solid var(--border);
            margin-bottom: 20px;
        }

        .sidebar-logo {
            font-size: 30px;
            font-weight: 800;
            color: #f2f7ff;
            letter-spacing: 1px;
        }

        .sidebar-subtitle {
            color: var(--cyan);
            font-size: 10px;
            letter-spacing: 2px;
            font-weight: 800;
            line-height: 1.7;
            margin-top: 8px;
        }

        .sidebar-description {
            color: var(--muted);
            font-size: 11px;
            margin-top: 12px;
        }

        .sidebar-footer {
            border-top: 1px solid var(--border);
            margin-top: 35px;
            padding: 20px 5px;
        }

        .footer-heading {
            color: var(--cyan);
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 2px;
        }

        .footer-text {
            color: var(--muted);
            font-size: 11px;
            margin-top: 10px;
            line-height: 1.6;
        }

        .footer-version {
            color: #7890aa;
            font-size: 10px;
            margin-top: 12px;
        }

        /* =========================================
           CONNECTION STATUS
        ========================================= */

        .status-indicator {
            display: flex;
            align-items: center;
            gap: 9px;

            padding: 11px;

            background: rgba(57, 217, 155, 0.09);
            border: 1px solid rgba(57, 217, 155, 0.23);

            border-radius: 9px;

            color: #83efbd;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.7px;
        }

        .status-indicator.offline {
            background: rgba(255, 90, 90, 0.09);
            border-color: rgba(255, 90, 90, 0.25);
            color: #ff9999;
        }

        .status-dot {
            width: 8px;
            height: 8px;
            display: inline-block;
            border-radius: 50%;
            background: var(--green);
            box-shadow: 0 0 10px var(--green);
        }

        .offline-dot {
            background: var(--red);
            box-shadow: 0 0 10px var(--red);
        }

        /* =========================================
           METRIC CARDS
        ========================================= */

        [data-testid="stMetric"] {
            background:
                linear-gradient(
                    145deg,
                    #172d47,
                    #101e31
                );

            border: 1px solid var(--border);
            border-radius: var(--radius);

            padding: 18px;

            box-shadow:
                0 8px 25px rgba(0, 0, 0, 0.15);

            transition: var(--transition);
        }

        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            border-color: var(--cyan);

            box-shadow:
                0 10px 30px rgba(66, 217, 245, 0.10);
        }

        [data-testid="stMetricLabel"] {
            color: var(--muted) !important;
            font-weight: 600;
        }

        [data-testid="stMetricValue"] {
            color: #f4f8ff !important;
            font-weight: 800;
        }

        /* =========================================
           BUTTONS
        ========================================= */

        div.stButton > button,
        div.stDownloadButton > button {
            border: 1px solid #32718a;
            border-radius: 10px;

            background:
                linear-gradient(
                    110deg,
                    #12364d,
                    #164c68
                );

            color: #effcff;
            font-weight: 650;

            transition: var(--transition);
        }

        div.stButton > button:hover,
        div.stDownloadButton > button:hover {
            border-color: var(--cyan);
            color: white;

            box-shadow:
                0 0 18px rgba(66, 217, 245, 0.18);

            transform: translateY(-1px);
        }

        div.stButton > button:focus-visible,
        div.stDownloadButton > button:focus-visible {
            outline: 2px solid var(--cyan);
            outline-offset: 3px;
        }

        /* =========================================
           INPUTS
        ========================================= */

        [data-testid="stFileUploader"] {
            background: rgba(21, 41, 65, 0.55);
            border: 1px dashed #3d718d;
            border-radius: 12px;
            padding: 12px;
        }

        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextArea"] textarea {
            background: #101e31;
            border: 1px solid var(--border);
            color: var(--text);
            border-radius: 9px;
        }

        [data-testid="stTextInput"] input:focus,
        [data-testid="stNumberInput"] input:focus,
        [data-testid="stTextArea"] textarea:focus {
            border-color: var(--cyan);
            box-shadow: 0 0 0 1px var(--cyan);
        }

        [data-testid="stSelectbox"] > div > div,
        [data-testid="stMultiSelect"] > div > div {
            background: #101e31;
            border-radius: 9px;
        }

        [data-testid="stSlider"] {
            padding-top: 8px;
        }

        /* =========================================
           TABS
        ========================================= */

        [data-baseweb="tab-list"] {
            gap: 10px;
            border-bottom: 1px solid var(--border);
        }

        button[data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            transition: var(--transition);
        }

        button[data-baseweb="tab"]:hover {
            color: var(--cyan);
            background: rgba(66, 217, 245, 0.07);
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            color: var(--cyan);
            border-bottom-color: var(--cyan);
        }

        /* =========================================
           EXPANDERS AND FORMS
        ========================================= */

        [data-testid="stExpander"],
        [data-testid="stForm"] {
            border: 1px solid var(--border);
            border-radius: 12px;
            background: rgba(16, 30, 49, 0.55);
        }

        [data-testid="stExpander"]:hover {
            border-color: #3c7693;
        }

        /* =========================================
           DATA TABLES
        ========================================= */

        [data-testid="stDataFrame"],
        [data-testid="stTable"] {
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
        }

        /* =========================================
           ALERTS
        ========================================= */

        [data-testid="stAlert"] {
            border-radius: 10px;
            border: 1px solid var(--border);
        }

        /* =========================================
           PROGRESS BARS
        ========================================= */

        [data-testid="stProgressBar"] > div {
            background: #1b3047;
            border-radius: 20px;
        }

        [data-testid="stProgressBar"] > div > div {
            background: linear-gradient(
                90deg,
                var(--blue),
                var(--cyan)
            );
            border-radius: 20px;
        }

        /* =========================================
           IEOS HERO SECTION
        ========================================= */

        .ieos-kicker {
            color: var(--cyan);
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 3px;
        }

        .ieos-hero {
            padding: 34px;

            border: 1px solid #294765;
            border-radius: 18px;

            background:
                radial-gradient(
                    circle at 90% 15%,
                    rgba(66, 217, 245, 0.16),
                    transparent 32%
                ),
                linear-gradient(
                    120deg,
                    #142a43,
                    #10243a,
                    #12394a
                );

            box-shadow:
                0 12px 35px rgba(0, 0, 0, 0.2);
        }

        .ieos-hero-title {
            color: #f4f8ff;
            font-size: clamp(30px, 4vw, 44px);
            font-weight: 800;
            margin-top: 12px;
        }

        .ieos-hero-subtitle {
            color: #b4c8df;
            font-size: 15px;
            line-height: 1.7;
            margin-top: 12px;
        }

        /* =========================================
           INFORMATION CARDS
        ========================================= */

        .ieos-card {
            min-height: 170px;
            padding: 19px;

            border-radius: 14px;
            border: 1px solid var(--border);

            background:
                linear-gradient(
                    145deg,
                    #152941,
                    #0e1a2b
                );

            transition:
                transform var(--transition),
                border-color var(--transition);
        }

        .ieos-card:hover {
            transform: translateY(-3px);
            border-color: var(--cyan);
        }

        /* =========================================
           IMAGES
        ========================================= */

        [data-testid="stImage"] {
            border-radius: 12px;
            overflow: hidden;
        }

        [data-testid="stImage"] img {
            border-radius: 12px;
        }

        /* =========================================
           DIVIDERS AND FOOTER
        ========================================= */

        hr {
            border-color: var(--border);
        }

        .ieos-footer {
            color: var(--muted);
            font-size: 11px;
            text-align: center;
            padding: 15px 0;
        }

        #MainMenu,
        footer {
            visibility: hidden;
        }

        /* =========================================
           RESPONSIVE DESIGN
        ========================================= */

        @media (max-width: 768px) {

            .block-container {
                padding-top: 1rem;
                padding-bottom: 2rem;
            }

            .ieos-hero {
                padding: 22px;
            }

            .ieos-hero-title {
                font-size: 29px;
            }

            [data-testid="stMetric"] {
                padding: 12px;
            }

        }

        /* =========================================
           ACCESSIBILITY
        ========================================= */

        @media (prefers-reduced-motion: reduce) {

            *,
            *::before,
            *::after {
                transition-duration: 0.01ms !important;
                animation-duration: 0.01ms !important;
                scroll-behavior: auto !important;
            }

        }

        </style>
        """,
        unsafe_allow_html=True
    )
