import time
import bcrypt
import streamlit as st


def logout():
    st.session_state["authenticated"] = False
    st.session_state.pop("last_activity", None)


def require_login():
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    timeout = int(st.secrets["auth"]["session_timeout_minutes"]) * 60

    if st.session_state["authenticated"]:
        last_activity = st.session_state.get("last_activity", time.time())

        if time.time() - last_activity > timeout:
            logout()
            st.warning("Your session expired. Please log in again.")
        else:
            st.session_state["last_activity"] = time.time()
            if st.sidebar.button("Logout"):
                logout()
                st.rerun()
            return

    st.title("IEOS Administrator Login")

    with st.form("ieos_login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")

    if submitted:
        correct_username = st.secrets["auth"]["admin_username"]
        password_hash = st.secrets["auth"]["password_hash"]

        if username == correct_username and bcrypt.checkpw(
            password.encode("utf-8"),
            password_hash.encode("utf-8")
        ):
            st.session_state["authenticated"] = True
            st.session_state["last_activity"] = time.time()
            st.rerun()
        else:
            st.error("Invalid username or password.")

    st.stop()
