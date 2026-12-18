import hashlib
import hmac
import streamlit as st


def verify_password(password, stored_hash):
    """Verify a password against salt:PBKDF2 hash."""
    try:
        salt, expected_hash = stored_hash.split(":", 1)
        actual_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt),
            310000
        ).hex()
        return hmac.compare_digest(actual_hash, expected_hash)
    except (ValueError, TypeError):
        return False


def current_user():
    if st.session_state.get("authenticated"):
        return {
            "username": st.session_state.get("username"),
            "role": st.session_state.get("role")
        }
    return None


def logout():
    for key in ("authenticated", "username", "role"):
        st.session_state.pop(key, None)


def require_role(allowed_roles):
    """Display login and stop execution unless the user's role is allowed."""
    user = current_user()

    if user and user["role"] in allowed_roles:
        with st.sidebar:
            st.success(
                f"Signed in: {user['username']} ({user['role']})"
            )
            if st.button("Logout", key="auth_logout"):
                logout()
                st.rerun()
        return user

    if user:
        st.error("Your account does not have permission to access this page.")
        with st.sidebar:
            if st.button("Logout", key="auth_logout_denied"):
                logout()
                st.rerun()
        st.stop()

    st.sidebar.subheader("Secure Staff Login")

    with st.sidebar.form("staff_login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")

    if submitted:
        accounts = st.secrets.get("accounts", {})
        account = accounts.get(username.strip().lower())

        if account:
            stored_hash = account.get("password_hash", "")
            role = account.get("role", "")

            if (
                verify_password(password, stored_hash)
                and role in ("HR", "CEO")
            ):
                st.session_state["authenticated"] = True
                st.session_state["username"] = username.strip().lower()
                st.session_state["role"] = role
                st.rerun()

        st.sidebar.error("Invalid username or password.")

    st.info("This page requires an authorized staff account.")
    st.stop()