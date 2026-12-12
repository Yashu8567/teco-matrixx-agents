# TECO Charging Desk

A multi-agent team that works a TECO customer complaint about Matrixx charging:
double charges, blocked data after a renewal, roaming charged at the wrong tariff.

A supervisor dispatches three specialists in parallel (charging events, balances and provisioning,
tariffs). A resolver proposes a fix, and a checker approves it only if hard policy rules and a model
review both pass. Then a customer reply is drafted.

Model: `openai/gpt-oss-120b` on Groq. Data: synthetic (`matrixx_mock.py`). No TECO system is contacted.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit front end |
| `agents.py` | The LangGraph team: supervisor, specialists, resolver, checker, writer |
| `matrixx_mock.py` | Synthetic Matrixx-style data and the tools the specialists call |
| `requirements.txt` | Python packages (Streamlit Cloud installs these) |
| `.streamlit/secrets.toml` | Your Groq key, local only (not committed) |

## Run it on your computer

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` with your key (use the same key as in your `.env` file):

```toml
GROQ_API_KEY = "your_groq_key"
```

Start the app:

```bash
streamlit run app.py
```

If you are on a corporate network that re-signs HTTPS traffic and you see
`CERTIFICATE_VERIFY_FAILED`, point Python at your company root certificate
(`SSL_CERT_FILE=/path/to/bundle.pem streamlit run app.py`).

## Deploy on Streamlit Community Cloud

1. Push this folder to GitHub (the `.gitignore` keeps `secrets.toml` out).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Choose this repository, branch `main`, and main file path `app.py`.
4. Open **Advanced settings**, pick Python 3.12, and paste the contents of your local `secrets.toml`
   into **Secrets**:

   ```toml
   GROQ_API_KEY = "your_groq_key"
   ```

5. Click **Deploy**.

Streamlit reads secrets from the app's Secrets box, not from the file in GitHub.
