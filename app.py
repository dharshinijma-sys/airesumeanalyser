import os
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
import requests
import streamlit as st

GEMINI_MODEL = "gemini-2.5-flash"
GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
PLACEHOLDER_KEY = "your_gemini_api_key_here"


def get_api_key() -> str:
    """Reload .env and return the API key, or empty string if unset."""
    load_dotenv(override=True)
    for var_name in ("GEMINI_API_KEY", "GROQ_API_KEY", "API_KEY"):
        api_key = os.getenv(var_name, "").strip().strip('"').strip("'")
        if api_key and api_key != PLACEHOLDER_KEY:
            return api_key
    return ""


def extract_resume_text(uploaded_file) -> str:
    """Extract plain text from an uploaded PDF or TXT resume file."""
    file_name = uploaded_file.name.lower()
    if file_name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore").strip()

    reader = PdfReader(uploaded_file)
    pages_text = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages_text).strip()


def build_prompt(resume_text: str, job_description: str) -> str:
    """Build a structured prompt for the AI resume evaluation."""
    target_section = (
        f"Target Job Role / Description:\n{job_description.strip()}"
        if job_description.strip()
        else "Target Job Role / Description: Not provided (give a general industry-standard review)."
    )

    return f"""You are an expert HR recruiter and ATS (Applicant Tracking System) resume reviewer.
Analyze the resume below and provide clear, practical, beginner-friendly feedback.

{target_section}

Resume Content:
\"\"\"
{resume_text}
\"\"\"

Format your response clearly using these sections:
1. **ATS & Overall Score (out of 100)** – Give a score and a short 2-line explanation.
2. **Candidate Profile & Key Skills Found** – Summarize the candidate's main strengths and technical/soft skills.
3. **Gaps & Missing Keywords** – Point out missing skills, weak sections, or areas that do not match the target role.
4. **Actionable Improvements** – Give 4–6 specific tips to improve wording, projects, impact metrics, and formatting.
5. **Sample Interview Questions** – List 3 questions an interviewer might ask based on this resume.
"""


def _analyze_with_gemini(prompt: str, api_key: str) -> str:
    """Call Google Gemini API and return the generated markdown."""
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    return response.text or "No response generated. Please try again."


def _analyze_with_groq(prompt: str, api_key: str) -> str:
    """Call Groq OpenAI-compatible chat completions API using available models."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    last_error = "No compatible Groq model responded."
    for model in GROQ_MODELS:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
        }
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return content or "No response generated. Please try again."
        last_error = f"{resp.status_code}: {resp.text}"
        # Only fall back to the next model when the model itself is unavailable
        if resp.status_code not in (400, 404):
            break
    raise RuntimeError(last_error)


def analyze_resume(resume_text: str, job_description: str, api_key: str) -> str:
    """Route the resume prompt to Groq or Gemini based on the API key prefix."""
    prompt = build_prompt(resume_text, job_description)
    if api_key.startswith("gsk_"):
        return _analyze_with_groq(prompt, api_key)
    return _analyze_with_gemini(prompt, api_key)


def main() -> None:
    """Render the Streamlit AI Resume Analyser web application."""
    st.set_page_config(
        page_title="AI Resume Analyser",
        page_icon="📄",
        layout="centered",
    )

    st.title("📄 AI Resume Analyser")
    st.write(
        "Upload your resume (PDF or TXT) and optionally paste a job role or description "
        "to get instant AI-powered feedback and an ATS score."
    )

    api_key = get_api_key()
    if not api_key:
        st.warning(
            "API key not found! Open the `.env` file and replace "
            "`your_gemini_api_key_here` with your real `GEMINI_API_KEY`."
        )

    uploaded_file = st.file_uploader(
        "Upload Resume",
        type=["pdf", "txt"],
        help="Supported formats: PDF and TXT",
    )

    job_description = st.text_area(
        "Target Job Role / Job Description (Optional)",
        placeholder="Example: Python Backend Developer with Flask, SQL, and REST APIs...",
        height=130,
    )

    if st.button("Analyze Resume", type="primary", use_container_width=True):
        if not api_key:
            st.error("Please add your valid GEMINI_API_KEY in the `.env` file first.")
            return

        if uploaded_file is None:
            st.error("Please upload a resume file (PDF or TXT) before analyzing.")
            return

        with st.spinner("Reading resume and analyzing with AI..."):
            try:
                resume_text = extract_resume_text(uploaded_file)
            except Exception as exc:
                st.error(f"Could not read the uploaded file: {exc}")
                return

            if not resume_text:
                st.error(
                    "No readable text was found in this file. "
                    "If it is a scanned image PDF, please upload a text-based PDF or TXT."
                )
                return

            try:
                analysis = analyze_resume(resume_text, job_description, api_key)
            except Exception as exc:
                st.error(f"AI analysis failed: {exc}")
                return

        st.success("Analysis Complete!")
        st.markdown(analysis)

        with st.expander("View Extracted Resume Text"):
            st.text(resume_text)


if __name__ == "__main__":
    main()
