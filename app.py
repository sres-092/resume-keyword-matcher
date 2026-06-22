"""
app.py — Flask web server and routes.

Entry point. Serves the frontend, receives the uploaded resume + job
description, calls utils.py for the analysis, and returns JSON.

Run with: python app.py
"""

from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename  # sanitizes filenames (path traversal)

import utils

app = Flask(__name__)

# Cap upload size: large enough for any resume, small enough to deter abuse.
# NOTE: this cap is load-bearing for safety — it bounds memory for in-stream
# reads. (A page limit in utils.extract_text_from_pdf bounds CPU separately.)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB

ALLOWED_EXTENSIONS = {"pdf", "txt"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Analyze a resume against a job description.

    multipart/form-data:
      - resume_file: PDF or TXT   (optional if resume_text provided)
      - resume_text: plain text   (optional if resume_file provided)
      - job_description: text     (required)
    """
    job_description = request.form.get("job_description", "").strip()
    if not job_description:
        return jsonify({"error": "Job description is required."}), 400

    resume_text = ""
    file = request.files.get("resume_file")
    if file and file.filename:
        if not allowed_file(file.filename):
            return jsonify(
                {"error": "Unsupported file type. Upload a PDF or TXT, or paste text."}
            ), 400
        filename = secure_filename(file.filename)
        extension = filename.rsplit(".", 1)[1].lower()
        try:
            if extension == "pdf":
                resume_text = utils.extract_text_from_pdf(file)
            else:
                resume_text = utils.extract_text_from_txt(file)
        except ValueError as e:
            # Expected, user-facing problems (scanned PDF, too many pages).
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            return jsonify({"error": f"Could not read file: {e}"}), 400

    # Fall back to pasted text if no usable file was provided.
    if not resume_text:
        resume_text = request.form.get("resume_text", "").strip()
    if not resume_text:
        return jsonify({"error": "Please upload a resume file or paste resume text."}), 400

    try:
        results = utils.analyze(resume_text, job_description)
    except Exception as e:
        return jsonify({"error": f"Analysis failed: {e}"}), 500

    return jsonify(results)


if __name__ == "__main__":
    print("Starting Resume Keyword Matcher...")
    print("Open http://localhost:5000 in your browser")
    # debug=True is for local development only — never in production.
    app.run(debug=True, port=5000)
