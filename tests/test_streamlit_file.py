from pathlib import Path


def test_streamlit_app_has_upload_and_download_controls():
    text = Path("streamlit_app.py").read_text(encoding="utf-8")
    assert ".file_uploader(" in text
    assert "Run wound-shape analysis" in text
    assert "Download result tables as ZIP" in text
