#!/bin/bash
cd /home/lectureseek/graduation_project_full
source venv/bin/activate
export http_proxy="socks5h://127.0.0.1:10800"
export https_proxy="socks5h://127.0.0.1:10800"

echo "🚀 Starting LectureSeek API on port 8005..."
uvicorn main:app --host 0.0.0.0 --port 8005 --reload
